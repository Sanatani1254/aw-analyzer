"""Unit tests for M7 Phase 2: desktop launcher helpers (no real GUI window opened)."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import desktop


def test_find_free_port_returns_valid_port():
    port = desktop.find_free_port()
    assert isinstance(port, int)
    assert 1024 <= port <= 65535


def test_build_server_command_source_and_frozen():
    src_cmd = desktop.build_server_command(
        8510, frozen=False, executable="/usr/bin/python3", script_path="/app/desktop.py"
    )
    assert src_cmd == ["/usr/bin/python3", "/app/desktop.py", "--serve", "--port", "8510"]

    frozen_cmd = desktop.build_server_command(
        8510, frozen=True, executable="/opt/aw-analyzer/aw-analyzer"
    )
    assert frozen_cmd == ["/opt/aw-analyzer/aw-analyzer", "--serve", "--port", "8510"]


def test_build_streamlit_argv_sets_dev_mode_false_when_frozen():
    dash = Path("/bundle/src/aw_analyzer/dashboard.py")
    src_argv = desktop.build_streamlit_argv(dash, 8511, frozen=False)
    frozen_argv = desktop.build_streamlit_argv(dash, 8511, frozen=True)

    assert "--server.address=127.0.0.1" in frozen_argv
    assert "--server.port=8511" in frozen_argv
    assert "--server.headless=true" in frozen_argv
    assert "--server.fileWatcherType=none" in frozen_argv
    assert "--browser.gatherUsageStats=false" in frozen_argv
    assert "--global.developmentMode=false" in frozen_argv
    assert "--global.developmentMode=false" not in src_argv


def test_redirect_stdio_to_log_when_console_disabled(tmp_path):
    log_file = tmp_path / "aw-analyzer.log"
    orig_out, orig_err = sys.stdout, sys.stderr
    fh = None
    try:
        with patch.object(sys, "stdout", None), patch.object(sys, "stderr", None):
            fh = desktop.redirect_stdio_to_log(log_file)
            assert fh is not None
            print("desktop startup ok")
            print("sample warning", file=sys.stderr)
            fh.flush()
    finally:
        if fh is not None:
            fh.close()
        sys.stdout, sys.stderr = orig_out, orig_err

    content = log_file.read_text(encoding="utf-8")
    assert "desktop startup ok" in content
    assert "sample warning" in content
    if sys.platform != "win32":
        import stat
        assert stat.S_IMODE(log_file.stat().st_mode) == 0o600


def test_wait_for_server_health_and_early_exit():
    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/_stcore/health" else 404)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, _format, *_args):
            pass

    port = desktop.find_free_port()
    server = HTTPServer(("127.0.0.1", port), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert desktop.wait_for_server(f"http://127.0.0.1:{port}", timeout_sec=5.0) is True
    finally:
        server.shutdown()
        server.server_close()

    # Exited child process should fail fast without waiting for full timeout.
    exited = subprocess.Popen([sys.executable, "-c", "raise SystemExit(1)"])
    exited.wait(timeout=5)
    assert (
        desktop.wait_for_server("http://127.0.0.1:1", proc=exited, timeout_sec=5.0)
        is False
    )


def test_stop_process_terminates_cleanly():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert proc.poll() is None
    desktop.stop_process(proc, timeout_sec=5.0)
    assert proc.poll() is not None


def test_get_webview_gui_uses_qt_on_linux():
    with patch.object(sys, "platform", "linux"):
        assert desktop.get_webview_gui() == "qt"
