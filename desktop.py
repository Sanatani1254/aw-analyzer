"""M7: Native desktop launcher for the ActivityWatch Focus Analyzer.

Starts Streamlit on localhost on an OS-assigned free port, opens it inside a
pywebview window (Qt backend via PySide6 + qtpy on Linux), and stops Streamlit
cleanly when the window closes.

Privacy rule: never log window titles. When running with console=False (frozen
windowed app where stdout/stderr are None), output is redirected to
`<user_data_dir>/aw-analyzer.log`.
"""

from __future__ import annotations

import argparse
import atexit
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import TextIO
from urllib.error import URLError
from urllib.request import urlopen

if not getattr(sys, "frozen", False):
    _SRC_DIR = Path(__file__).resolve().parent / "src"
    if str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))

from aw_analyzer.paths import (
    ensure_user_files,
    get_bundled_dashboard_path,
    get_user_log_path,
)

HOST = "127.0.0.1"
WINDOW_TITLE = "ActivityWatch Focus Analyzer"


def redirect_stdio_to_log(
    log_path: Path | None = None,
    *,
    force: bool = False,
) -> TextIO | None:
    """Redirect missing stdout/stderr (console=False) to the user log file."""
    needs_redirect = force or sys.stdout is None or sys.stderr is None
    if not needs_redirect:
        return None

    target = Path(log_path) if log_path is not None else get_user_log_path()
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        log_file = os.fdopen(fd, "a", encoding="utf-8", buffering=1)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
    else:
        log_file = open(target, "a", encoding="utf-8", buffering=1)
    if force or sys.stdout is None:
        sys.stdout = log_file
    if force or sys.stderr is None:
        sys.stderr = log_file
    return log_file


def find_free_port(host: str = HOST) -> int:
    """Ask the OS for an unused TCP port bound to localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def build_server_command(
    port: int,
    *,
    frozen: bool | None = None,
    executable: str | None = None,
    script_path: str | None = None,
) -> list[str]:
    """Build the command that launches the local Streamlit child server."""
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    exe = executable if executable is not None else sys.executable
    if is_frozen:
        return [exe, "--serve", "--port", str(port)]
    script = script_path if script_path is not None else str(Path(__file__).resolve())
    return [exe, script, "--serve", "--port", str(port)]


def build_streamlit_argv(
    dashboard_path: Path,
    port: int,
    *,
    host: str = HOST,
    frozen: bool | None = None,
) -> list[str]:
    """Build argv for `streamlit.web.cli.main()`.

    Always passes `--global.developmentMode=false` when frozen so Streamlit runs
    properly inside a PyInstaller bundle.
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    argv = [
        "streamlit",
        "run",
        str(dashboard_path),
        f"--server.address={host}",
        f"--server.port={port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
    ]
    if is_frozen:
        argv.append("--global.developmentMode=false")
    return argv


def run_streamlit_server(port: int, *, host: str = HOST) -> None:
    """Run the Streamlit server in the current (child) process."""
    ensure_user_files()
    dashboard_path = get_bundled_dashboard_path()
    if not dashboard_path.is_file():
        raise FileNotFoundError(f"Bundled dashboard not found: {dashboard_path}")

    from streamlit.web import cli as stcli

    sys.argv = build_streamlit_argv(dashboard_path, port, host=host)
    raise SystemExit(stcli.main())


def wait_for_server(
    url: str,
    *,
    proc: subprocess.Popen[bytes] | subprocess.Popen[str] | None = None,
    timeout_sec: float = 30.0,
    poll_interval: float = 0.2,
) -> bool:
    """Poll Streamlit's `/_stcore/health` endpoint until HTTP 200 or timeout."""
    health_url = f"{url.rstrip('/')}/_stcore/health"
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (URLError, OSError, ValueError):
            pass
        time.sleep(poll_interval)
    return False


def stop_process(
    proc: subprocess.Popen[bytes] | subprocess.Popen[str] | None,
    *,
    timeout_sec: float = 5.0,
) -> None:
    """Terminate the child Streamlit server cleanly, falling back to kill."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout_sec)
    except OSError:
        pass


def get_webview_gui() -> str | None:
    """Return the pywebview backend (`qt` on Linux, default native elsewhere)."""
    if sys.platform.startswith("linux"):
        return "qt"
    return None


def launch_desktop() -> int:
    """Seed user files, start Streamlit, open pywebview window, and clean up on close."""
    user_files = ensure_user_files()
    log_path = user_files["log"]
    port = find_free_port(HOST)
    url = f"http://{HOST}:{port}"
    cmd = build_server_command(port)

    env = os.environ.copy()
    env["BROWSER"] = "none"
    if sys.platform.startswith("linux"):
        env.setdefault("QT_API", "pyside6")

    # Send child server output to the user log file so console=False never fails.
    log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        log_fh = os.fdopen(log_fd, "a", encoding="utf-8")
        try:
            os.chmod(log_path, 0o600)
        except OSError:
            pass
    else:
        log_fh = open(log_path, "a", encoding="utf-8")

    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )

        def _cleanup(*_args: object) -> None:
            stop_process(proc)

        atexit.register(_cleanup)
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                signal.signal(sig, lambda _s, _f: (_cleanup(), sys.exit(0)))

        if not wait_for_server(url, proc=proc, timeout_sec=35.0):
            print(
                f"Failed to start local dashboard server at {url}. See log: {log_path}",
                file=sys.stderr,
            )
            return 1

        import webview

        gui = get_webview_gui()
        webview.create_window(
            WINDOW_TITLE,
            url,
            width=1280,
            height=820,
            min_size=(960, 640),
        )
        webview.start(gui=gui)
        return 0
    finally:
        stop_process(proc)
        log_fh.close()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=WINDOW_TITLE)
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Internal flag to run the local Streamlit server subprocess.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Port for the internal Streamlit server.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    redirect_stdio_to_log()
    args = _parse_args(argv)
    if args.serve:
        if args.port <= 0:
            raise ValueError("--serve requires a valid --port > 0")
        run_streamlit_server(args.port)
        return 0
    return launch_desktop()


if __name__ == "__main__":
    raise SystemExit(main())
