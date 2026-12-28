"""Unit tests for M7 Phase 1: bundle/user paths, blind labels migration, and Windows .exe rules."""

from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aw_analyzer.categorize import categorize_events, load_category_rules
from aw_analyzer.paths import (
    DATA_DIR_ENV_VAR,
    ensure_user_files,
    get_bundle_dir,
    get_user_data_dir,
    migrate_legacy_labels,
)


def test_get_bundle_dir_source_and_frozen(tmp_path):
    assert (get_bundle_dir() / "config" / "categories.yaml").is_file()

    with patch.object(sys, "frozen", True, create=True), patch.object(
        sys, "_MEIPASS", str(tmp_path), create=True
    ):
        assert get_bundle_dir() == tmp_path


def test_ensure_user_files_seeds_once_and_preserves_edits(monkeypatch, tmp_path):
    user_dir = tmp_path / "appdata"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(user_dir))

    assert get_user_data_dir() == user_dir
    files = ensure_user_files()
    assert files["settings"].is_file()
    assert files["categories"].is_file()
    if sys.platform != "win32":
        import stat
        assert stat.S_IMODE(user_dir.stat().st_mode) == 0o700

    # Simulate a user edit and verify a subsequent call does NOT overwrite it.
    files["settings"].write_text("# custom user edit\n", encoding="utf-8")
    files_again = ensure_user_files()
    assert files_again["settings"].read_text(encoding="utf-8") == "# custom user edit\n"


def test_migrate_legacy_labels_copies_blindly_without_overwriting(
    monkeypatch, tmp_path, capsys
):
    import shutil

    user_dir = tmp_path / "appdata"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(user_dir))

    legacy = tmp_path / "data" / "labels.csv"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("title,category\nsynthetic item,Coding\n", encoding="utf-8")

    dest = user_dir / "labels.csv"
    # Verify migrate_legacy_labels delegates blindly to shutil.copy2 and prints nothing.
    with patch("aw_analyzer.paths.shutil.copy2", wraps=shutil.copy2) as spy_copy:
        copied = migrate_legacy_labels(legacy_path=legacy, dest_path=dest)
    spy_copy.assert_called_once_with(legacy, dest)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert copied is True
    assert dest.is_file()
    assert dest.read_bytes() == legacy.read_bytes()

    # Must not overwrite an existing user labels.csv.
    dest.write_text("title,category\nexisting item,Docs & Writing\n", encoding="utf-8")
    assert migrate_legacy_labels(legacy_path=legacy, dest_path=dest) is False
    assert b"existing item" in dest.read_bytes()


def test_windows_exe_apps_and_browser_title_priority(monkeypatch, tmp_path):
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "appdata"))
    rules = load_category_rules()

    events = pd.DataFrame(
        [
            # Browser .exe MUST NOT override title rules (YouTube, GitHub, Gmail).
            {"app": "chrome.exe", "title": "Rust Tutorial - YouTube - Google Chrome"},
            {"app": "msedge.exe", "title": "aw_analyzer PR #12 - GitHub - Microsoft Edge"},
            {"app": "msedge.exe", "title": "Inbox (3) - Gmail - Microsoft Edge"},
            {"app": "firefox.exe", "title": "SQLite documentation - Mozilla Firefox"},
            # Windows desktop apps
            {"app": "Code.exe", "title": "models.py - Visual Studio Code"},
            {"app": "WindowsTerminal.exe", "title": "PowerShell"},
            {"app": "WINWORD.EXE", "title": "report.docx - Word"},
            {"app": "Slack.exe", "title": "#general - Slack"},
            {"app": "Spotify.exe", "title": "Focus Playlist - Spotify"},
            {"app": "explorer.exe", "title": "Downloads - File Explorer"},
        ]
    )

    out = categorize_events(events, rules_config=rules)
    assert out["category"].tolist() == [
        "Media / Entertainment",
        "Coding",
        "Communication",
        "Research / Browsing",
        "Coding",
        "Coding",
        "Docs & Writing",
        "Communication",
        "Media / Entertainment",
        "System / Utilities",
    ]
    assert out["focus_group"].tolist() == [
        "distraction",
        "deep",
        "shallow",
        "shallow",
        "deep",
        "deep",
        "deep",
        "shallow",
        "distraction",
        "neutral",
    ]
    assert (out["match_source"] == "rule").all()
