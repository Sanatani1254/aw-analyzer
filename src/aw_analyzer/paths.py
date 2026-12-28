"""M7: Bundle-safe resource paths and per-user app data directory helpers.

Privacy rule: never open, read, or print the contents of `labels.csv`.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys

from platformdirs import user_data_dir

APP_NAME = "aw-analyzer"
DATA_DIR_ENV_VAR = "AW_ANALYZER_DATA_DIR"


def get_bundle_dir() -> Path:
    """Return the PyInstaller extraction root when frozen, otherwise the repo root."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parents[2]


def get_bundled_config_dir() -> Path:
    """Return the directory holding bundled default YAML config files."""
    return get_bundle_dir() / "config"


def get_bundled_dashboard_path() -> Path:
    """Return the path to dashboard.py (works both from source and frozen)."""
    return get_bundle_dir() / "src" / "aw_analyzer" / "dashboard.py"


def get_user_data_dir() -> Path:
    """Return the writable per-user app data directory for settings, labels, and logs.

    - Linux:   ~/.local/share/aw-analyzer
    - Windows: %LOCALAPPDATA%\\aw-analyzer
    Can be overridden via the `AW_ANALYZER_DATA_DIR` environment variable (used in tests).
    """
    override = os.environ.get(DATA_DIR_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path(user_data_dir(APP_NAME, appauthor=False))


def get_user_settings_path() -> Path:
    return get_user_data_dir() / "settings.yaml"


def get_user_categories_path() -> Path:
    return get_user_data_dir() / "categories.yaml"


def get_user_labels_path() -> Path:
    return get_user_data_dir() / "labels.csv"


def get_user_log_path() -> Path:
    return get_user_data_dir() / "aw-analyzer.log"


def migrate_legacy_labels(
    legacy_path: Path | None = None,
    dest_path: Path | None = None,
) -> bool:
    """Blindly copy legacy `data/labels.csv` to the user app data folder if missing.

    Uses `shutil.copy2` so the file contents are never opened, parsed, or printed.
    Returns True if a file was copied, False otherwise.
    """
    if dest_path is None:
        dest_path = get_user_labels_path()
    if legacy_path is None:
        if os.environ.get(DATA_DIR_ENV_VAR):
            # Do not touch any real workspace data/labels.csv during isolated test runs.
            return False
        legacy_path = get_bundle_dir() / "data" / "labels.csv"

    if not legacy_path.is_file() or dest_path.exists():
        return False

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(legacy_path, dest_path)
    return True


def ensure_user_files(*, legacy_labels_path: Path | None = None) -> dict[str, Path]:
    """Ensure writable user config files exist by copying defaults only if missing.

    Existing user-edited files are never overwritten. Also migrates a legacy
    `data/labels.csv` without opening or printing it when `labels.csv` is absent.
    """
    data_dir = get_user_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        try:
            os.chmod(data_dir, 0o700)
        except OSError:
            pass

    bundled_cfg = get_bundled_config_dir()
    settings_dest = data_dir / "settings.yaml"
    categories_dest = data_dir / "categories.yaml"
    labels_dest = data_dir / "labels.csv"

    if not settings_dest.exists():
        src_settings = bundled_cfg / "settings.yaml"
        if src_settings.is_file():
            shutil.copy2(src_settings, settings_dest)

    if not categories_dest.exists():
        src_categories = bundled_cfg / "categories.yaml"
        if src_categories.is_file():
            shutil.copy2(src_categories, categories_dest)

    migrate_legacy_labels(legacy_path=legacy_labels_path, dest_path=labels_dest)

    return {
        "data_dir": data_dir,
        "settings": settings_dest,
        "categories": categories_dest,
        "labels": labels_dest,
        "log": data_dir / "aw-analyzer.log",
    }
