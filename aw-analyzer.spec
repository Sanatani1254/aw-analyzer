# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir spec for the ActivityWatch Focus Analyzer desktop app (Linux & Windows)."""

import os
from pathlib import Path
import sys
from PyInstaller.utils.hooks import (
    collect_binaries,
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

binaries = []

datas = [
    ("config/settings.yaml", "config"),
    ("config/categories.yaml", "config"),
    ("src/aw_analyzer", "src/aw_analyzer"),
]
datas += collect_data_files("streamlit")
datas += collect_data_files("altair")
datas += collect_data_files("plotly")
datas += collect_data_files("webview")
datas += copy_metadata("streamlit")
datas += copy_metadata("altair")
datas += copy_metadata("plotly")
datas += copy_metadata("pandas")
datas += copy_metadata("scikit-learn")
datas += copy_metadata("pyarrow")
datas += copy_metadata("aw-client", recursive=True)

hiddenimports = [
    "aw_analyzer",
    "aw_analyzer.paths",
    "aw_analyzer.collect",
    "aw_analyzer.categorize",
    "aw_analyzer.features",
    "aw_analyzer.models",
    "aw_analyzer.pipeline",
    "aw_analyzer.dashboard",
    "aw_client",
    "aw_core",
    "platformdirs",
    "yaml",
    "streamlit.web.cli",
    "streamlit.runtime.scriptrunner.magic_funcs",
    "sklearn.utils._cython_blas",
    "sklearn.neighbors._typedefs",
    "sklearn.neighbors._quad_tree",
    "sklearn.tree._utils",
]
hiddenimports += collect_submodules("streamlit.runtime")

if sys.platform.startswith("linux"):
    hiddenimports += [
        "webview.platforms.qt",
        "qtpy",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebChannel",
        "PySide6.QtNetwork",
    ]
elif sys.platform == "win32":
    hiddenimports += [
        "webview.platforms.edgechromium",
        "webview.platforms.winforms",
    ]
    # Bundle scikit-learn binaries and MSVC OpenMP/C++ runtime DLLs so the
    # Windows app runs even when Visual C++ Redistributable is not installed.
    binaries += collect_binaries("sklearn")
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll_name in ("vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
        dll_path = system32 / dll_name
        if dll_path.is_file():
            binaries.append((str(dll_path), "."))
            if dll_name == "vcomp140.dll":
                binaries.append((str(dll_path), r"sklearn\.libs"))

a = Analysis(
    ["desktop.py"],
    pathex=["src"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "tkinter"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="aw-analyzer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="aw-analyzer",
)
