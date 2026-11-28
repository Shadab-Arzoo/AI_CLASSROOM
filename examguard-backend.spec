# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for building the standalone ExamGuard Python backend.
Produces a cross-platform --onedir bundle at backend-dist/examguard-backend/.
"""

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

datas = [
    ('frontend', 'frontend'),
    ('models', 'models'),
]
datas += collect_data_files('ultralytics')

hiddenimports = []
hiddenimports += collect_submodules('src')
hiddenimports += collect_submodules('uvicorn')
hiddenimports += collect_submodules('fastapi')
hiddenimports += collect_submodules('starlette')
hiddenimports += collect_submodules('pydantic')
hiddenimports += collect_submodules('ultralytics')
hiddenimports += [
    'multipart',
    'python_multipart',
    'aiofiles',
    'sqlite3',
    'cv2',
    'numpy',
    'PIL',
    'yaml',
    'pandas',
    'tqdm',
]

a = Analysis(
    ['run.py'],
    pathex=['.'],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6'],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='examguard-backend',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='examguard-backend',
)
