# PyInstaller recipe for Windows and macOS:  pyinstaller packaging/flowfret.spec
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

root = Path(SPECPATH).parent
version = re.search(r'"(.+?)"', (root / "src/flowfret/__init__.py").read_text().split("__version__")[1])[1]
icon = {"win32": "icon.ico", "darwin": "icon.icns"}.get(sys.platform)
icon = str(root / "packaging" / icon) if icon and (root / "packaging" / icon).exists() else None

a = Analysis(
    [str(root / "packaging/launch.py")],
    pathex=[str(root / "src")],
    datas=[(str(root / "src/flowfret/gui" / name), "flowfret/gui") for name in ("icon.png", "tutorial.md")]
    + [(str(root / "src/flowfret/gui/images"), "flowfret/gui/images"), (str(root / "LICENSE"), ".")],
    # Backends are chosen by file ending at run time
    hiddenimports=[f"matplotlib.backends.backend_{b}" for b in ("agg", "pdf", "svg")]
    + collect_submodules("flowfret"),
    excludes=["tkinter", "IPython", "pytest", "PyQt5", "PyQt6", "PySide6.QtQml", "PySide6.QtQuick",
              "PySide6.QtNetwork", "pyqtgraph.opengl", "pyqtgraph.examples"],
)
pyz = PYZ(a.pure)
common = {"exclude_binaries": True, "icon": icon, "upx": False}
targets = [EXE(pyz, a.scripts, name="FlowFRET", console=False, **common)]
if sys.platform == "win32":  # a second program that can print, for the command line
    targets.append(EXE(pyz, a.scripts, name="flowfret-cli", console=True, **common))
folder = COLLECT(*targets, a.binaries, a.datas, name="FlowFRET", upx=False)
if sys.platform == "darwin":
    app = BUNDLE(
        folder,
        name="FlowFRET.app",
        icon=icon,
        bundle_identifier="org.flowfret.app",
        version=version,
        info_plist={
            "NSHighResolutionCapable": True,
            "CFBundleDocumentTypes": [
                {"CFBundleTypeName": "FlowFRET project", "CFBundleTypeExtensions": ["ffproj"],
                 "CFBundleTypeRole": "Editor"}
            ],
        },
    )
