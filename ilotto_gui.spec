import sys
from pathlib import Path

from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH)
assets = root / "src" / "ilotto" / "gui_assets"
asset_names = ("index.html", "app.js", "app.css", "app.js.LEGAL.txt", "SHADCN-LICENSE.txt")
if not all((assets / name).is_file() for name in asset_names):
    raise RuntimeError("Build the frontend with 'bun run --cwd frontend build' before packaging")

datas = [(str(assets / name), "ilotto/gui_assets") for name in asset_names]
for package in ("pywebview", "torch", "PyYAML", "PyInstaller"):
    datas.extend(copy_metadata(package, recursive=package in {"pywebview", "torch"}))
python_license = Path(sys.base_prefix) / "LICENSE.txt"
if python_license.is_file():
    datas.append((str(python_license), "licenses/python"))

analysis = Analysis(
    [str(root / "scripts" / "launch_ilotto.py")],
    pathex=[str(root / "src")],
    datas=datas,
    hiddenimports=["webview.platforms.winforms", "webview.platforms.edgechromium"],
)
pyz = PYZ(analysis.pure)
EXE(
    pyz, analysis.scripts, analysis.binaries, analysis.datas, [],
    name="iLotto", console=False, strip=False, upx=False,
)
