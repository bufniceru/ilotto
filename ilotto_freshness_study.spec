import sys
from pathlib import Path

from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH)
datas = copy_metadata("torch", recursive=True) + copy_metadata("PyYAML") + copy_metadata("PyInstaller")
python_license = Path(sys.base_prefix) / "LICENSE.txt"
if python_license.is_file():
    datas.append((str(python_license), "licenses/python"))

analysis = Analysis(
    [str(root / "scripts" / "study_freshness_inputs.py")],
    pathex=[str(root / "src")],
    datas=datas,
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz, analysis.scripts, analysis.binaries, analysis.datas, [],
    name="iLotto-freshness-study", console=True, strip=False, upx=False,
)
