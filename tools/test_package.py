"""验证人工复审包 zip：单文件夹、仅含 AI 有效图片、草书排除。"""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.archive import build_review_package_zip, load_run, valid_package_indices

run = load_run("20261119-225751-f52dac")
idx = valid_package_indices(run["result"])
print("valid indices:", idx)
blob = build_review_package_zip(run["result"], run["images"], run["run_id"])
z = zipfile.ZipFile(io.BytesIO(blob))
names = z.namelist()
print("zip entries:", names)

folder = f"复审包-{run['run_id']}/"
assert all(n.startswith(folder) for n in names), "single root folder required"
assert any(f"{folder}检材/" in n for n in names), "检材 must have its own folder"
assert any(f"{folder}样本/" in n for n in names), "样本 must have its own folder"
assert all(n.count("/") == 2 for n in names), "files must sit in role subfolders"
joined = " ".join(names)
assert "草书" not in joined, "cursive sample must be excluded"
assert len(names) == 2, f"expect 2 valid images, got {len(names)}"
print("ZIP PACKAGE OK (检材/样本分文件夹, cursive excluded)")
