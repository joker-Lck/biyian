"""算法比对冒烟测试（临时）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.features import compare_images, score_band

base = Path(__file__).resolve().parent.parent / "demo" / "samples"
q = (base / "writer_a-检材.png").read_bytes()
for name in ["writer_a-样本1.png", "writer_a-样本2.png", "writer_b-样本1.png"]:
    s = (base / name).read_bytes()
    r = compare_images(q, s)
    print(f"{name}: score={r['score']} ({score_band(r['score'])})")
    for k, c in r["components"].items():
        print(f"    {k}: sim={c['similarity']}  {c['desc']}")
