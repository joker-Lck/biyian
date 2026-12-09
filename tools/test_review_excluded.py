"""验证：AI 筛除样本必须附理由，且原图保留在人工复审包「04-AI已筛除样本（附理由）」目录。"""
import base64
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.archive import build_review_package_zip

png = base64.b64encode(Path("demo/samples/writer_a-检材.png").read_bytes()).decode()

pair_ok = {
    "sample_index": 0, "sample_label": "样本A.png", "usable": True,
    "algo": {"score": 70.0}, "algo_rating": "基本符合",
    "screen": {"verdict": "可用", "reasons": []},
    "deep": True, "reviewable": True, "markdown": "x", "rating": "基本符合",
}
pair_bad = {
    "sample_index": 1, "sample_label": "样本B.png", "usable": False,
    "algo": {"score": 40.0}, "algo_rating": "存在显著差异",
    "screen": {"verdict": "无效",
               "reasons": ["笔速过快：样本速度感明显强于检材（平滑度 样本 0.91 / 检材 0.52）"]},
}
result = {
    "questioned": [{
        "label": "检材.png",
        "pairs": [pair_ok, pair_bad],
        "top_pairs": [pair_ok],
        "excluded": [{"sample_index": 1, "sample_label": "样本B.png",
                      "score": 40.0, "band": "差异明显",
                      "verdict": "无效", "reasons": pair_bad["screen"]["reasons"]}],
    }],
}
images = {"questioned": [{"data": png}], "samples": [{"data": png}, {"data": png}]}

blob = build_review_package_zip(result, images, "test-run")
z = zipfile.ZipFile(io.BytesIO(blob))
names = z.namelist()

dir04 = f"复审包-test-run/04-AI已筛除样本（附理由）/"
assert any(n.startswith(dir04) for n in names), "筛除样本必须保留在 04 目录"
assert any(n.startswith(dir04) and n.endswith(".png") and "样本-" in n for n in names), \
    "筛除样本原图必须在 04 目录"
txt = [n for n in names if n.startswith(dir04) and n.endswith("筛除理由.txt")]
assert txt, "筛除理由.txt 必须存在"
body = z.read(txt[0]).decode()
assert "笔速过快" in body, "筛除理由必须写入 txt"
assert "已剔除出比对" in body, "必须说明该样本未参与比对"

readme = z.read(f"复审包-test-run/00-复审说明.txt").decode()
assert "筛除" in readme and "样本B.png" in readme, "复审说明需汇总筛除样本与理由"

# 不应混入待人工复审目录
assert not any("待人工复审" in n and "筛除" in n for n in names)
print("OK: 筛除样本已附理由并保留在 04 目录，原图可核验")
