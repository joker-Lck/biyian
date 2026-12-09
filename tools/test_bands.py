"""验证综合相似度分档：65 基本符合 / 55 稍有差异 / 35 差异显著。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.compare import algo_rating_of
from app.features import score_band

cases = [
    (100, "基本符合", "基本符合"), (65, "基本符合", "基本符合"),
    (64.9, "稍有差异", "稍有差异"), (55, "稍有差异", "稍有差异"),
    (54.9, "差异显著", "差异显著"), (35, "差异显著", "差异显著"),
    (34.9, "差异明显", "差异明显"), (0, "差异明显", "差异明显"),
]
for score, band, rating in cases:
    got_band, got_rating = score_band(score), algo_rating_of(score)
    assert got_band == band, f"{score}: {got_band} != {band}"
    assert got_rating == rating, f"{score}: {got_rating} != {rating}"
print("OK: 分档 65/55/35 与评级映射正确")
