"""验证综合相似度分档：score_band 与 algo_rating_of 一致，且边界单调。

阈值来自 app.thresholds.bands()（可由 tools/calibrate_from_gold.py 校准覆盖），
不再写死 65/55/35。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.compare import algo_rating_of
from app.features import score_band
from app.thresholds import bands, band_of

t0, t1, t2 = bands()
print(f"当前分界: 基本符合≥{t0} 稍有差异≥{t1} 差异显著≥{t2}")
assert t0 > t1 > t2, f"分界必须严格递减: {t0}, {t1}, {t2}"

# 边界点与边界内侧
cases = [
    (100.0, "基本符合"),
    (t0, "基本符合"),
    (t0 - 0.1, "稍有差异"),
    (t1, "稍有差异"),
    (t1 - 0.1, "差异显著"),
    (t2, "差异显著"),
    (t2 - 0.1, "差异明显"),
    (0.0, "差异明显"),
]
for score, expect in cases:
    got_band, got_rating = score_band(score), algo_rating_of(score)
    assert got_band == expect, f"{score}: band {got_band} != {expect}"
    assert got_rating == expect, f"{score}: rating {got_rating} != {expect}"
    assert band_of(score) == expect

# 单调性：分越高档位不更差
order = ["差异明显", "差异显著", "稍有差异", "基本符合"]
prev = -1
for s in range(0, 101):
    idx = order.index(score_band(float(s)))
    assert idx >= prev, f"score {s} 档位回退"
    prev = idx

print(f"OK: 分档 {t0}/{t1}/{t2} 与评级映射一致、边界正确、单调")
