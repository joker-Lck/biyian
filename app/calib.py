"""背景分布归一化：把分项 raw 值映射为它在「背景配对分布」中的经验分位。

背景配对 = 不同书写风格（字体渲染近似）的同内容配对，由 tools/build_calib.py
生成分位数表到 app/calib_data.py。语义：sim = P(随机异风格配对 ≤ 本对 raw)。

- 饱和分项（人人都是高分）会落到中位附近，不再抬高基线；
- 无表时退化为截断到 [0,1]（提示运行 tools/build_calib.py 生成）。

后续若积累同人/异人金标准配对，可直接替换 QUANTILES 表（或改接 ROC 校准），
接口不变。
"""
from __future__ import annotations

import numpy as np

try:
    from app.calib_data import QUANTILES
except ImportError:  # pragma: no cover
    QUANTILES = {}

_MIN_PTS = 5


def to_similarity(component: str, raw: float) -> float:
    """raw（越高越相似）→ 背景分位相似度 ∈ [0,1]。"""
    q = QUANTILES.get(component)
    if not q or len(q.get("vals", [])) < _MIN_PTS:
        return float(np.clip(raw, 0.0, 1.0))
    vals = np.asarray(q["vals"], dtype=np.float64)
    probs = np.asarray(q["probs"], dtype=np.float64)
    return float(np.clip(np.interp(raw, vals, probs), 0.0, 1.0))


def has_tables() -> bool:
    return bool(QUANTILES) and all(len(v.get("vals", [])) >= _MIN_PTS for v in QUANTILES.values())
