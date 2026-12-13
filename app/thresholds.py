"""评级阈值与拒识带：把「业务分界」升级为可校准的决策带。

背景：65/55/35 原是业务约定；`tools/calibrate_thresholds.py` 可在金标准配对
（或 `tools/eval_verify.py` 的合成协议）上按 EER / 固定 FAR 搜出推荐阈值并写回
本模块的 RECOMMENDED。运行时优先用 RECOMMENDED，无则用 DEFAULT_BANDS。

决策带语义（对接报告评级与人工复审）：
- 落入「存疑带」的分数强制降置信、标"存疑、建议送检"，不跨档硬判；
- 双阈值拒识：高分侧「倾向同一方向」、低分侧「倾向非同一方向」、中间「无法判断/存疑」。
"""
from __future__ import annotations

# 业务默认四档分界（上界开区间）：≥T0 基本符合，≥T1 稍有差异，≥T2 差异显著，其余差异明显
DEFAULT_BANDS = (65.0, 55.0, 35.0)

# 存疑带半宽（分）：落在分界 ± UNCERTAIN_HALO 内视为「边界存疑」
UNCERTAIN_HALO = 4.0

# 双阈值拒识（验证协议口径；推荐由 calibrate_thresholds.py 写入 RECOMMENDED）
# score ≥ accept  → 倾向"可能同一"方向（仍不出鉴定意见）
# score ≤ reject  → 倾向"可能非同一"方向
# 中间            → 存疑 / 建议补充样本或送检
DEFAULT_ACCEPT = 62.0
DEFAULT_REJECT = 42.0

# tools/calibrate_from_gold.py / calibrate_thresholds.py 按 EER / 固定 FAR 写入；
# None 表示尚未校准（用 DEFAULT_*）。
RECOMMENDED: dict | None = {
    'bands': (59.5, 55.8, 51.4),
    'accept': 59.5,
    'reject': 48.1,
    'eer': 0.1329,
    'protocol': 'gold_pairs gold_pairs_cvl n=800',
}


def bands() -> tuple[float, float, float]:
    if RECOMMENDED and "bands" in RECOMMENDED:
        b = RECOMMENDED["bands"]
        return float(b[0]), float(b[1]), float(b[2])
    return DEFAULT_BANDS


def accept_threshold() -> float:
    if RECOMMENDED and "accept" in RECOMMENDED:
        return float(RECOMMENDED["accept"])
    return DEFAULT_ACCEPT


def reject_threshold() -> float:
    if RECOMMENDED and "reject" in RECOMMENDED:
        return float(RECOMMENDED["reject"])
    return DEFAULT_REJECT


def decision_of(score: float) -> str:
    """双阈值决策：same-direction / opposite-direction / uncertain。"""
    if score >= accept_threshold():
        return "same-direction"
    if score <= reject_threshold():
        return "opposite-direction"
    return "uncertain"


def band_of(score: float) -> str:
    t0, t1, t2 = bands()
    if score >= t0:
        return "基本符合"
    if score >= t1:
        return "稍有差异"
    if score >= t2:
        return "差异显著"
    return "差异明显"


def near_boundary(score: float, halo: float | None = None) -> float:
    """返回到最近档位分界的距离；< halo 视为边界存疑。"""
    h = UNCERTAIN_HALO if halo is None else halo
    t0, t1, t2 = bands()
    d = min(abs(score - t0), abs(score - t1), abs(score - t2))
    return 1.0 if d < h else 0.0


def is_uncertain(score: float) -> bool:
    return decision_of(score) == "uncertain" or near_boundary(score) >= 1.0
