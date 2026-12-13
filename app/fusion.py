"""学习化分项融合 + Platt 校准：把 7 个分项相似度变成「同一性概率」。

- 运行时若存在 data/models/fusion_v1.json（tools/train_fusion.py 产出），
  用逻辑回归权重融合并做 Platt 校准，输出 calibrated_probability；
- 不存在时退回 features.WEIGHTS 加权平均，probability 置 None（不伪造概率）；
- 拒识：probability 进入 [p_reject, p_accept] 中间带 → uncertain。

接口保持稳定：fuse(components, weights) → {score, probability, decision, ...}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "models" / "fusion_v1.json"

# 概率双阈值（对应 score 的 accept/reject；校准后由 train_fusion.py 写入模型文件）
P_ACCEPT = 0.75
P_REJECT = 0.30

_ORDER = ["char_struct", "stroke", "block_hog", "texture_lbp", "ssim",
          "orb_matches", "deep_embed"]


def _load_model() -> dict | None:
    if not MODEL_PATH.is_file():
        return None
    try:
        return json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def has_model() -> bool:
    return _load_model() is not None


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def fuse(components: dict, weights: dict | None = None) -> dict:
    """分项 → 综合分（0–100）与可选校准概率。

    components: {key: {"similarity": float, ...}}
    weights: 兜底加权（无 fusion 模型时使用）

    score 始终是「相似度 0–100」（与阈值/噪声底同一量纲）；
    probability 是 Platt 校准后的 P(同人)，只用于 decision/报告，不改 score。
    """
    sims = {}
    for k in _ORDER:
        c = (components or {}).get(k)
        if c is None:
            continue
        try:
            sims[k] = float(c.get("similarity") or 0.0)
        except (TypeError, ValueError):
            continue
    if not sims:
        return {"score": 0.0, "probability": None, "source": "empty", "decision": "uncertain"}

    # 分数：固定权重加权（与 app.thresholds / 噪声底同量纲）
    ww = {k: float((weights or {}).get(k, 0.0)) for k in sims}
    wsum = sum(ww.values()) or 1.0
    score = 100.0 * sum(ww[k] * sims[k] for k in sims) / wsum

    model = _load_model()
    prob = None
    src = "weighted-sum"
    if model:
        w = model.get("weights") or {}
        bias = float(model.get("bias", 0.0))
        x = bias
        for k, v in sims.items():
            x += float(w.get(k, 0.0)) * v
        a = float(model.get("platt_a", 1.0))
        b = float(model.get("platt_b", 0.0))
        prob = _sigmoid(a * x + b)
        src = "weighted-sum+platt"

    p_acc = float(model.get("p_accept", P_ACCEPT)) if model else P_ACCEPT
    p_rej = float(model.get("p_reject", P_REJECT)) if model else P_REJECT
    if prob is not None:
        if prob >= p_acc:
            decision = "same-direction"
        elif prob <= p_rej:
            decision = "opposite-direction"
        else:
            decision = "uncertain"
    else:
        decision = "uncertain" if 35.0 < score < 65.0 else (
            "same-direction" if score >= 65.0 else "opposite-direction")

    return {
        "score": round(float(score), 1),
        "probability": None if prob is None else round(float(prob), 4),
        "source": src,
        "decision": decision,
        "p_accept": p_acc,
        "p_reject": p_rej,
    }
