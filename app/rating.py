"""评级依据与门控：让「特征符合度评级」只在有依据时出具，并把依据写进报告。

背景（2026-11-24 实测，demo/samples 4 张样例）：

- 阈值 75 / 55 / 35 无校准来源、无验证集；
- Hu 不变矩 0.97~1.00、投影 0.87~0.95 长期饱和，合计 25% 权重近似常数，
  只抬高分值基线、不区分书写人；
- 同一对图交换检材/样本，得分差 0.8~1.8 分（ORB、Hu 非对称），
  1.5 分即可跨 55 分界使档位翻转；
- 同字体内部 6 对 63.5~77.0（极差 13.5），跨字体 5 对 54.4~60.2，
  类内下沿与类间上沿仅差 3.3 分；
- 同一张图旋转 1.0° 后自比对 70.6、JPEG q70 后 99.5——采集噪声大于类间差距；
- 每名书写人仅 1 份样本时，连一个类内配对都得不到，无法估计书写变异。

因此本模块做三件事（不改动任何算法与权重）：

1. 样本量门控：可用样本 < MIN_SAMPLES 时不出具评级，只给「算法相似度参考档位」；
2. 出具时附「评级依据」：分项权重、相似度、加权贡献、饱和标记；
3. 附「噪声底」：同一检材经 JPEG/旋转/缩放扰动后的自比对分数，
   用于判断分数差是否大于采集噪声。
"""
from __future__ import annotations

import base64
import io

from PIL import Image

from app.features import compare_prepared, prepare

MIN_SAMPLES = 1      # 出具评级所需的最少可用样本数（≥1 即评级；样本少只降置信度）
SATURATION = 0.95    # 分项相似度达到该值视为饱和（近似常数）

COMPONENTS = [
    ("char_struct", "单字形体/结构", 0.35),
    ("stroke", "笔画宽度分布", 0.15),
    ("block_hog", "分块运笔方向", 0.15),
    ("texture_lbp", "灰度纹理", 0.10),
    ("ssim", "全局结构 SSIM", 0.15),
    ("orb_matches", "ORB 关键点匹配", 0.10),
    ("deep_embed", "深度风格嵌入", 0.15),   # 可选：无本地模型时缺席，权重自动归一化
]


def quality_note(algo: dict) -> str:
    """采集质量提示：任一侧模糊/墨迹过少时给出降置信理由。"""
    q = (algo or {}).get("quality") or {}
    notes = []
    for side, name in (("a", "检材"), ("b", "样本")):
        item = q.get(side) or {}
        if item.get("usable") is False:
            notes.append(f"{name}{item.get('note') or '图像质量不足'}")
        elif item.get("sharp_level") == "一般":
            notes.append(f"{name}清晰度一般")
    return "；".join(notes)


def is_low_quality(algo: dict) -> bool:
    q = (algo or {}).get("quality") or {}
    for side in ("a", "b"):
        item = q.get(side) or {}
        if item.get("usable") is False:
            return True
    return False


def usable_count(pairs: list[dict]) -> int:
    """可用样本数（通过书写状态筛查、未被剔除的样本）。"""
    return sum(1 for p in pairs if p.get("usable", True))


def gate(n_usable: int, algo: dict | None = None) -> dict:
    """样本量门控：有可用样本即评级；样本少/图像质量差只降置信度并提示。"""
    reasons = []
    if n_usable < MIN_SAMPLES:
        return {
            "status": "insufficient",
            "reason": "无可用样本（全部经书写状态筛查剔除），无法评级",
        }
    if n_usable < 3:
        reasons.append(f"可用样本仅 {n_usable} 份，未估计书写人自身书写变异，置信度低")
    if algo is not None:
        qn = quality_note(algo)
        if qn:
            reasons.append(qn + "，置信度低")
        dec = (algo.get("decision") or "")
        if dec == "uncertain":
            reasons.append("算法双阈值决策为存疑（拒识带/边界），置信度低")
    return {
        "status": "issued",
        "reason": "；".join(reasons),
    }


def basis_rows(algo: dict) -> list[dict]:
    """分项权重 / 相似度 / 加权贡献 / 是否饱和。权重优先取算法输出的归一化权重。"""
    rows = []
    comps = (algo or {}).get("components") or {}
    weights = (algo or {}).get("weights") or {}
    for key, name, weight in COMPONENTS:
        if key not in comps:
            continue
        c = comps.get(key) or {}
        sim = float(c.get("similarity") or 0.0)
        w = float(weights.get(key, weight))
        rows.append({
            "key": key,
            "name": name,
            "weight": round(w, 3),
            "similarity": round(sim, 3),
            "contribution": round(w * sim * 100, 1),
            "saturated": sim >= SATURATION,
        })
    return rows


def saturated_weight(rows: list[dict]) -> float:
    return round(sum(r["weight"] for r in rows if r["saturated"]), 2)


FEATURE_OK = 0.55   # 分项相似度达到该值视为「符合分项」


def agree_share(rows: list[dict]) -> dict:
    """符合分项的权重占比（算法几条特征值中，达到 0.55 的权重合计）。"""
    ok = [r for r in rows if r["similarity"] >= FEATURE_OK]
    return {
        "n_ok": len(ok),
        "n_all": len(rows),
        "weight_share": round(sum(r["weight"] for r in ok), 2),
        "features": [r["name"] for r in ok],
    }


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def noise_floor(png_bytes: bytes) -> dict:
    """同一检材经常见采集扰动后的自比对分数（噪声底）。

    分数低于该区间下沿的差异，不能解释为书写人差异。
    """
    try:
        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        base = prepare(png_bytes)

        def score(other: Image.Image) -> float:
            return compare_prepared(base, prepare(_png(other)))["score"]

        items = [
            {"name": "JPEG q=70 往返", "score": round(score(_jpeg(im, 70)), 1)},
            {"name": "旋转 1.0°",
             "score": round(score(im.rotate(1.0, resample=Image.Resampling.BICUBIC,
                                      fillcolor="white")), 1)},
            {"name": "缩放 0.85 往返",
             "score": round(score(im.resize(
                 (max(32, int(im.width * 0.85)), max(32, int(im.height * 0.85))),
                 Image.Resampling.LANCZOS).resize(im.size, Image.Resampling.BICUBIC)), 1)},
        ]
        scores = [it["score"] for it in items]
        return {
            "min": min(scores),
            "max": max(scores),
            "items": items,
            "note": ("同一张图仅经常见采集扰动即可产生的分数波动；"
                     "小于该落差的分数差不宜解释为书写人差异"),
        }
    except Exception:  # noqa: BLE001
        return {}


def decode_b64(b64: str) -> bytes:
    return base64.b64decode(b64)
