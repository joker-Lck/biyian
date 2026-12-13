"""笔迹比对核心工作流：算法量化比对 → VLM 可解释分析 → 多样本聚合。

双引擎设计（可解释性 + 准确性互补）：
1. 开源 CV 算法（ORB/SSIM/HOG/Hu矩/投影）对全部检材×样本交叉量化（0-100）
2. VLM 只深析每份检材算法相似度 Top-K 对（默认 5），输出可解释特征比对
3. 比对对层面算法与 VLM 互校；多样本聚合按档位多数（并列取较优）

法律边界（贯穿全流程）：
- 只做客观特征比对分析，不做出具鉴定意见
- 不评价证据证明力，不作"是/不是本人所写"的结论
"""
from __future__ import annotations

import base64
import os
import re
from concurrent.futures import ThreadPoolExecutor

from app.features import compare_images, compare_prepared, prepare, score_band
from app.llm import MockLLM, OpenAICompatLLM, extract_json
from app import dynamics, extras, forensics
from app import rating as rating_mod

SYSTEM = (
    "你是笔迹比对分析助手，为基层法律实务（调解/诉讼准备）提供笔迹特征比对的"
    "客观分析参考。你必须遵守：只描述与比对客观可见的书写特征；"
    "绝不做出具鉴定意见式的结论（如\"这是伪造的\"\"确系本人所写\"）；"
    "不评价证据的证明力。"
)

FEATURE_PROMPT = """请仔细观察图片中的笔迹/签名，提取客观书写特征。

要求：
1. 只描述图片中客观可见的特征，不作同一性判断
2. 每个维度给出具体、可核验的描述（避免空泛套话）
3. 若某特征因图片质量无法辨识，写"不可辨识"
4. 先判断「是否可供笔迹特征比对」：草书、行草、花体签名、单字签名等写法，只要笔画轮廓与结构可辨，均视为可识别（可比对），不要因为读不出具体汉字而判为不可识别；
   仅在图像严重模糊、遮挡、残缺、分辨率过低致笔画无法辨认时，才标为不可识别并说明原因

只输出 JSON（不要输出任何其他文字）：
{
  "legibility": {"recognizable": true或false, "reason": "不可识别时填写原因（仅限图像模糊/遮挡/残缺/分辨率过低等致笔画不可辨；字形不可 OCR 不属此列）；可识别则留空"},
  "script_type": "书体判断：楷书 / 行书 / 草书 / 花体签名式 / 印刷体 等",
  "content": "图片中可识别的文字内容",
  "layout": {"slant": "整体倾斜方向与程度", "spacing": "字间距/行间距特征", "position": "字在页面中的位置与大小占比"},
  "structure": {"proportion": "字形长宽比例", "balance": "重心位置与稳定性", "outline": "外轮廓形态", "component": "部首搭配比例特征"},
  "strokes": {"start": "起笔方式", "end": "收笔方式", "turn": "转折形态", "thickness": "笔画粗细变化", "connection": "连笔与笔顺特征"},
  "habits": ["特殊写法/简写/异体字/错别字等具体习惯"],
  "dynamic": {"pressure": "笔压轻重（若可辨识）", "fluency": "运笔流畅度/停顿痕迹", "speed": "书写速度感（若可辨识）"}
}"""

COMPARE_PROMPT = """请比对图片中的两份笔迹：图1为**检材**（有争议的笔迹），图2为**样本**（比对参照）。

开源算法量化比对结果（供参考，不必盲从）：
{algo}

比对方法：
1. 先分别观察两份笔迹的整体书写风貌
2. 逐一比对：字形结构、笔画形态、起收笔、转折、书写习惯、布局特征
3. 列出符合点与差异点，每点须具体到可核验的表现
4. 对差异点区分"本质差异"（反映不同书写习惯体系）与"非本质差异"（可由书写工具/情绪/年代/纸张等条件造成）
5. 若你的判断与算法量化结果方向不一致，请在综合评述中说明原因（算法对哪些方面不敏感）

输出 markdown，严格用以下结构：

### 符合点
1. **[特征维度]**：两份笔迹各自的对应表现
（若无符合点写"未发现明显符合点"）

### 差异点
1. **[特征维度]**：各自表现 | 性质：本质差异/非本质差异 | 说明：判断依据

### 算法结果解读
（解读各分项得分的含义：算法看到了什么、没看到什么）

### 综合评述
（符合点与差异点的综合分析；指出哪些特征比对价值高、哪些受条件影响大；不作真实性结论）

### 比对结果参考
- 特征符合度评级：基本符合 / 稍有差异 / 差异显著 / 差异明显
- 分析置信度：高 / 中 / 低
- 建议：（下一步行动建议，如"差异在正常书写波动范围内""差异点较多建议补充同期样本""建议申请司法鉴定进一步核查"等）"""

# 盲评提示词：不含算法分项，避免锚定；用于两路互校的第一路
COMPARE_BLIND_PROMPT = """请比对图片中的两份笔迹：图1为**检材**（有争议的笔迹），图2为**样本**（比对参照）。

注意：本次**不提供任何算法量化结果**，请你只依据目视观察独立判断（盲评）。

比对方法：
1. 先分别观察两份笔迹的整体书写风貌
2. 逐一比对：字形结构、笔画形态、起收笔、转折、书写习惯、布局特征
3. 列出符合点与差异点，每点须具体到可核验的表现
4. 对差异点区分"本质差异"与"非本质差异"

输出 markdown，严格用以下结构：

### 符合点
1. **[特征维度]**：两份笔迹各自的对应表现

### 差异点
1. **[特征维度]**：各自表现 | 性质：本质差异/非本质差异 | 说明：判断依据

### 比对结果参考
- 特征符合度评级：基本符合 / 稍有差异 / 差异显著 / 差异明显
- 分析置信度：高 / 中 / 低
- 建议：（下一步行动建议）"""

RECONCILE_PROMPT = """下面有两份对同一对笔迹（图1检材、图2样本）的分析：
【盲评】仅目视观察得出；【算评】在告知算法量化结果后得出。

{blind}

---

{with_algo}

---

算法量化简表：
{algo}

请做一致性仲裁（输出 markdown）：

### 一致性核对
（盲评与算评的评级/置信度是否一致；一致或分歧点）

### 仲裁结论
- 特征符合度评级：基本符合 / 稍有差异 / 差异显著 / 差异明显
- 分析置信度：高 / 中 / 低
- 仲裁说明：（若两路一致则写"双路一致"；若分歧，说明更采信哪一路及原因——
  例如盲评未被算法锚定、或算评捕捉到盲评忽略的结构细节。不作真实性结论。）

### 建议
（下一步行动建议）"""

RATING_RE = re.compile(
    r"特征符合度评级\**\s*[：:]\s*\**\s*"
    r"(基本符合|稍有差异|差异显著|差异明显|高度符合|存在显著差异)")
CONF_RE = re.compile(r"分析置信度\**\s*[：:]\s*\**\s*(高|中|低)")
SUGGEST_RE = re.compile(r"建议\**\s*[：:]\s*(.+)")

RATING_ORDER = ["基本符合", "稍有差异", "差异显著", "差异明显"]
# 兼容旧版模型输出/旧记录：归一到现行四档
RATING_ALIASES = {"高度符合": "基本符合", "存在显著差异": "差异显著"}


def norm_rating(rating: str) -> str:
    return RATING_ALIASES.get(rating, rating)

TOP_K = 5          # 每份检材 VLM 深析对数
ALGO_TOP_SHOW = 20  # 报告中算法排序表展示行数


def algo_rating_of(score: float) -> str:
    return score_band(score)  # 档位与参考评级同一套四档


def _algo_brief(algo: dict) -> str:
    """算法结果 → 提示词里的简明描述。"""
    lines = [f"- 综合算法相似度：{algo['score']}/100（{score_band(algo['score'])}）"]
    for name, c in algo.get("components", {}).items():
        lines.append(f"- {name}：{c['desc']}（归一化相似度 {c['similarity']}）")
    return "\n".join(lines)


def extract_features(llm, img_b64: str, label: str) -> dict:
    raw = llm.chat_with_images(SYSTEM, FEATURE_PROMPT + f"\n\n（本图角色：{label}）", img_b64)
    feat = extract_json(raw)
    if not feat:
        feat = {"raw_text": raw}
    feat["_label"] = label
    return feat


def compare_pair(llm, q_b64: str, s_b64: str, algo: dict,
                 s_label: str = "样本") -> dict:
    """检材-样本双图比对：算法量化 + VLM 可解释分析。

    两路互校（BIYIAN_VLM_TWOPASS=1，默认开）：先盲评（不给算法分项，消锚定），
    再算评（给算法分项），最后仲裁合并。任一环节失败则退回单路算评。
    """
    twopass = os.environ.get("BIYIAN_VLM_TWOPASS", "1") != "0"
    blind_md = ""
    if twopass:
        try:
            blind_md = llm.chat_with_images(SYSTEM, COMPARE_BLIND_PROMPT, [q_b64, s_b64]).strip()
        except Exception:  # noqa: BLE001
            blind_md = ""

    prompt = COMPARE_PROMPT.format(algo=_algo_brief(algo))
    if s_label and s_label != "样本":
        prompt += f"\n\n（图2样本说明：{s_label}）"
    md = llm.chat_with_images(SYSTEM, prompt, [q_b64, s_b64])
    if not md.strip():
        md = llm.chat_with_images(SYSTEM, prompt, [q_b64, s_b64])  # 空响应重试一次
    if not md.strip():
        md = ("（模型本次未返回该对比对的分析内容，请重新分析；"
              "算法量化结果仍有效，见排序表）")

    if blind_md:
        try:
            merged = llm.chat_with_images(
                SYSTEM,
                RECONCILE_PROMPT.format(blind=blind_md, with_algo=md.strip(),
                                        algo=_algo_brief(algo)),
                [q_b64, s_b64],
            ).strip()
            if merged:
                md = merged
        except Exception:  # noqa: BLE001
            pass

    rating = None
    m = RATING_RE.search(md)
    if m:
        rating = norm_rating(m.group(1))
    confidence = None
    m = CONF_RE.search(md)
    if m:
        confidence = m.group(1)
    suggestion = ""
    m = SUGGEST_RE.search(md)
    if m:
        suggestion = m.group(1).strip().splitlines()[0][:200]

    # 算法评级（用于与 VLM 互相校验）
    return {
        "sample_label": s_label,
        "markdown": md.strip(),
        "blind_markdown": blind_md,
        "rating": rating or "无法判断",
        "confidence": confidence or "低",
        "suggestion": suggestion or "建议由人工复核并考虑申请司法鉴定",
        "algo": algo,
        "algo_rating": algo_rating_of(algo["score"]),
        "decision": algo.get("decision", "uncertain"),
        "probability": algo.get("probability"),
    }


def aggregate_rating(ratings: list[str]) -> str:
    """多样本聚合：按档位多数；并列时取较优档（RATING_ORDER 由好到差）。"""
    from collections import Counter

    known = [r for r in ratings if r in RATING_ORDER]
    if not known:
        return "无法判断"
    counts = Counter(known)
    top = max(counts.values())
    tied = [r for r in RATING_ORDER if counts.get(r) == top]
    return tied[0]


def reconcile(vlm_rating: str, algo_rating: str, vlm_conf: str,
              decision: str | None = None, probability: float | None = None
              ) -> tuple[str, str, str]:
    """VLM 与算法互相校验：评级不一致时取保守方向，置信度降为低。

    模型未给出可解析评级（如「无法判断」或空）时，不以它一票否决：
    按算法几条特征值的加权占比出具评级，并标明来源与低置信度。

    decision（app.fusion 双阈值）为 uncertain 时强制降置信，并提示存疑/送检。
    """
    vlm_rating, algo_rating = norm_rating(vlm_rating), norm_rating(algo_rating)
    extra = ""
    if decision == "uncertain":
        ptxt = f"（校准概率 {probability:.0%}）" if probability is not None else ""
        extra = (f"算法双阈值决策为「存疑」{ptxt}，落在拒识带/档位边界，"
                 f"不作跨档硬判，建议补充样本或送检")
    if vlm_rating not in RATING_ORDER and algo_rating in RATING_ORDER:
        conf = "低"
        return (algo_rating, conf,
                (extra + "；" if extra else "")
                + f"模型未给出可解析评级（{vlm_rating or '空'}），"
                f"按算法特征加权结果出具「{algo_rating}」")
    if vlm_rating not in RATING_ORDER or algo_rating not in RATING_ORDER:
        return vlm_rating, "低" if extra else vlm_conf, extra
    vi, ai = RATING_ORDER.index(vlm_rating), RATING_ORDER.index(algo_rating)
    if vi == ai:
        return vlm_rating, ("低" if extra else vlm_conf), extra
    worst = RATING_ORDER[max(vi, ai)]
    return (worst, "低",
            (extra + "；" if extra else "")
            + f"模型评级（{vlm_rating}）与算法评级（{algo_rating}）不一致，"
            f"已按保守方向取「{worst}」，置信度降为「低」")


def vote_rating(deep: list[dict]) -> str:
    """按各比对对的「算法档位」投票（多数；并列取较优）。"""
    return aggregate_rating([d.get("algo_rating") or d.get("rating") for d in deep])


def _suggest_for(rating: str, confidence: str, pair_suggestion: str,
                 notes: list[str], append_notes: bool = True) -> str:
    if rating == "差异明显":
        suggestion = "比对发现本质差异特征，建议申请司法鉴定进一步核查，或补充更多同期样本"
    elif rating == "差异显著":
        suggestion = "差异点较多，建议补充样本（尽量同期、同工具、同书写条件）后再比对，必要时申请司法鉴定"
    elif confidence == "低":
        # 低置信可能来自图像质量、样本量、存疑带、模型分歧——不一律归咎于图片质量
        joined = "；".join(n for n in notes if n) if notes else ""
        if any(k in joined for k in ("模糊", "墨迹过少", "清晰度", "图像质量")):
            suggestion = "图片质量或特征可辨识度不足，建议重新采集清晰样本后再比对"
        elif any(k in joined for k in ("存疑", "拒识", "送检", "不一致")):
            suggestion = ("比对结果落在存疑带或算法与模型结论不一致，"
                          "建议补充同期样本并人工回看原图后综合判断，必要时送检")
        elif "样本仅" in joined or "书写变异" in joined:
            suggestion = "可用样本偏少，未估计书写人自身书写变异，建议补充同期、同书写条件样本后再比对"
        else:
            suggestion = "分析置信度不足，建议人工复核原图并补充可比样本后重新分析"
    else:
        suggestion = pair_suggestion
    if notes and append_notes:
        suggestion += "。" + "；".join(n for n in notes if n)
    return suggestion


_IMAGE_BAD_WORDS = ("模糊", "遮挡", "残缺", "分辨率", "过低", "过小", "污损", "破损",
                    "截断", "缺失", "不清", "重影", "曝光", "曝光过度")
# 模型常写「图像本身清晰，非因模糊所致」——先剔除否定片段，避免把清晰图误判为质量不足
_IMAGE_NEGATIONS = ("非因模糊", "并非模糊", "不是模糊", "非模糊", "非因图像模糊",
                    "图像本身清晰", "图像清晰", "清晰，非因", "清晰而非")


def _legibility(feat: dict | None) -> tuple[bool, str]:
    """特征里的可辨识性：(是否可识别, 不可识别原因)。默认视为可识别。"""
    leg = (feat or {}).get("legibility")
    if isinstance(leg, dict) and leg.get("recognizable") is False:
        return False, str(leg.get("reason") or "字体难以辨识")
    return True, ""


def _image_unusable(reason: str) -> bool:
    """不可识别的理由是否属于图像质量问题（模糊/遮挡/残缺等）。

    字形读不出（草书、花体、签名式写法）不等于不可比对；笔迹鉴定本就比对
    不可 OCR 的字形，不能因此把可比对的材料排除。
    """
    text = reason or ""
    for neg in _IMAGE_NEGATIONS:
        text = text.replace(neg, "")
    return any(w in text for w in _IMAGE_BAD_WORDS)



def _excluded_of(pairs: list[dict]) -> list[dict]:
    """被剔除样本清单（附理由），报告与复审包共用。"""
    return [
        {"sample_index": p["sample_index"],
         "sample_label": p["sample_label"],
         "score": p["algo"]["score"],
         "band": score_band(p["algo"]["score"]),
         "verdict": p["screen"]["verdict"],
         "reasons": p["screen"].get("reasons") or ["筛查未通过（未记录具体理由）"]}
        for p in pairs if not p["usable"]
    ]


def apply_assessment(q_out: list[dict], q_b64s: list[str]) -> None:
    """逐份检材计算评级依据与门控状态（compare_all 与人工纳入重算共用）。"""
    for i, block in enumerate(q_out):
        top = block["pairs"][0] if block["pairs"] else None
        n_usable = rating_mod.usable_count(block["pairs"])
        top_algo = top["algo"] if top else None
        g = rating_mod.gate(n_usable, top_algo)
        basis = rating_mod.basis_rows(top_algo) if top else []
        q_note = rating_mod.quality_note(top_algo) if top_algo else ""
        block["assessment"] = {
            "status": g["status"],
            "reason": g["reason"],
            "n_usable": n_usable,
            "min_samples": rating_mod.MIN_SAMPLES,
            "reference_score": top_algo["score"] if top_algo else None,
            "reference_band": score_band(top_algo["score"]) if top_algo else "",
            "reference_rating": algo_rating_of(top_algo["score"]) if top_algo else "",
            "reference_decision": (top_algo or {}).get("decision", ""),
            "reference_probability": (top_algo or {}).get("probability"),
            "quality_note": q_note,
            "agree_share": rating_mod.agree_share(basis) if basis else {},
            "sample_caveat": ("" if n_usable >= 3 else
                              f"可用样本仅 {n_usable} 份，未估计书写人自身书写变异，"
                              "评级按算法特征加权占比给出，置信度低"),
            "basis": basis,
            "noise_floor": (rating_mod.noise_floor(base64.b64decode(q_b64s[i]))
                            if top else {}),
        }
        if g["status"] == "insufficient":
            block["rating"] = "无法判断"
            block["confidence"] = "低"
            block["gate_reason"] = g["reason"]
            block["suggestion"] = (
                "本次无可用样本（全部经书写状态筛查剔除），无法出具特征符合度评级；"
                "建议在人工复审中复核筛除结论并重新纳入，或补充与检材同期、同书写工具、"
                "同书写条件的样本后重新分析。")
        else:
            extra_notes = []
            if n_usable < 3:
                extra_notes.append(
                    f"本次可用样本仅 {n_usable} 份，未估计书写人自身书写变异，"
                    "评级按算法特征加权占比给出，置信度低")
            if q_note:
                extra_notes.append(q_note)
            if (top_algo or {}).get("decision") == "uncertain":
                extra_notes.append("算法双阈值决策为存疑，建议补充样本或送检")
            if extra_notes and block.get("suggestion"):
                block["suggestion"] += "。" + "；".join(extra_notes)
            low_q = bool(top_algo) and rating_mod.is_low_quality(top_algo)
            uncertain = (top_algo or {}).get("decision") == "uncertain"
            if low_q or uncertain:
                block["confidence"] = "低"


def finalize_overall(q_out: list[dict]) -> tuple[str, str, str]:
    """聚合总体评级/置信度/建议（含门控与多检材说明）。"""
    gated = [b for b in q_out
             if (b.get("assessment") or {}).get("status") == "insufficient"]
    overall = ("无法判断" if gated
               else aggregate_rating([b["rating"] for b in q_out]))
    all_confs = [b["confidence"] for b in q_out]
    overall_conf = ("低" if gated or "低" in all_confs
                    else ("中" if "中" in all_confs else "高"))
    if gated:
        suggestion = gated[0]["suggestion"]
    elif any(b["pairs"] and not b["top_pairs"] for b in q_out):
        suggestion = ("可用样本为 0：其余样本经对照检材筛查判为无效"
                      "（如笔速过快/过慢、书写状态与检材不相当），"
                      "建议补充与检材书写模式、书写条件相同或相近的样本后重新比对"
                      "（GB/T 37239—2018 5.4.2.2）")
    else:
        all_notes: list[str] = []
        for b in q_out:
            all_notes.extend(d.get("note") or "" for d in (b.get("deep") or []) if d.get("note"))
            qa = (b.get("assessment") or {}).get("quality_note") or ""
            if qa:
                all_notes.append(qa)
            if (b.get("assessment") or {}).get("reference_decision") == "uncertain":
                all_notes.append("算法双阈值决策为存疑，建议补充样本或送检")
        suggestion = _suggest_for(overall, overall_conf,
                                  q_out[0]["suggestion"] if q_out else "",
                                  [n for n in all_notes if n],
                                  append_notes=False)
    if len(q_out) > 1:
        suggestion += "。" + "；".join(
            f"{b['label']}：{b['rating']}" for b in q_out)
    if gated and len(q_out) > 1:
        suggestion += "。" + "；".join(
            f"{b['label']}：样本 {b['assessment']['n_usable']} 份不足，未出具评级"
            for b in gated)
    return overall, overall_conf, suggestion


def include_pairs(llm, result: dict, q_b64s: list[str], s_b64s: list[str],
                  includes: list[dict]) -> dict:
    """人工复审后把被筛除样本重新纳入：重算算法分 + VLM 比对 + 评级/门控。

    includes：[{"q": 检材下标, "s": 样本下标, "reason": 人工纳入理由}]
    """
    q_out = result.get("questioned") or []
    sf = result.get("sample_features") or []
    result["sample_features"] = sf

    for inc in includes:
        i, j = int(inc.get("q", 0)), int(inc.get("s", 0))
        reason = str(inc.get("reason") or "").strip()
        block = q_out[i]
        label = next((p["sample_label"] for p in block["pairs"]
                      if p.get("sample_index") == j), f"样本{j + 1}")
        algo = compare_images(base64.b64decode(q_b64s[i]),
                              base64.b64decode(s_b64s[j]))
        pair = compare_pair(llm, q_b64s[i], s_b64s[j], algo, label)
        pair["rating"], pair["confidence"], pair["note"] = reconcile(
            pair["rating"], algo_rating_of(algo["score"]), pair["confidence"],
            decision=algo.get("decision"), probability=algo.get("probability"))
        rec = {
            "sample_index": j, "sample_label": label, "algo": algo,
            "algo_rating": algo_rating_of(algo["score"]),
            "screen": {"verdict": "可用（人工复核纳入）",
                       "reasons": [f"人工复审建议纳入：{reason}" if reason
                                   else "人工复审建议纳入比对"]},
            "usable": True, "deep": True, "ai_review": None, "reviewable": True,
        }
        rec.update({k: pair[k] for k in
                    ("markdown", "rating", "confidence", "suggestion", "note")})
        block["pairs"] = [p for p in block["pairs"]
                          if p.get("sample_index") != j] + [rec]
        block["pairs"].sort(key=lambda p: p["algo"]["score"], reverse=True)
        while len(sf) <= j:
            sf.append(None)
        if sf[j] is None:
            sf[j] = extract_features(llm, s_b64s[j], label)

    for block in q_out:
        block["top_pairs"] = [p for p in block["pairs"]
                              if p.get("usable") and p.get("deep")][:TOP_K]
        block["excluded"] = _excluded_of(block["pairs"])
        deep = block["top_pairs"]
        if deep:
            block["rating"] = vote_rating(deep)
            confs = [d["confidence"] for d in deep]
            block["confidence"] = ("低" if "低" in confs
                                   else ("中" if "中" in confs else "高"))
            block["suggestion"] = _suggest_for(
                block["rating"], block["confidence"],
                deep[0]["suggestion"] or "",
                [d["note"] for d in deep if d.get("note")])
        else:
            block["rating"] = "无法判断"
            block["confidence"] = "低"

    apply_assessment(q_out, q_b64s)
    overall, overall_conf, suggestion = finalize_overall(q_out)
    result["overall_rating"] = overall
    result["overall_confidence"] = overall_conf
    result["suggestion"] = suggestion
    return result


def reassess_legibility(result: dict, q_b64s: list[str]) -> tuple[dict, list]:
    """重判历史结果中的「不可识别」：仅图像质量问题保留，字形不可 OCR 的恢复可比对。

    返回 (result, [(检材, 样本), ...])，第二个元素为空表示无改动。
    """
    changed: list[tuple[str, str]] = []
    for block in result.get("questioned") or []:
        for rec in block.get("top_pairs") or []:
            ai = rec.get("ai_review") or {}
            reason = str(ai.get("reason") or "")
            if not reason:
                continue
            chunks = [c for c in re.split(r"[；;]", reason) if c.strip()]
            if any(_image_unusable(c) for c in chunks):
                continue  # 真的是图像质量问题，保留不可识别
            md = rec.get("markdown") or ""
            m = RATING_RE.search(md)
            if not m:
                continue  # 模型本身没给出评级，不臆造
            conf = CONF_RE.search(md)
            rec["ai_review_original"] = ai
            rec["rating"] = m.group(1)
            rec["confidence"] = conf.group(1) if conf else "低"
            rec["ai_review"] = None
            rec["reviewable"] = True
            rec["legibility_note"] = (
                "AI 曾把字形判为不可识读（" + reason + "），"
                "但笔画轮廓可辨，仍按可辨笔迹纳入比对")
            changed.append((block.get("label", ""), rec.get("sample_label", "")))
    if not changed:
        return result, []

    for block in result.get("questioned") or []:
        deep = [p for p in (block.get("top_pairs") or []) if p.get("deep")]
        if not deep:
            continue
        block["rating"] = vote_rating(deep)
        confs = [d["confidence"] for d in deep]
        block["confidence"] = ("低" if "低" in confs
                               else ("中" if "中" in confs else "高"))
        block["suggestion"] = _suggest_for(
            block["rating"], block["confidence"],
            deep[0].get("suggestion") or "",
            [d.get("note") for d in deep if d.get("note")])
    apply_assessment(result["questioned"], q_b64s)
    overall, conf, suggestion = finalize_overall(result["questioned"])
    result["overall_rating"] = overall
    result["overall_confidence"] = conf
    result["suggestion"] = suggestion
    return result, changed


def compare_all(llm, q_items: list[dict], samples: list[dict],
                top_k: int = TOP_K) -> dict:
    """总工作流：检材×样本全量算法量化 + 每份检材 Top-K VLM 深析 + 聚合。

    q_items / samples：[{"b64": png_base64, "label": 名称}, ...]
    """
    n_q, n_s = len(q_items), len(samples)

    # 1) 一次预处理（线程池）
    all_bytes = [base64.b64decode(it["b64"]) for it in q_items + samples]
    with ThreadPoolExecutor(max_workers=8) as ex:
        preps = list(ex.map(prepare, all_bytes))
    prep_q, prep_s = preps[:n_q], preps[n_q:]

    # 1.5) 扩展分析 CV 指标：检材（书写状态/书写环境）+ 样本书写状态
    with ThreadPoolExecutor(max_workers=8) as ex:
        extras_cv = list(ex.map(extras.analyze_image, all_bytes[:n_q]))
        sample_states = list(ex.map(dynamics.analyze_state, all_bytes[n_q:]))
        sample_form = list(ex.map(forensics.analyze, all_bytes[n_q:]))

    # 2) 全量算法量化（检材 × 样本 交叉，线程池）
    algos: dict[tuple[int, int], dict] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {(i, j): ex.submit(compare_prepared, prep_q[i], prep_s[j])
                for i in range(n_q) for j in range(n_s)}
        for key, fut in futs.items():
            algos[key] = fut.result()

    # 3) 每份检材：按算法相似度排序，取 Top-K 进入 VLM 深析
    #    样本可用性筛查（对照检材）：笔速过快/过慢、书写状态不相当等判为无效并剔除
    q_out = []
    deep_jobs = []          # (qi, rec) 需要 VLM 深析的对
    need_sample_idx = set()  # 深析涉及的样本（特征提取去重）
    for i, q in enumerate(q_items):
        q_state = extras_cv[i]["state"]
        ranked = sorted(range(n_s),
                        key=lambda j: algos[(i, j)]["score"], reverse=True)
        pairs = []
        for j in ranked:
            algo = algos[(i, j)]
            screen = dynamics.screen_sample(q_state, sample_states[j])
            form = sample_form[j] or {}
            if (form.get("verdict") == "复印件特征为主"
                    and form.get("confidence") == "高"):
                notes = "；".join(form.get("notes") or [])
                screen = {
                    "verdict": "无效",
                    "reasons": [f"明显复印件/打印件（{form['verdict']}，"
                                f"置信度 {form['confidence']}）"
                                + (f"：{notes}" if notes else "")],
                }
            pairs.append({
                "sample_index": j,
                "sample_label": samples[j].get("label") or f"样本{j + 1}",
                "algo": algo,
                "algo_rating": algo_rating_of(algo["score"]),
                "screen": screen,
                "usable": screen["verdict"] != "无效",
                "deep": False, "markdown": None, "rating": None,
                "confidence": None, "suggestion": None, "note": None,
            })
        top = [p for p in pairs if p["usable"]][:top_k]
        for rec in top:
            deep_jobs.append((i, rec))
            need_sample_idx.add(rec["sample_index"])
        # 被筛查剔除的样本：保留在结果里（附理由），供报告与人工复审核查
        excluded = [
            {"sample_index": p["sample_index"],
             "sample_label": p["sample_label"],
             "score": p["algo"]["score"],
             "band": score_band(p["algo"]["score"]),
             "verdict": p["screen"]["verdict"],
             "reasons": p["screen"].get("reasons") or ["筛查未通过（未记录具体理由）"]}
            for p in pairs if not p["usable"]
        ]
        q_out.append({"label": q.get("label") or f"检材{i + 1}",
                      "pairs": pairs, "top_pairs": top,
                      "excluded": excluded})

    # 4) VLM：检材特征（串行）→ 样本特征 + 深析比对（3 并发）
    for i, q in enumerate(q_items):
        q_out[i]["features"] = extract_features(
            llm, q["b64"], f"检材（有争议笔迹）{q_out[i]['label']}")

    sample_feats: list = [None] * n_s

    def _fetch_sample_feat(j: int) -> None:
        sample_feats[j] = extract_features(
            llm, samples[j]["b64"], samples[j].get("label") or "样本")

    def _fetch_pair(i: int, rec: dict) -> None:
        s = samples[rec["sample_index"]]
        pair = compare_pair(llm, q_items[i]["b64"], s["b64"],
                            rec["algo"], rec["sample_label"])
        pair["rating"], pair["confidence"], pair["note"] = reconcile(
            pair["rating"], pair["algo_rating"], pair["confidence"],
            decision=rec["algo"].get("decision"),
            probability=rec["algo"].get("probability"))
        rec.update({k: pair[k] for k in
                    ("markdown", "rating", "confidence", "suggestion", "note")})
        rec["deep"] = True

    def _fetch_extra(i: int) -> None:
        vlm = extras.interpret(llm, q_items[i]["b64"])
        merged = extras.merge_all(extras_cv[i], vlm, isinstance(llm, MockLLM))
        merged["label"] = q_out[i]["label"]
        merged["llm_mode"] = llm_kind(llm)
        q_out[i]["extras"] = merged

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(_fetch_sample_feat, j) for j in sorted(need_sample_idx)]
        futs += [ex.submit(_fetch_pair, i, rec) for i, rec in deep_jobs]
        futs += [ex.submit(_fetch_extra, i) for i in range(n_q)]
        for fut in futs:
            fut.result()

    # 4.5) 明显草书剔除：书体判为草书（非签名式）的样本不参与比对与评级
    for block in q_out:
        keep = []
        for rec in block["top_pairs"]:
            sf = sample_feats[rec["sample_index"]] or {}
            script = str(sf.get("script_type") or "")
            if "草书" in script and "签名" not in script:
                rec["usable"] = False
                rec["deep"] = False
                rec["screen"] = {
                    "verdict": "无效",
                    "reasons": [f"明显草书（书体判断：{script}），不列入特征评级"],
                }
            else:
                keep.append(rec)
        block["top_pairs"] = keep

    # 5) 可辨性复核：只有图像质量问题才判不可识别；
    #    花体/草书/签名式写法只要笔画可辨，仍应参与比对（不能因读不出字而排除）
    for i, block in enumerate(q_out):
        q_ok, q_why = _legibility(block.get("features"))
        for rec in block["top_pairs"]:
            if not rec.get("deep"):
                continue
            s_ok, s_why = _legibility(sample_feats[rec["sample_index"]])
            not_ok = []
            if not q_ok:
                not_ok.append(("检材", q_why))
            if not s_ok:
                not_ok.append(("样本", s_why))
            image_bad = [f"{role}：{why}" for role, why in not_ok
                         if _image_unusable(why)]
            style_only = [f"{role}：{why}" for role, why in not_ok
                          if not _image_unusable(why)]
            if image_bad:
                rec["ai_review"] = {"verdict": "不可识别", "reason": "；".join(image_bad)}
                rec["rating"] = "无法判断"
                rec["legibility_note"] = ""
            else:
                rec["ai_review"] = None
                rec["legibility_note"] = (
                    "AI 曾把字形判为不可识读（" + "；".join(style_only)
                    + "），但笔画轮廓可辨，仍按可辨笔迹纳入比对"
                    if style_only else "")
            rec["reviewable"] = rec["ai_review"] is None

    # 6) 每份检材聚合（按 Top-K 深析对的档位多数，并列取较优）
    for block in q_out:
        deep = [r for r in block["top_pairs"] if r["deep"]]
        if deep:
            block["rating"] = vote_rating(deep)
        elif block["pairs"] and any(
                "笔速" in r for p in block["pairs"]
                for r in (p.get("screen") or {}).get("reasons") or []):
            block["rating"] = "无法判断"  # 笔速过快/过慢，比对条件不具备
        else:
            block["rating"] = "无法判断"
        confs = [d["confidence"] for d in deep]
        block["confidence"] = ("低" if "低" in confs
                               else ("中" if "中" in confs else "高")) if deep else "低"
        if not block["pairs"]:
            block["suggestion"] = "无送检样本，无法比对"
        elif not deep:
            block["suggestion"] = ("可用样本为 0（其余样本经筛查判为无效，如笔速与检材不相当），"
                                   "建议补充与检材书写模式、书写条件相同或相近的样本后重新比对")
        else:
            block["suggestion"] = _suggest_for(
                block["rating"], block["confidence"],
                deep[0]["suggestion"] if deep else "",
                [d["note"] for d in deep if d.get("note")])
        n_bad = sum(1 for p in block["pairs"] if not p["usable"])
        if n_bad and block.get("suggestion"):
            block["suggestion"] += f"。样本筛查：{n_bad} 份样本判为无效（笔速过快/过慢或书写状态不相当），已剔除出比对"

    # 6.5) 评级依据与门控：≥1 份可用样本即评级；附分项依据与噪声底
    for block in q_out:
        block["excluded"] = _excluded_of(block["pairs"])
    apply_assessment(q_out, [it["b64"] for it in q_items])
    overall, overall_conf, suggestion = finalize_overall(q_out)

    package = {
        "questioned": [i for i in range(n_q) if _legibility(q_out[i].get("features"))[0]],
        "samples": [j for j in range(n_s)
                    if sample_feats[j] is not None and _legibility(sample_feats[j])[0]
                    and any(p["usable"] for p in q_out[i]["pairs"]
                            for i in range(n_q) if p["sample_index"] == j)],
    }

    # 样本可用性筛查汇总（逐份检材 × 样本）
    sample_screening = []
    for i, block in enumerate(q_out):
        for p in block["pairs"]:
            sample_screening.append({
                "questioned": block["label"],
                "sample_label": p["sample_label"],
                "verdict": p["screen"]["verdict"],
                "reasons": p["screen"]["reasons"],
            })

    return {
        "llm_mode": llm_kind(llm),
        "questioned": q_out,
        "sample_features": sample_feats,
        "package": package,
        "sample_screening": sample_screening,
        "overall_rating": overall,
        "overall_confidence": overall_conf,
        "suggestion": suggestion,
    }


def llm_kind(llm) -> str:
    return "mock" if isinstance(llm, MockLLM) else "vision"
