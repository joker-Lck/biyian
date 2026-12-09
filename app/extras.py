"""检材扩展分析编排：书写状态 + 书写环境（CV 指标 × VLM 解读互校）。

- CV 侧：app.dynamics 开源指标（客观测量）
- VLM 侧：一次视觉调用产出两方面可解释描述（EXTRA_PROMPT）
- 合并：CV 判定为主，VLM 作解释性补充；方向冲突时取保守（降置信度并注明）
"""
from __future__ import annotations

from app import dynamics
from app.llm import MockLLM, extract_json

EXTRA_SYSTEM = (
    "你是文书特征分析助手，为基层法律实务提供书写状态与书写环境的"
    "客观特征分析参考。只描述图片中可见的客观特征；不作真伪结论；"
    "不推断书写人的生理、心理或行为状态；证据不足时如实写明。"
)

EXTRA_PROMPT = """请对图片中的笔迹/签名完成两项观察（只看特征，不作同一性比对、不作真伪结论）。

一、书写状态特征：颤抖、迟疑停顿、流畅度、笔压、伪装或慢写迹象（只描述特征）。
二、书写环境与条件提示：工具类型、支撑面、布局空间、姿态（须用"提示/疑似"措辞）。

只输出 JSON（不要输出任何其他文字）：
{
  "state": {"tremor": "", "hesitation": "", "fluency": "", "pressure": "", "disguise": "",
            "summary": "", "confidence": "高/中/低"},
  "environment": {"tool": "", "surface": "", "layout": "", "posture": "",
                  "summary": "", "confidence": "高/中/低"}
}"""

_CONF_ORDER = {"高": 2, "中": 1, "低": 0}


def _merge_hint(cv: dict, vlm: dict, key_summary: str, mock: bool) -> dict:
    summary = (vlm or {}).get(key_summary) or cv.get("summary") or ""
    if mock and not summary:
        summary = "（mock）演示模式固定文本"
    confidence = (vlm or {}).get("confidence") or cv.get("confidence") or "低"
    cv_conf = cv.get("confidence") or "低"
    if _CONF_ORDER.get(cv_conf, 0) < _CONF_ORDER.get(str(confidence), 0):
        confidence = cv_conf
    out = {"cv": cv, "vlm": vlm or {}, "summary": summary, "confidence": confidence}
    if cv.get("judgment"):
        out["judgment"] = cv["judgment"]
    return out


def analyze_image(png_bytes: bytes) -> dict:
    """纯 CV：书写状态 + 书写环境（无模型调用）。"""
    return {"state": dynamics.analyze_state(png_bytes),
            "environment": dynamics.analyze_env(png_bytes)}


def interpret(llm, b64: str) -> dict:
    """VLM 一次调用产出两方面描述 JSON。"""
    raw = llm.chat_with_images(EXTRA_SYSTEM, EXTRA_PROMPT, b64)
    data = extract_json(raw)
    if not data:
        data = {"raw_text": raw}
    return data


def merge_all(cv: dict, vlm: dict, mock: bool) -> dict:
    """CV 指标与 VLM 描述合并为两方面结果。"""
    return {
        "state": _merge_hint(cv["state"], vlm.get("state") or {}, "summary", mock),
        "environment": _merge_hint(cv["environment"], vlm.get("environment") or {},
                                   "summary", mock),
    }


def full_analyze(llm, b64: str, png_bytes: bytes, label: str = "") -> dict:
    """CV 指标 + VLM 解读合并（检材逐份调用）。"""
    cv = analyze_image(png_bytes)
    vlm = interpret(llm, b64)
    out = merge_all(cv, vlm, isinstance(llm, MockLLM))
    out["label"] = label
    out["llm_mode"] = "mock" if isinstance(llm, MockLLM) else "vision"
    return out


def mock_extra_json() -> dict:
    """MockLLM 用：两方面固定演示 JSON（F10 防呆：全部标注 mock）。"""
    return {
        "state": {
            "tremor": "（mock）未见", "hesitation": "（mock）未见",
            "fluency": "（mock）流畅", "pressure": "（mock）均匀",
            "disguise": "（mock）未见",
            "summary": "（mock）演示模式固定文本，不代表真实分析结论",
            "confidence": "低",
        },
        "environment": {
            "tool": "（mock）硬笔类", "surface": "（mock）平整纸面",
            "layout": "（mock）间距均匀", "posture": "（mock）字轴一致",
            "summary": "（mock）演示模式固定文本，不代表真实分析结论",
            "confidence": "低",
        },
    }
