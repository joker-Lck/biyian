"""LLM 客户端：OpenAI 兼容端点（MiMo / Qwen-DashScope / vLLM / Ollama 等）+ 离线 mock。

视觉能力：`chat_with_images` 支持单图/多图（image_url content parts），
多图用于检材-样本并排比对，单图用于特征提取。

接入 Qwen 系视觉模型（任意 OpenAI 兼容端点）：
  LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  LLM_API_KEY=sk-...
  LLM_MODEL=qwen-vl-max / qwen2.5-vl-72b-instruct / <你部署里的 model id>
可选：
  LLM_MAX_TOKENS=8192   LLM_TIMEOUT=240   LLM_IMAGE_DETAIL=high|auto
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path


class LLMError(RuntimeError):
    pass


def _load_dotenv() -> None:
    """项目根 .env → 填充未设置的 LLM_* 环境变量（不覆盖显式设置）。"""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key.startswith("LLM_") and key not in os.environ and val:
            os.environ[key] = val


def _chat_url(base_url: str) -> str:
    """归一化到 .../chat/completions（兼容是否带 /v1 的 base）。"""
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if not url.endswith("/v1"):
        url += "/v1"
    return url + "/chat/completions"


def _post_messages(base_url: str, api_key: str, model: str,
                   messages: list, timeout: int = 120) -> str:
    url = _chat_url(base_url)
    try:
        max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "8192"))
    except ValueError:
        max_tokens = 8192
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "stream": False,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = ""
        try:
            body = err.read().decode("utf-8", errors="replace")[:500]
        except Exception:  # noqa: BLE001
            pass
        raise LLMError(f"LLM 调用失败 HTTP {err.code}：{body or err}") from err
    except Exception as err:  # noqa: BLE001
        raise LLMError(f"LLM 调用失败：{err}") from err
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as err:
        raise LLMError(f"LLM 响应格式异常：{data}") from err
    # Qwen 思考型模型可能把正文放在 content，思考放在 reasoning_content
    content = msg.get("content")
    if isinstance(content, list):
        # 某些端点返回 content parts
        content = "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    if not content or not str(content).strip():
        content = msg.get("reasoning_content") or ""
    return str(content) if content is not None else ""


def _image_part(b64: str, detail: str | None = None) -> dict:
    """OpenAI/Qwen 兼容的 image_url content part。"""
    url = "data:image/png;base64," + b64
    part = {"type": "image_url", "image_url": {"url": url}}
    if detail:
        part["image_url"]["detail"] = detail
    return part


class OpenAICompatLLM:
    """通用 OpenAI 兼容客户端（MiMo / Qwen / vLLM / Ollama…）。"""

    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model

    def chat(self, system: str, user: str) -> str:
        return _post_messages(self.base_url, self.api_key, self.model, [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ])

    def chat_with_images(self, system: str, prompt: str,
                         images_b64: list[str] | str) -> str:
        """视觉对话：1~N 张 PNG base64 + 指令。"""
        if isinstance(images_b64, str):
            images_b64 = [images_b64]
        detail = os.environ.get("LLM_IMAGE_DETAIL", "").strip() or None
        content: list[dict] = [{"type": "text", "text": prompt}]
        for i, b64 in enumerate(images_b64, 1):
            if len(images_b64) > 1:
                content.append({"type": "text", "text": f"图{i}："})
            content.append(_image_part(b64, detail))
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        try:
            timeout = int(os.environ.get("LLM_TIMEOUT", "240"))
        except ValueError:
            timeout = 240
        return _post_messages(self.base_url, self.api_key, self.model,
                              messages, timeout=timeout)


class MockLLM:
    """离线模拟：不看图，按提示词特征产出固定的结构化比对结果。

    仅用于测试与降级演示，不代表真实模型能力。
    """

    def chat(self, system: str, user: str) -> str:
        return "（mock 模式：笔迹比对需视觉模型，请配置 LLM_* 环境变量）"

    def chat_with_images(self, system: str, prompt: str,
                         images_b64: list[str] | str) -> str:
        n = 1 if isinstance(images_b64, str) else len(images_b64)
        if "两项观察" in prompt:  # extras 综合扩展分析（状态/环境）
            from app.extras import mock_extra_json
            return json.dumps(mock_extra_json(), ensure_ascii=False)
        if "提取" in prompt or "特征" in prompt and n == 1:
            role = prompt.rsplit("（本图角色：", 1)[-1]
            cursive = "草书" in role
            return json.dumps({
                "legibility": {"recognizable": not cursive,
                               "reason": "草书，笔画连绵难以辨识" if cursive else ""},
                "content": "（mock）示例文字",
                "layout": {"slant": "（mock）略向右倾", "spacing": "（mock）字距均匀",
                           "position": "（mock）居中占页面 1/2"},
                "structure": {"proportion": "（mock）方形", "balance": "（mock）重心平稳",
                              "outline": "（mock）方正", "component": "（mock）左右均等"},
                "strokes": {"start": "（mock）尖入", "end": "（mock）顿收",
                            "turn": "（mock）方折", "thickness": "（mock）均匀",
                            "connection": "（mock）少连笔"},
                "habits": ["（mock）习惯1"],
                "dynamic": {"pressure": "（mock）适中", "fluency": "（mock）流畅",
                            "speed": "（mock）中等"},
            }, ensure_ascii=False)
        rating = "存在显著差异" if n >= 2 else "基本符合"
        return (
            "### 符合点\n1. **（mock）字形结构**：两份笔迹均为方形结构\n\n"
            "### 差异点\n1. **（mock）笔画形态**：起笔方式不同 | 性质：本质差异 | 说明：mock 固定输出\n\n"
            "### 综合评述\n（mock）离线模拟结果，仅用于流程测试。\n\n"
            "### 比对结果参考\n"
            f"- 特征符合度评级：{rating}\n- 分析置信度：低\n"
            "- 建议：mock 模式仅供流程演示，请配置真实视觉模型后使用。\n\n"
            "⚠ 以上评级、置信度与比对描述均为**离线演示模式固定文本**，非真实分析结果。\n"
        )


def extract_json(text: str) -> dict:
    """从容错的模型输出中提取 JSON 对象。"""
    text = text.strip().replace("\uff5b", "{").replace("\uff5d", "}")
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        if start == -1:
            return {}
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    text = text[start: i + 1]
                    break
    for cand in (text.replace("\u201c", '"').replace("\u201d", '"'), text):
        cand = re.sub(r",\s*([}\]])", r"\1", cand)
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return {}


def get_llm(kind: str = "auto") -> OpenAICompatLLM | MockLLM:
    if kind == "mock":
        return MockLLM()
    _load_dotenv()
    base = os.environ.get("LLM_BASE_URL", "")
    key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")
    if kind in ("auto", "api", "mimo") and base and key and model:
        return OpenAICompatLLM(base, key, model)
    if kind in ("api", "mimo"):
        raise LLMError(
            "缺少 LLM 配置。请设置环境变量 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL，"
            "或使用 --llm mock 离线运行。MiMoCode 端点可用 `mimo llm-server issue --json` 获取。"
        )
    return MockLLM()
