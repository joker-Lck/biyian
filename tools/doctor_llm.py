"""视觉模型连通性体检：验证 OpenAI 兼容端点（MiMo / Qwen / vLLM / Ollama…）能否看图。

用法：
  python tools/doctor_llm.py              # 读 .env / 环境变量
  python tools/doctor_llm.py --mock       # 只验证本地 mock 路径

输出：端点、模型、文本问答、单图、双图比对 三档结果；任一失败退出码非 0。
"""
from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app.llm import LLMError, MockLLM, OpenAICompatLLM, get_llm  # noqa: E402


def _img(text: str, font_path: str | None, rotate: int = 0) -> str:
    img = Image.new("RGB", (520, 160), "white")
    d = ImageDraw.Draw(img)
    font = None
    if font_path and Path(font_path).exists():
        font = ImageFont.truetype(font_path, 56)
    if font is None:
        font = ImageFont.load_default()
    d.text((30, 50), text, fill="black", font=font)
    if rotate:
        img = img.rotate(rotate, expand=True, fillcolor="white")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    import base64
    return base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="使用离线 MockLLM")
    args = ap.parse_args()

    if args.mock:
        llm = MockLLM()
        kind = "mock"
        print("模式：mock（离线演示，不发外网）")
    else:
        from app.llm import _load_dotenv
        _load_dotenv()
        kind = "api"
        print(f"LLM_BASE_URL = {os.environ.get('LLM_BASE_URL', '')!r}")
        print(f"LLM_MODEL    = {os.environ.get('LLM_MODEL', '')!r}")
        print(f"LLM_API_KEY  = {'<set>' if os.environ.get('LLM_API_KEY') else '<empty>'}")
        llm = get_llm("auto")
        if isinstance(llm, MockLLM):
            print("未配置完整 LLM_*，当前会落到 mock。请填写 .env 后重试。")
            return 1

    kai = "C:/Windows/Fonts/simkai.ttf"
    song = "C:/Windows/Fonts/simsun.ttc"
    ok = True

    # 1) 文本
    try:
        t = llm.chat("你是助手。", "用五个汉字回答：笔迹比对。")
        print(f"[1 文本] OK  → {t[:60]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"[1 文本] FAIL → {e}")
        ok = False

    # 2) 单图
    try:
        a = _img("张伟签名", kai)
        r = llm.chat_with_images("你是图像分析助手。", "图中写了什么？用不超过10个字回答。", a)
        print(f"[2 单图] OK  → {r[:80]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"[2 单图] FAIL → {e}")
        ok = False

    # 3) 双图比对（产品主链路）
    try:
        a = _img("张伟签名", kai)
        b = _img("张伟签名", song, rotate=2)
        r = llm.chat_with_images(
            "你是笔迹比对分析助手。",
            "图1为检材、图2为样本。用不超过40字说明两图书写风格异同。",
            [a, b],
        )
        print(f"[3 双图] OK  → {r[:100]!r}")
    except LLMError as e:
        print(f"[3 双图] FAIL → {e}")
        ok = False
    except Exception as e:  # noqa: BLE001
        print(f"[3 双图] FAIL → {e}")
        ok = False

    print()
    if ok:
        print("体检通过：该端点可作为笔鉴的视觉模型（含多图比对）。")
        print("下一步：python -m app.server --port 8011 后走网页/CLI 比对。")
        return 0
    print("体检未通过：请检查 BASE_URL 是否 OpenAI 兼容、模型是否支持视觉（image_url）、密钥与配额。")
    print("Qwen 参考：BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1  "
          "MODEL=qwen-vl-max 或你部署里的 vision 模型 id。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
