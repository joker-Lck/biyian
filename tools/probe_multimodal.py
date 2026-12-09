"""探针：验证视觉模型多图比对能力（临时脚本）。"""
import base64
import io
import json
import os
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def make_img(text: str, font_path: str, rotate: int = 0) -> bytes:
    img = Image.new("RGB", (600, 200), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, 60)
    d.text((40, 60), text, fill="black", font=font)
    if rotate:
        img = img.rotate(rotate, expand=True, fillcolor="white")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def main() -> None:
    fonts = {
        "kai": "C:\\Windows\\Fonts\\simkai.ttf",
        "song": "C:\\Windows\\Fonts\\simsun.ttc",
    }
    a = make_img("张伟签名", fonts["kai"])
    b = make_img("张伟签名", fonts["song"])
    base = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:54380/v1")
    key = os.environ.get("LLM_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "xiaomi/mimo-v2.6-pro")
    url = base.rstrip("/") + "/chat/completions"
    messages = [
        {"role": "system", "content": "你是图像分析助手。"},
        {"role": "user", "content": [
            {"type": "text", "text": "这里有两张图片，分别写着中文字。请分别说明两张图的字体/书写风格差异，以及文字内容是否相同。输出 50 字以内中文。"},
            {"type": "text", "text": "图1："},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(a)}},
            {"type": "text", "text": "图2："},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(b)}},
        ]},
    ]
    payload = {"model": model, "messages": messages, "temperature": 0, "stream": False}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    print("OK:", data["choices"][0]["message"]["content"])


if __name__ == "__main__":
    sys.exit(main())
