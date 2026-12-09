"""生成演示样例图片：用不同字体/变换模拟不同书写人。

样例集：
- 张三（writer_a）：楷体基底 —— 检材 + 2 张样本（模拟同一人）
- 李四（writer_b）：隶书基底 —— 1 张样本（模拟不同人）
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "demo" / "samples"

FONTS = {
    "a": "C:\\Windows\\Fonts\\simkai.ttf",
    "b": "C:\\Windows\\Fonts\\SIMLI.TTF",
}

TEXT = "张伟"


def render(font_path: str, text: str, seed: int, size: int = 72) -> Image.Image:
    rng = random.Random(seed)
    W, H = 800, 240
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, size)

    # 逐字轻微抖动，模拟手写波动
    x = 60 + rng.randint(-15, 15)
    y = 70 + rng.randint(-12, 12)
    for ch in text:
        d.text((x, y + rng.randint(-6, 6)), ch, fill=(20, 20, 30), font=font)
        bbox = d.textbbox((0, 0), ch, font=font)
        x += (bbox[2] - bbox[0]) + rng.randint(8, 22)

    rot = rng.uniform(-4, 4)
    img = img.rotate(rot, expand=False, fillcolor="white", resample=Image.BICUBIC)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    return img


def generate_all() -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [
        ("writer_a-检材.png", "a", 11),
        ("writer_a-样本1.png", "a", 22),
        ("writer_a-样本2.png", "a", 33),
        ("writer_b-样本1.png", "b", 44),
    ]
    out = []
    for name, key, seed in specs:
        p = OUT / name
        render(FONTS[key], TEXT, seed).save(p)
        out.append(str(p))
    return out


if __name__ == "__main__":
    for p in generate_all():
        print(p)
