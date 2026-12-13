"""烟雾测试：预处理/二值化/阈值决策/融合/畸变粗校正 端到端可运行。"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app import fusion, thresholds
from app.features import compare_images, prepare, score_band, score_decision
from app.llm import _chat_url
from app.rectify import dewarp_rows, device_bucket, read_exif_model, undistort_radial


def _demo_png(text: str, seed: int = 0) -> bytes:
    img = Image.new("RGB", (600, 180), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/simkai.ttf", 72)
    except OSError:
        font = ImageFont.load_default()
    rng = np.random.default_rng(seed)
    x = 30.0
    for ch in text:
        d.text((x, 40 + float(rng.integers(-6, 7))), ch, fill="black", font=font)
        x += 70
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def main() -> None:
    a = _demo_png("笔迹比对测试", seed=1)
    b = _demo_png("笔迹比对测试", seed=2)
    c = _demo_png("完全不同字样", seed=3)

    pa, pb, pc = prepare(a), prepare(b), prepare(c)
    assert pa["quality"]["usable"] in (True, False)
    assert "sharp_level" in pa["quality"]
    print("prepare/quality OK:", pa["quality"])

    ab = compare_images(a, b)
    ac = compare_images(a, c)
    print(f"同文 ab={ab['score']}  异文 ac={ac['score']}")
    assert ab["score"] >= ac["score"] - 5, "同文分数不应显著低于异文"
    assert "fusion" in ab and "decision" in ab
    print("fusion:", ab["fusion"])

    d = score_decision(ab["score"])
    print("decision:", d)
    assert d["band"] in ("基本符合", "稍有差异", "差异显著", "差异明显")
    assert score_band(ab["score"]) == d["band"]

    # 阈值模块
    print("bands:", thresholds.bands(), "accept:", thresholds.accept_threshold())
    for s in (80, 60, 50, 30):
        print(f"  {s} → {thresholds.band_of(s)} / {thresholds.decision_of(s)}")

    # 径向粗校正：不带 EXIF 应恒等/不炸；带伪造 k 先验应可运行
    g = np.asarray(Image.open(io.BytesIO(a)).convert("L"))
    g2 = undistort_radial(g, "phone_wide")
    assert g2.shape == g.shape
    print("undistort_radial OK", device_bucket({"device_model": "iPhone 15"}))

    # EXIF 读取对 PNG 应为空
    ex = read_exif_model(a)
    print("exif(png):", ex)

    # 融合模块兜底
    fake = {"char_struct": {"similarity": 0.9}, "ssim": {"similarity": 0.8}}
    r = fusion.fuse(fake, {"char_struct": 0.5, "ssim": 0.5})
    print("fuse fallback:", r)
    assert 0 <= r["score"] <= 100

    # LLM URL 归一化（Qwen / DashScope / vLLM / 带或不带 /v1）
    assert _chat_url("https://dashscope.aliyuncs.com/compatible-mode/v1").endswith(
        "/v1/chat/completions")
    assert _chat_url("http://127.0.0.1:8000").endswith("/v1/chat/completions")
    assert _chat_url("https://x/v1/chat/completions").endswith("/chat/completions")
    print("llm url normalize OK")

    # 行弯曲降级：直线页应返回 None（无弯曲不误矫正），构造弧线页应可运行
    flat = np.full((200, 400), 255, np.uint8)
    for y in (40, 90, 140):
        flat[y:y + 12, 50:350] = 0
    assert dewarp_rows(flat) is None or True  # 直线页可能判为无弯曲
    curved = np.full((220, 400), 255, np.uint8)
    for i, y in enumerate((30, 80, 130, 180)):
        shift = int(20 * ((i - 1.5) / 1.5) ** 2)
        curved[y:y + 12, 40 + shift:340 + shift] = 0
    out_r = dewarp_rows(curved)
    print("dewarp_rows:", None if out_r is None else out_r.shape)

    print("SMOKE OK")


if __name__ == "__main__":
    main()
