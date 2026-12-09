"""生成背景配对分布分位数表 → app/calib_data.py。

背景包：同一段文字用不同 Windows 字体 + 抖动/旋转渲染（≈ 不同书写风格），
不同字体之间两两配对取 raw 分项值，按分位数落表。字体渲染只是近似，
真实校准需同人/异人金标准配对集（见 docs/详细技术文档.md 4.4）。

用法：python tools/build_calib.py
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app import features  # noqa: E402

TEXT = "张伟"
FONTS = [
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simkai.ttf",
    "C:/Windows/Fonts/simfang.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/STXINGKA.TTF",
    "C:/Windows/Fonts/STKAITI.TTF",
    "C:/Windows/Fonts/STZHONGS.TTF",
    "C:/Windows/Fonts/DENG.TTF",
    "C:/Windows/Fonts/simli.ttf",
    "C:/Windows/Fonts/msyhl.ttc",
    "C:/Windows/Fonts/STLITI.TTF",
]
PROBS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]


def render(font_path: str, seed: int, size: int = 96) -> Image.Image:
    rng = np.random.default_rng(seed)
    font = ImageFont.truetype(font_path, size)
    img = Image.new("RGB", (900, 260), (255, 255, 255))
    d = ImageDraw.Draw(img)
    x = 60.0
    for ch in TEXT:
        d.text((x, 70 + float(rng.integers(-8, 9))), ch, fill=(20, 20, 30), font=font)
        bbox = d.textbbox((0, 0), ch, font=font)
        x += (bbox[2] - bbox[0]) + 18 + float(rng.integers(-4, 5))
    angle = float(rng.uniform(-4, 4))
    return img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor="white")


def to_png(img: Image.Image) -> bytes:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    fonts = [f for f in FONTS if Path(f).exists()]
    if len(fonts) < 4:
        raise SystemExit(f"可用字体不足（{len(fonts)}），无法构建背景包")
    print(f"字体 {len(fonts)} 种 × 2 抖动种子 → {len(fonts) * 2} 张背景图")

    samples = []
    for fi, f in enumerate(fonts):
        for seed in (0, 1):
            png = to_png(render(f, seed=fi * 17 + seed))
            samples.append((f, features.prepare(png)))

    values: dict[str, list[float]] = {k: [] for k in features.WEIGHTS}
    n_pairs = 0
    for (fa, pa), (fb, pb) in combinations(samples, 2):
        if fa == fb:
            continue  # 只收不同字体（≈异书写风格）配对
        raw = features.raw_pair(pa, pb)
        for k, v in raw.items():
            values[k].append(float(v))
        n_pairs += 1
    print(f"背景配对 {n_pairs} 对")

    tables = {}
    for k, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        q_vals = np.quantile(arr, PROBS).tolist()
        # 保证严格递增，便于 np.interp
        for i in range(1, len(q_vals)):
            if q_vals[i] <= q_vals[i - 1]:
                q_vals[i] = q_vals[i - 1] + 1e-6
        tables[k] = {"probs": PROBS, "vals": [round(v, 6) for v in q_vals]}
        print(f"  {k}: raw 范围 [{arr.min():.3f}, {arr.max():.3f}] 中位 {np.median(arr):.3f}")

    out = Path(__file__).resolve().parent.parent / "app" / "calib_data.py"
    lines = [
        '"""背景配对分布分位数表（tools/build_calib.py 自动生成，勿手改）。',
        "",
        f"字体渲染背景包：{len(fonts)} 字体 × 2 种子，{n_pairs} 对不同字体配对。",
        "真实金标准配对集就绪后请重新生成本表。",
        '"""',
        "",
        "QUANTILES = {",
    ]
    for k, t in tables.items():
        lines.append(f'    "{k}": {{"probs": {t["probs"]}, "vals": {t["vals"]}}},')
    lines.append("}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()
