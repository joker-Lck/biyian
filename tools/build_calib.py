"""生成背景配对分布分位数表 → app/calib_data.py。

背景配对（"不同书写人"raw 分布，ECDF 归一化的参照系）来源：
1. 默认：OLHWDB parquet 随机跨书写人配对——真实书写人分布；
2. --fonts：字体渲染近似（无真实数据时的后备；深度模型对字体的余弦偏高，
   会把 ECDF 映射带偏，仅作后备）。

真实校准仍需同人/异人金标准配对集（见 docs/详细技术文档.md 4.4）。

用法：python tools/build_calib.py [--fonts] [--pairs 240]
"""
from __future__ import annotations

import argparse
import io
import random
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


def collect_font_pairs(n_pairs: int):
    fonts = [f for f in FONTS if Path(f).exists()]
    if len(fonts) < 4:
        raise SystemExit(f"可用字体不足（{len(fonts)}）")
    samples = []
    for fi, f in enumerate(fonts):
        for seed in (0, 1):
            samples.append((f, features.prepare(to_png(render(f, seed=fi * 17 + seed)))))
    pairs = []
    for (fa, pa), (fb, pb) in combinations(samples, 2):
        if fa != fb:
            pairs.append((pa, pb))
    return pairs[:n_pairs], f"{len(fonts)} 字体渲染背景包"


def collect_real_pairs(n_pairs: int, seed: int = 0, n_chars: int = 2):
    """OLHWDB 同字串异人配对（拼 n_chars 字行，与产品/评测负例同域）。"""
    import pyarrow.parquet as pq
    from collections import defaultdict
    files = sorted(Path("data/datasets/ms-olhwdb/data").glob("*.parquet"))
    if not files:
        return None, "无 parquet（退回字体包）"
    rng = random.Random(seed)
    by_writer: dict[int, dict[str, bytes]] = defaultdict(dict)
    for fp in files:
        t = pq.read_table(str(fp), columns=["image", "character", "writer_id"])
        for img, ch, w in zip(t.column("image").to_pylist(),
                              t.column("character").to_pylist(),
                              t.column("writer_id").to_pylist()):
            if img and img.get("bytes"):
                by_writer[int(w)].setdefault(str(ch), img["bytes"])
        if len(by_writer) >= 300:
            break
    cnt: dict[str, int] = defaultdict(int)
    for wm in by_writer.values():
        for c in wm:
            cnt[c] += 1
    common = [c for c, n in cnt.items() if n >= len(by_writer) // 2]
    rng.shuffle(common)
    common = common[:200]
    writers = list(by_writer)

    def compose(need: list[str], w: int) -> dict | None:
        wm = by_writer.get(w) or {}
        if any(c not in wm for c in need):
            return None
        imgs = [Image.open(io.BytesIO(wm[c])).convert("RGB") for c in need]
        gap = rng.randint(4, 18)
        wid = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
        hei = max(i.height for i in imgs)
        canvas = Image.new("RGB", (wid, hei + rng.randint(0, 8)), "white")
        x = 0
        for im in imgs:
            canvas.paste(im, (x, (hei - im.height) // 2 + rng.randint(-3, 3)))
            x += im.width + gap
        return features.prepare(to_png(canvas))

    pairs = []
    for _ in range(n_pairs * 4):
        if len(pairs) >= n_pairs:
            break
        need = rng.sample(common, n_chars)
        ws = [w for w in writers if all(c in (by_writer[w] or {}) for c in need)]
        if len(ws) < 2:
            continue
        a, b = rng.sample(ws, 2)
        pa, pb = compose(need, a), compose(need, b)
        if pa and pb:
            pairs.append((pa, pb))
    return pairs, f"OLHWDB 同 {n_chars} 字串异人 {len(pairs)} 对"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", action="store_true", help="用字体渲染包（后备）")
    ap.add_argument("--pairs", type=int, default=240)
    args = ap.parse_args()

    if args.fonts:
        pairs, tag = collect_font_pairs(args.pairs)
    else:
        pairs, tag = collect_real_pairs(args.pairs)
        if pairs is None:
            pairs, tag = collect_font_pairs(args.pairs)
    print(f"背景源：{tag}")

    values: dict[str, list[float]] = {}
    for pa, pb in pairs:
        raw = features.raw_pair(pa, pb)
        for k, v in raw.items():
            values.setdefault(k, []).append(float(v))

    tables = {}
    for k, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        q_vals = np.quantile(arr, PROBS).tolist()
        for i in range(1, len(q_vals)):
            if q_vals[i] <= q_vals[i - 1]:
                q_vals[i] = q_vals[i - 1] + 1e-6
        tables[k] = {"probs": PROBS, "vals": [round(v, 6) for v in q_vals]}
        print(f"  {k}: raw 范围 [{arr.min():.3f}, {arr.max():.3f}] 中位 {np.median(arr):.3f}")

    out = Path(__file__).resolve().parent.parent / "app" / "calib_data.py"
    lines = [
        '"""背景配对分布分位数表（tools/build_calib.py 自动生成，勿手改）。',
        "",
        f"背景源：{tag}。",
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
