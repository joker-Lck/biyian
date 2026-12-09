"""把 CASIA-OLHWDB parquet 镜像转换为训练目录 data/train_raw/<writer_id>/*.png。

来源：ModelScope AlienKevin/CASIA-OLHWDB1.0（parquet: image.bytes + character + writer_id）。
目录结构约定与 tools/train_embed.py --data-dir 一致。

用法：python tools/build_train_raw.py [--src data/datasets/ms-olhwdb/data]
      [--out data/train_raw] [--min-per-writer 20] [--max-per-writer 100]
"""
from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/datasets/ms-olhwdb/data"))
    ap.add_argument("--out", type=Path, default=Path("data/train_raw"))
    ap.add_argument("--min-per-writer", type=int, default=20)
    ap.add_argument("--max-per-writer", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(args.src.glob("*.parquet"))
    if not files:
        raise SystemExit(f"{args.src} 下没有 parquet 文件")

    # 第一遍：按书写人收集样本索引（图字节不落内存）
    samples: dict[int, list[tuple[bytes, str]]] = {}
    total_rows = 0
    for fp in files:
        t = pq.read_table(fp, columns=["image", "character", "writer_id"])
        imgs = t.column("image").to_pylist()
        chars = t.column("character").to_pylist()
        wids = t.column("writer_id").to_pylist()
        for img, ch, w in zip(imgs, chars, wids):
            if not img or not img.get("bytes"):
                continue
            samples.setdefault(int(w), []).append((img["bytes"], str(ch)))
        total_rows += t.num_rows
        print(f"读入 {fp.name}: 累计 {total_rows} 行 / {len(samples)} 位书写人")

    # 平衡采样：过少弃用，过多截断
    rng = random.Random(args.seed)
    kept = 0
    for w in sorted(samples):
        rows = samples[w]
        if len(rows) < args.min_per_writer:
            continue
        rng.shuffle(rows)
        rows = rows[: args.max_per_writer]
        wdir = args.out / f"w{w:04d}"
        wdir.mkdir(parents=True, exist_ok=True)
        for i, (png, ch) in enumerate(rows):
            # 校验可解码后再落盘
            try:
                Image.open(io.BytesIO(png)).verify()
            except Exception:  # noqa: BLE001
                continue
            safe = ch if ch.isalnum() else "_"
            (wdir / f"{i:04d}_{safe}.png").write_bytes(png)
            kept += 1

    n_w = len([d for d in args.out.iterdir() if d.is_dir() and any(d.iterdir())])
    print(f"完成：{kept} 张 / {n_w} 位书写人 → {args.out}")
    print(f"（原始 {total_rows} 行，书写人 {len(samples)} 位；"
          f"门槛 {args.min_per_writer} 张/人，上限 {args.max_per_writer} 张/人）")


if __name__ == "__main__":
    main()
