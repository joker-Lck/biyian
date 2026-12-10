"""把公开笔迹数据集转换为训练目录 data/train_raw/<writer_id>/*.png。

支持的来源（--mode）：
- olhwdb：ModelScope AlienKevin/CASIA-OLHWDB1.0 parquet（image.bytes + writer_id）；
- iam：IAM_Handwriting.tar.gz 的 lines/ 子集（文件名 a01-000u-00-00.png → 书写人 a01）。

目录结构约定与 tools/train_embed.py --data-dir 一致；不同来源用 --prefix 区分书写人命名空间。

用法：
  python tools/build_train_raw.py --mode olhwdb --src data/datasets/ms-olhwdb/data
  python tools/build_train_raw.py --mode iam --src data/datasets/ms-iam/raw/IAM_Handwriting.tar.gz \
      --prefix i --min-per-writer 5 --max-per-writer 20
"""
from __future__ import annotations

import argparse
import io
import random
import tarfile
from pathlib import Path

from PIL import Image


def load_olhwdb(src: Path) -> dict[str, list[tuple[bytes, str]]]:
    import pyarrow.parquet as pq
    samples: dict[str, list[tuple[bytes, str]]] = {}
    total = 0
    for fp in sorted(src.glob("*.parquet")):
        t = pq.read_table(fp, columns=["image", "character", "writer_id"])
        imgs = t.column("image").to_pylist()
        chars = t.column("character").to_pylist()
        wids = t.column("writer_id").to_pylist()
        for img, ch, w in zip(imgs, chars, wids):
            if img and img.get("bytes"):
                samples.setdefault(str(int(w)), []).append((img["bytes"], str(ch)))
        total += t.num_rows
        print(f"读入 {fp.name}: 累计 {total} 行 / {len(samples)} 位书写人")
    return samples


def load_iam(src: Path) -> dict[str, list[tuple[bytes, str]]]:
    samples: dict[str, list[tuple[bytes, str]]] = {}
    with tarfile.open(src, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or "/lines/" not in m.name or not m.name.lower().endswith(".png"):
                continue
            fname = Path(m.name).name
            writer = fname.split("-")[0]  # a01-000u-00-00.png → a01
            data = tf.extractfile(m).read()
            samples.setdefault(writer, []).append((data, fname[:-4]))
    print(f"读入 IAM tar: {sum(len(v) for v in samples.values())} 行 / {len(samples)} 位书写人")
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["olhwdb", "iam"], default="olhwdb")
    ap.add_argument("--src", type=Path, default=Path("data/datasets/ms-olhwdb/data"))
    ap.add_argument("--out", type=Path, default=Path("data/train_raw"))
    ap.add_argument("--prefix", default="w")
    ap.add_argument("--min-per-writer", type=int, default=20)
    ap.add_argument("--max-per-writer", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    samples = load_olhwdb(args.src) if args.mode == "olhwdb" else load_iam(args.src)

    rng = random.Random(args.seed)
    kept = 0
    for w in sorted(samples):
        rows = samples[w]
        if len(rows) < args.min_per_writer:
            continue
        rng.shuffle(rows)
        rows = rows[: args.max_per_writer]
        wdir = args.out / f"{args.prefix}{w}"
        wdir.mkdir(parents=True, exist_ok=True)
        for i, (png, tag) in enumerate(rows):
            try:
                Image.open(io.BytesIO(png)).verify()
            except Exception:  # noqa: BLE001
                continue
            safe = "".join(c if c.isalnum() else "_" for c in tag)[:20]
            (wdir / f"{i:04d}_{safe}.png").write_bytes(png)
            kept += 1

    n_w = len([d for d in args.out.iterdir() if d.is_dir() and any(d.iterdir())])
    print(f"完成：新增 {kept} 张；{args.out} 共 {n_w} 位书写人")
    print(f"（门槛 {args.min_per_writer} 张/人，上限 {args.max_per_writer} 张/人，前缀 {args.prefix}）")


if __name__ == "__main__":
    main()
