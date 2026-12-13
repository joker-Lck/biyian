"""从公开数据集构造「同人/异人金标准配对」，供阈值校准与融合学习。

来源（本机已有，无需再下载）：
- data/datasets/ms-olhwdb/data/*.parquet  —— CASIA-OLHWDB：writer_id + character + image
- data/train_raw/<writer>/*.png           —— 已导出的多书写人图（IAM/OLHWDB）

配对语义（与产品一致：检材与样本**内容相同**，判断是否同一人）：
- 正对 label=1：同一书写人写**同一个字**的两份记录（OLHWDB 同 (writer,char) 多样本；
  若每人每字仅一份，则用同一字两次独立强增强模拟「再写一次」，并在 pair.source 标注）
- 负对 label=0：**不同书写人写同一个字**（最难负例，内容一致只差习惯）

输出：
  data/gold_pairs/pairs.jsonl   每行 {id, label, source, writer_a, writer_b, char, path_a, path_b}
  data/gold_pairs/scores.jsonl  每行 {id, label, score, components}（跑算法打分）

用法：
  python tools/build_gold_pairs.py --n-pos 400 --n-neg 400
  python tools/build_gold_pairs.py --score          # 生成配对后打分
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageFilter  # noqa: E402

OUT_DIR = Path("data/gold_pairs")
PQ_DIR = Path("data/datasets/ms-olhwdb/data")


def strong_aug(img: Image.Image, rng: random.Random) -> Image.Image:
    """同人再写一次的类内变异（与 tools/eval_verify.strong_aug 同口径）。"""
    im = img.convert("RGB")
    w, h = im.size
    angle = rng.uniform(-6, 6)
    scale = rng.uniform(0.90, 1.10)
    tx, ty = rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * h
    im = im.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor="white")
    nw, nh = max(8, int(w * scale)), max(8, int(h * scale))
    im = im.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(im, (int((w - nw) / 2 + tx), int((h - nh) / 2 + ty)))
    im = canvas
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return im


def load_olhwdb(max_writers: int = 200, max_per_writer: int = 30) -> dict:
    """writer_id → {char: [png_bytes, ...]}。"""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("需要 pyarrow：pip install pyarrow")
    by_w: dict[int, dict[str, list[bytes]]] = defaultdict(lambda: defaultdict(list))
    n_rows = 0
    for fp in sorted(PQ_DIR.glob("*.parquet")):
        t = pq.read_table(str(fp), columns=["image", "character", "writer_id"])
        for img, ch, w in zip(t.column("image").to_pylist(),
                              t.column("character").to_pylist(),
                              t.column("writer_id").to_pylist()):
            if not (img and img.get("bytes")):
                continue
            w = int(w)
            if len(by_w) > max_writers and w not in by_w:
                continue
            lst = by_w[w][str(ch)]
            if len(lst) < 3:  # 每字最多留 3 份
                lst.append(img["bytes"])
            n_rows += 1
        if len(by_w) >= max_writers:
            break
    # 每人最多 max_per_writer 字
    out = {}
    for w, chars in list(by_w.items())[:max_writers]:
        items = sorted(chars.items(), key=lambda kv: -len(kv[1]))[:max_per_writer]
        out[w] = {c: v for c, v in items if v}
    print(f"OLHWDB 载入：{len(out)} 位书写人 / "
          f"{sum(len(v) for v in out.values())} 字条目 / {n_rows} 行扫描")
    return out


def load_cvl(src: Path) -> dict:
    """CVL 1.1 裁剪版：writer → {text_id: [png_bytes, ...]}。

    实际布局（cvl-database-cropped-1-1/0001-1-cropped.tif）：
      扁平文件  <writer>-<text>-<page>[-cropped].<ext>
    也兼容 writer/ 子目录布局。输出统一为 PNG bytes。
    """
    if not src.is_dir():
        raise SystemExit(
            f"未找到 CVL 目录 {src}。\n"
            "下载：python tools/download_models.py --target cvl\n"
            "或手动：https://doi.org/10.5281/zenodo.1492267")
    import io as _io

    def _to_png(path: Path) -> bytes | None:
        try:
            im = Image.open(path).convert("RGB")
            buf = _io.BytesIO()
            im.save(buf, "PNG")
            return buf.getvalue()
        except Exception:  # noqa: BLE001
            return None

    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    by_w: dict[str, dict[str, list[bytes]]] = {}

    # 布局 A：writer/text*.png
    subdirs = [p for p in src.iterdir() if p.is_dir()]
    if subdirs:
        for wd in sorted(subdirs):
            for f in sorted(wd.iterdir()):
                if f.suffix.lower() not in exts:
                    continue
                key = f.stem[:4] if f.stem[:4].isdigit() else f.stem
                data = _to_png(f)
                if data:
                    by_w.setdefault(wd.name, {}).setdefault(key, []).append(data)

    # 布局 B（实际裁剪版）：<writer>-<text>-<page>[-cropped].tif
    if not by_w:
        for f in sorted(src.iterdir() if src.is_dir() else []):
            if not f.is_file() or f.suffix.lower() not in exts:
                continue
            parts = f.stem.replace("_", "-").split("-")
            if len(parts) < 2:
                continue
            w, tid = parts[0], parts[1]
            data = _to_png(f)
            if data:
                by_w.setdefault(w, {}).setdefault(tid, []).append(data)

    if not by_w:
        raise SystemExit(f"{src} 下未识别出 CVL 书写人/文本结构")
    out = {}
    for w, texts in by_w.items():
        out[w] = {t: v for t, v in texts.items() if v}
    n_imgs = sum(len(v) for d in out.values() for v in d.values())
    print(f"CVL 载入：{len(out)} 位书写人 / "
          f"{sum(len(v) for v in out.values())} 文本条目 / {n_imgs} 张")
    return out


def build_pairs(by_w: dict, n_pos: int, n_neg: int, seed: int = 0,
                mode: str = "char") -> list[dict]:
    """mode=char：同字同人/异人（OLHWDB）；mode=text：同句同人/异人（CVL）。"""
    rng = random.Random(seed)
    writers = sorted(by_w.keys())
    pairs = []
    key_name = "char" if mode == "char" else "text"

    # 负对：不同人同内容
    keys = sorted({c for d in by_w.values() for c in d})
    neg = 0
    tries = 0
    while neg < n_neg and tries < n_neg * 30:
        tries += 1
        k = rng.choice(keys)
        owners = [w for w in writers if k in by_w[w]]
        if len(owners) < 2:
            continue
        wa, wb = rng.sample(owners, 2)
        ba = rng.choice(by_w[wa][k])
        bb = rng.choice(by_w[wb][k])
        pairs.append({
            "id": f"neg-{neg:05d}", "label": 0,
            "source": f"{mode}-same-{key_name}-diff-writer",
            "writer_a": wa, "writer_b": wb, key_name: k,
            "png_a": ba, "png_b": bb,
        })
        neg += 1

    # 正对：同人同内容
    pos = 0
    tries = 0
    multi = [(w, k, lst) for w, d in by_w.items() for k, lst in d.items() if len(lst) >= 2]
    while pos < n_pos and tries < n_pos * 30:
        tries += 1
        if multi and rng.random() < 0.85:
            w, k, lst = rng.choice(multi)
            ba, bb = rng.sample(lst, 2)
            src = f"{mode}-same-{key_name}-same-writer"
        else:
            w = rng.choice(writers)
            k = rng.choice(list(by_w[w].keys()))
            ba = by_w[w][k][0]
            im = Image.open(io.BytesIO(ba))
            buf = io.BytesIO()
            strong_aug(im, rng).save(buf, "PNG")
            bb = buf.getvalue()
            src = f"{mode}-aug-resample"
        pairs.append({
            "id": f"pos-{pos:05d}", "label": 1, "source": src,
            "writer_a": w, "writer_b": w, key_name: k,
            "png_a": ba, "png_b": bb,
        })
        pos += 1

    rng.shuffle(pairs)
    print(f"配对：正 {sum(p['label'] for p in pairs)} / 负 {sum(1 - p['label'] for p in pairs)}")
    print("  正对来源：", {s: sum(1 for p in pairs if p['label'] == 1 and p['source'] == s)
                          for s in {p['source'] for p in pairs if p['label'] == 1}})
    return pairs


def score_pairs(pairs: list[dict], out_dir: Path) -> None:
    from app.features import compare_images
    scores_path = out_dir / "scores.jsonl"
    n = 0
    with scores_path.open("w", encoding="utf-8") as f:
        for i, p in enumerate(pairs):
            try:
                algo = compare_images(p["png_a"], p["png_b"])
                content = p.get("char", p.get("text", ""))
                row = {
                    "id": p["id"], "label": p["label"], "source": p["source"],
                    "char": content, "score": algo["score"],
                    "decision": algo.get("decision"),
                    "components": {k: v.get("similarity")
                                   for k, v in (algo.get("components") or {}).items()},
                }
            except Exception as e:  # noqa: BLE001
                row = {"id": p["id"], "label": p["label"], "error": str(e)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if (i + 1) % 25 == 0:
                print(f"  打分 {i + 1}/{len(pairs)}")
    print(f"已写 {scores_path}（{n} 条）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["olhwdb", "cvl"], default="olhwdb")
    ap.add_argument("--cvl-dir", type=Path,
                    default=Path("data/datasets/cvl/cvl-database-cropped"))
    ap.add_argument("--n-pos", type=int, default=400)
    ap.add_argument("--n-neg", type=int, default=400)
    ap.add_argument("--max-writers", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", action="store_true", help="生成后立刻用算法打分")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "cvl":
        by_w = load_cvl(args.cvl_dir)
        pairs = build_pairs(by_w, args.n_pos, args.n_neg, args.seed, mode="cvl")
    else:
        if not PQ_DIR.is_dir():
            raise SystemExit(f"未找到 {PQ_DIR}，请先准备 OLHWDB parquet")
        by_w = load_olhwdb(max_writers=args.max_writers)
        pairs = build_pairs(by_w, args.n_pos, args.n_neg, args.seed, mode="char")

    # 落盘：只存元数据 + 图到 images/（按 id 命名），jsonl 不存二进制
    img_dir = args.out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    meta_path = args.out_dir / "pairs.jsonl"
    keys = ("id", "label", "source", "writer_a", "writer_b", "char", "text")
    with meta_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            pa = img_dir / f"{p['id']}_a.png"
            pb = img_dir / f"{p['id']}_b.png"
            pa.write_bytes(p["png_a"])
            pb.write_bytes(p["png_b"])
            row = {k: p[k] for k in keys if k in p}
            row["path_a"] = str(pa).replace("\\", "/")
            row["path_b"] = str(pb).replace("\\", "/")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"已写 {meta_path}（{len(pairs)} 对）+ {img_dir}")

    if args.score:
        score_pairs(pairs, args.out_dir)
        # 简报
        try:
            import numpy as np
            rows = [json.loads(l) for l in
                    (args.out_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
            rows = [r for r in rows if "score" in r]
            pos = np.array([r["score"] for r in rows if r["label"] == 1])
            neg = np.array([r["score"] for r in rows if r["label"] == 0])
            print(f"分数分布：同人均值 {pos.mean():.1f} (p5={np.percentile(pos,5):.1f})  "
                  f"异人均值 {neg.mean():.1f} (p95={np.percentile(neg,95):.1f})")
            print(f"重叠带：p5(同) - p95(异) = {np.percentile(pos,5) - np.percentile(neg,95):.1f}")
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
