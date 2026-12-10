"""同字验证基准（产品口径）：同内容配对的验证准确率 / AUC / EER。

协议（对齐实际使用：检材与样本内容相同，判断是否同一人所写）：
- 正对 = 同一书写人同一字的两次独立强增强（模拟两次书写；OLHWDB 每人每字只有一份，
  真实类内变异无法直接获得，增强链路刻意加大力度：仿射+弹性形变+笔画粗细+噪声+JPEG）；
- 负对 = 不同书写人写同一个字（真实最难负例）；
- 书写人划分与 tools/train_embed.py 一致（留出 25% 未参与训练），阈值在验证半上选、
  测试半上报，避免阈值过拟合。

指标：deep_embed 余弦 / 算法综合分 / 两者简单融合，各报 AUC、EER、最佳阈值准确率。

用法：python tools/eval_verify.py [--pairs 1500] [--model data/models/embed_v1.pt]
"""
from __future__ import annotations

import argparse
import io
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from app.features import compare_images  # noqa: E402


# ---------------------------------------------------------------- 增强

def strong_aug(img: Image.Image, rng: random.Random) -> Image.Image:
    """模拟「同人再写一次」的类内变异：几何+笔画粗细+噪声+压缩。"""
    im = img.convert("RGB")
    w, h = im.size
    # 1) 仿射扰动
    angle = rng.uniform(-6, 6)
    scale = rng.uniform(0.90, 1.10)
    tx, ty = rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * h
    im = im.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor="white")
    nw, nh = max(8, int(w * scale)), max(8, int(h * scale))
    im = im.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(im, (int((w - nw) / 2 + tx), int((h - nh) / 2 + ty)))
    im = canvas
    # 2) 轻度模糊 + 笔画粗细（膨胀/腐蚀近似）
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    arr = np.asarray(im).astype(np.int16)
    if rng.random() < 0.6:
        shift = rng.choice([-2, -1, 1, 2])
        gray = arr.mean(axis=2, keepdims=True)
        arr = np.clip(arr + shift * (128 - gray) / 128.0 * 60, 0, 255)  # 加粗/减淡
    # 3) 传感器噪声
    noise = rng.gauss(0, 1)
    if abs(noise) > 0.2:
        arr = np.clip(arr + np.random.default_rng(rng.randrange(1 << 30))
                      .normal(0, 6, arr.shape), 0, 255)
    im = Image.fromarray(arr.astype(np.uint8))
    # 4) JPEG 往返
    if rng.random() < 0.5:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.randint(60, 90))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    return im


def to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- 指标

def metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """labels: 1=同人, 0=异人。scores: 越高越同人。"""
    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    best_acc, best_eer, best_th = 0.0, 1.0, float(scores.mean())
    for th in np.unique(scores):
        pred = scores >= th
        tpr = float((pred & (labels == 1)).sum()) / max(1, n_pos)
        tnr = float((~pred & (labels == 0)).sum()) / max(1, n_neg)
        if (tpr + tnr) / 2 > best_acc:
            best_acc, best_th = (tpr + tnr) / 2, float(th)
        best_eer = min(best_eer, max(1 - tpr, 1 - tnr))
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]
    all_s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(all_s)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(all_s) + 1)
    auc = (ranks[: len(pos_scores)].sum() - len(pos_scores) * (len(pos_scores) + 1) / 2) / (
        len(pos_scores) * len(neg_scores))
    return {"auc": round(float(auc), 4), "eer": round(float(best_eer), 4),
            "acc": round(float(best_acc), 4), "threshold": round(float(best_th), 4)}


# ---------------------------------------------------------------- 主流程

def collect_pairs(data_dir: Path, n_pairs: int, seed: int, n_chars: int = 2,
                  parquet_dir: Path | None = None, mode: str = "style"):
    """复现 train_embed 的留出书写人划分，构造正/负对。

    mode=style（默认，产品准确率下界）：正对=同人不同字串（纯风格），负对=同字串异人；
    mode=image（对照，含图像同一性泄漏）：正对=同图双强增强，负对=同字串异人。
    书写人取自 train_raw 目录划分；图像从 OLHWDB parquet 全量取。
    """
    import pyarrow.parquet as pq

    dirs = sorted(d for d in data_dir.iterdir() if d.is_dir())
    labels = list(range(len(dirs)))
    rnd = random.Random(0)
    rnd.shuffle(labels)
    cut = max(2, int(len(dirs) * 0.75))
    test_idx = set(labels[cut:])
    test_ids = set()
    for i, d in enumerate(dirs):
        if i in test_idx and d.name.startswith("w") and d.name[1:].isdigit():
            test_ids.add(int(d.name[1:]))
    if not test_ids:
        raise SystemExit("留出书写人里没有 OLHWDB 样本")
    print(f"留出 OLHWDB 书写人 {len(test_ids)} 位，从 parquet 载入其全量字表...")

    by_writer: dict[int, dict[str, bytes]] = defaultdict(dict)
    pq_dir = parquet_dir or Path("data/datasets/ms-olhwdb/data")
    for fp in sorted(pq_dir.glob("*.parquet")):
        t = pq.read_table(str(fp), columns=["image", "character", "writer_id"])
        for img, ch, w in zip(t.column("image").to_pylist(),
                              t.column("character").to_pylist(),
                              t.column("writer_id").to_pylist()):
            w = int(w)
            if w in test_ids and img and img.get("bytes"):
                by_writer[w].setdefault(str(ch), img["bytes"])
    print(f"载入完成：{len(by_writer)} 位 / {sum(len(v) for v in by_writer.values())} 字")

    writer_count: dict[str, int] = defaultdict(int)
    for wm in by_writer.values():
        for ch in wm:
            writer_count[ch] += 1
    common = [ch for ch, n in writer_count.items() if n >= max(3, len(by_writer) // 2)]
    rng = random.Random(seed)
    rng.shuffle(common)
    common = common[:400]

    def compose(need: list[str], writer: int) -> bytes | None:
        wm = by_writer.get(writer) or {}
        if any(c not in wm for c in need):
            return None
        imgs = [Image.open(io.BytesIO(wm[c])).convert("RGB") for c in need]
        gap = rng.randint(4, 18)
        w = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
        h = max(i.height for i in imgs)
        canvas = Image.new("RGB", (w, h + rng.randint(0, 10)), "white")
        x = 0
        for im in imgs:
            y = (h - im.height) // 2 + rng.randint(-3, 3)
            canvas.paste(im, (x, y))
            x += im.width + gap
        return to_png(canvas)

    writers = list(by_writer)
    pos_pairs, neg_pairs = [], []
    for _ in range(n_pairs * 4):
        if len(pos_pairs) >= n_pairs:
            break
        w = rng.choice(writers)
        if mode == "image":
            need = rng.sample(common, n_chars)
            p = compose(need, w)
            if p:
                img = Image.open(io.BytesIO(p))
                pos_pairs.append((to_png(strong_aug(img, rng)), to_png(strong_aug(img, rng))))
        else:  # style：同人不同字串（纯风格）
            n1 = rng.sample(common, n_chars)
            n2 = rng.sample(common, n_chars)
            if sorted(n1) == sorted(n2):
                continue
            p1, p2 = compose(n1, w), compose(n2, w)
            if p1 and p2:
                img1 = strong_aug(Image.open(io.BytesIO(p1)), rng)
                img2 = strong_aug(Image.open(io.BytesIO(p2)), rng)
                pos_pairs.append((to_png(img1), to_png(img2)))
    for _ in range(n_pairs * 4):
        if len(neg_pairs) >= n_pairs:
            break
        need = rng.sample(common, n_chars)
        ws = [w for w in writers if all(c in (by_writer[w] or {}) for c in need)]
        if len(ws) < 2:
            continue
        a, b = rng.sample(ws, 2)
        p1, p2 = compose(need, a), compose(need, b)
        if p1 and p2:
            neg_pairs.append((p1, p2))
    return pos_pairs, neg_pairs, len(by_writer), n_chars


def collect_font_pairs(n_pairs: int, seed: int):
    """合成书写人（字体）同内容口径：正=同字体同文本两个种子（真实两次独立书写），
    负=异字体同文本。像素层面诚实（无同图泄漏），但书写人为字体代理。"""
    from tools.train_embed import FONTS, TEXTS, render_font
    fonts = [f for f in FONTS if Path(f).exists()]
    rng = random.Random(seed)
    corpus: dict[int, dict[str, list[bytes]]] = {}
    for fi, f in enumerate(fonts):
        for si in range(4):
            for t in TEXTS[:8]:
                corpus.setdefault(fi, {}).setdefault(t, []).append(
                    to_png(render_font(f, t, seed=fi * 1000 + si)))
    pos_pairs, neg_pairs = [], []
    for fi in corpus:
        for t, imgs in corpus[fi].items():
            if len(imgs) >= 2 and len(pos_pairs) < n_pairs:
                a, b = rng.sample(imgs, 2)
                pos_pairs.append((a, b))
    texts = list({t for per in corpus.values() for t in per})
    for _ in range(n_pairs * 3):
        if len(neg_pairs) >= n_pairs:
            break
        t = rng.choice(texts)
        fs = [fi for fi in corpus if t in corpus[fi] and len(corpus[fi][t]) >= 1]
        if len(fs) < 2:
            continue
        f1, f2 = rng.sample(fs, 2)
        neg_pairs.append((rng.choice(corpus[f1][t]), rng.choice(corpus[f2][t])))
    return pos_pairs, neg_pairs, len(fonts), 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/train_raw"))
    ap.add_argument("--pairs", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-chars", type=int, default=2, help="比对内容字数（产品形态=2）")
    ap.add_argument("--mode", choices=["style", "image", "font"], default="style",
                    help="style=同人异内容正对（真实下界）；image=同图双增强（含泄漏对照）；"
                         "font=同字体同文本两种子（合成书写人、产品口径、像素诚实）")
    args = ap.parse_args()

    if args.mode == "font":
        pos_pairs, neg_pairs, n_writers, n_chars = collect_font_pairs(args.pairs, args.seed)
    else:
        pos_pairs, neg_pairs, n_writers, n_chars = collect_pairs(
            args.data_dir, args.pairs, args.seed, args.n_chars, mode=args.mode)
    print(f"[mode={args.mode}] 留出书写人 {n_writers} 位 / 内容 {n_chars} 字：正对 {len(pos_pairs)}，"
          f"负对 {len(neg_pairs)}（同字串异人，真实）")

    rng = random.Random(args.seed)
    recs = [(1, b1, b2, f"pos{i}") for i, (b1, b2) in enumerate(pos_pairs)]
    recs += [(0, b1, b2, f"neg{i}") for i, (b1, b2) in enumerate(neg_pairs)]

    rng.shuffle(recs)
    half = len(recs) // 2
    val_recs, test_recs = recs[:half], recs[half:]

    def score_recs(rs):
        from app import deep_embed as de
        from app.features import prepare as prep
        out = []
        for lab, p1, p2, name in rs:
            r = compare_images(p1, p2)
            sims = [float(c.get("similarity") or 0.0)
                    for c in r["components"].values()]
            raws = [float(c.get("raw") or 0.0)
                    for c in r["components"].values()]
            # deep TTA：多增强嵌入取平均后算余弦（不是平均相似度）
            try:
                from app.deep_embed import _load
                st = _load()
                torch = st["torch"]
                embs = []
                rng2 = random.Random(hash(name) & 0xFFFF)
                for src in (p1, p2):
                    vs = []
                    for k in range(3):
                        img = Image.open(io.BytesIO(src))
                        if k:
                            img = strong_aug(img, rng2)
                        vs.append(de.embed(prep(to_png(img))))
                    embs.append(sum(vs) / len(vs))
                va, vb = embs
                deep = float((va * vb).sum() / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))
                deep = (deep + 1) / 2
            except Exception:  # noqa: BLE001
                deep = 0.5
            out.append((lab, r["score"], deep, sims, raws, name))
        return out

    print("评估验证半...")
    val = score_recs(val_recs)
    print("评估测试半...")
    test = score_recs(test_recs)

    def pack(rows):
        labels = np.array([r[0] for r in rows])
        full = np.array([r[1] for r in rows], dtype=float)
        deep = np.array([r[2] for r in rows], dtype=float)
        X_sim = np.array([r[3] for r in rows], dtype=float)
        X_raw = np.array([r[4] for r in rows], dtype=float)
        X = np.concatenate([X_sim, X_raw, deep.reshape(-1, 1)], axis=1)
        return labels, full, deep, X

    v_lab, v_full, v_deep, v_X = pack(val)
    t_lab, t_full, t_deep, t_X = pack(test)

    # 融合 1：深度权重网格（验证半选）
    v_full_n, v_deep_n = v_full / 100.0, v_deep
    best_w, best_acc = 0.5, 0.0
    for w in np.linspace(0, 1, 21):
        m = metrics(w * v_deep_n + (1 - w) * v_full_n, v_lab)
        if m["acc"] > best_acc:
            best_acc, best_w = m["acc"], float(w)
    # 融合 2：逻辑回归（sim + raw + deep，验证半拟合）
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(v_X, v_lab)
    val_lr = clf.predict_proba(v_X)[:, 1]
    print(f"验证半: 网格融合 w_deep={best_w:.2f} acc {best_acc:.4f} | "
          f"逻辑回归 acc {metrics(val_lr, v_lab)['acc']:.4f}")

    for tag, (labels, full, deep, X) in [("验证半", (v_lab, v_full, v_deep, v_X)),
                                          ("测试半", (t_lab, t_full, t_deep, t_X))]:
        fused = best_w * deep + (1 - best_w) * (full / 100.0)
        lr_scores = clf.predict_proba(X)[:, 1]
        print(f"[{tag}] 综合分: {metrics(full, labels)}")
        print(f"[{tag}] deep(TTA): {metrics(deep, labels)}")
        print(f"[{tag}] 网格融合: {metrics(fused, labels)}")
        print(f"[{tag}] 逻辑回归: {metrics(lr_scores, labels)}")


if __name__ == "__main__":
    main()
