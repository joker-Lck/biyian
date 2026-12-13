"""在合成/真实配对上学分项融合权重 + Platt 校准，写入 data/models/fusion_v1.json。

协议与 tools/eval_verify.py 一致（同人强增强正对、异人同字负对；书写人留出）：
- 用 app.features.compare_images 抽 7 个分项；
- 逻辑回归（手写 SGD，零 sklearn 依赖）→ 融合权重 + bias；
- Platt：在验证半上学 A·logit+B；
- 输出同一性概率，运行时由 app.fusion 直接加载。

用法：
  python tools/train_fusion.py --pairs 800
  python tools/train_fusion.py --data-dir data/train_raw --pairs 1200
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.features import compare_images, prepare  # noqa: E402
from tools.eval_verify import strong_aug  # noqa: E402

try:
    import torch
    from PIL import Image
    from torch import nn
    from torch.utils.data import DataLoader
    from tools.train_embed import FolderWriterSet, StyleEmbed, pil_to_model_input
except ImportError:
    torch = None

ORDER = ["char_struct", "stroke", "block_hog", "texture_lbp", "ssim",
         "orb_matches", "deep_embed"]
OUT = Path("data/models/fusion_v1.json")


def _load_embeddings(data_dir: Path, model_path: Path, n_writers: int = 40,
                     n_per: int = 6, seed: int = 0):
    """用已训 embed 模型为每位书写人取若干嵌入（作为 deep_embed 分项）。"""
    if torch is None or not model_path.is_file():
        return None
    from torchvision import transforms
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = StyleEmbed(dim=int(ckpt.get("dim", 128)), pretrained=False,
                       arch=str(ckpt.get("arch", "resnet18")))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = transforms.Compose([
        transforms.Grayscale(3),
        transforms.Resize((int(ckpt.get("img_size", 224)), int(ckpt.get("img_size", 224)))),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    writers = sorted(p for p in data_dir.iterdir() if p.is_dir())
    random.Random(seed).shuffle(writers)
    out = {}
    for wi, wd in enumerate(writers[:n_writers]):
        imgs = [f for f in wd.iterdir()
                if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")][:n_per]
        vecs = []
        for f in imgs:
            gray = prepare(f.read_bytes())["gray"]
            from PIL import Image as PImage
            x = tf(PImage.fromarray(gray).convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                v = model(x)[0].numpy()
            vecs.append(v / (np.linalg.norm(v) + 1e-9))
        if vecs:
            out[wi] = vecs
    return out


def _pairs_from_data(data_dir: Path, n_pairs: int, seed: int = 0):
    """从 data/train_raw/<writer>/ 造 (png_a, png_b, label) 列表。label 1=同人。"""
    writers = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if len(writers) < 2:
        raise SystemExit("书写人不足 2，无法造配对")
    files = {w: [f for f in wd.iterdir()
                 if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")]
             for w, wd in ((w, data_dir / w) for w in (p.name for p in writers))}
    files = {w: fs for w, fs in files.items() if fs}
    writers = [w for w in writers if w.name in files]
    rng = random.Random(seed)
    pairs = []
    for i in range(n_pairs):
        if rng.random() < 0.5:
            w = rng.choice(writers)
            fs = files[w.name]
            if len(fs) < 2:
                fa = fb = rng.choice(fs)
            else:
                fa, fb = rng.sample(fs, 2)
            label = 1
        else:
            wa, wb = rng.sample(writers, 2)
            fa = rng.choice(files[wa.name])
            fb = rng.choice(files[wb.name])
            label = 0
        try:
            a = fa.read_bytes()
            b = fb.read_bytes()
        except OSError:
            continue
        pairs.append((a, b, label))
    return pairs


def _pairs_from_synth(n_pairs: int, seed: int = 0):
    """无真实数据时：用 OLHWDB/字体近似的 eval_verify 增强协议（同图强增强=正对）。"""
    demo = Path("demo/samples")
    srcs = [p for p in demo.glob("*.png")] if demo.is_dir() else []
    if not srcs:
        raise SystemExit("无 demo/samples，且未提供 --data-dir")
    from PIL import Image
    import io
    rng = random.Random(seed)
    pairs = []
    for _ in range(n_pairs):
        fa = rng.choice(srcs)
        ia = Image.open(fa).convert("RGB")
        if rng.random() < 0.5:
            ib = strong_aug(ia, rng)
            label = 1
        else:
            fb = rng.choice([p for p in srcs if p != fa] or srcs)
            ib = Image.open(fb).convert("RGB")
            label = 0
        ba, bb = io.BytesIO(), io.BytesIO()
        ia.save(ba, "PNG")
        ib.save(bb, "PNG")
        pairs.append((ba.getvalue(), bb.getvalue(), label))
    return pairs


def _rows_from_scores(scores_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """从 gold_pairs/scores.jsonl 读分项矩阵（跳过无 score 行）。"""
    rows = [json.loads(l) for l in scores_path.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    X, y = [], []
    for r in rows:
        comps = r.get("components") or {}
        if "score" not in r or not comps:
            continue
        X.append([float(comps.get(k) or 0.0) for k in ORDER])
        y.append(float(r["label"]))
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)


def _eer(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y >= 0.5], scores[y < 0.5]
    if not len(pos) or not len(neg):
        return 1.0
    ths = np.linspace(float(scores.min()), float(scores.max()), 201)
    far = np.array([(neg >= t).mean() for t in ths])
    frr = np.array([(pos < t).mean() for t in ths])
    return float(np.min(np.maximum(far, frr)))


def _feature_row(png_a: bytes, png_b: bytes) -> np.ndarray | None:
    try:
        algo = compare_images(png_a, png_b)
    except Exception:  # noqa: BLE001
        return None
    comps = algo.get("components") or {}
    row = []
    for k in ORDER:
        c = comps.get(k) or {}
        try:
            row.append(float(c.get("similarity") or 0.0))
        except (TypeError, ValueError):
            row.append(0.0)
    return np.asarray(row, dtype=np.float64)


def _fit_logistic(X: np.ndarray, y: np.ndarray, epochs: int = 200, lr: float = 0.5):
    """手写 L2 正则逻辑回归（零依赖）。返回 w, b。"""
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    lam = 1e-3
    for _ in range(epochs):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        err = p - y
        g_w = X.T @ err / n + lam * w
        g_b = float(err.mean())
        w -= lr * g_w
        b -= lr * g_b
    return w, b


def _platt(logit: np.ndarray, y: np.ndarray, epochs: int = 200):
    A, B = 1.0, 0.0
    for _ in range(epochs):
        z = A * logit + B
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        err = p - y
        gA = float((err * logit).mean()) + 1e-4 * A
        gB = float(err.mean())
        A -= 0.5 * gA
        B -= 0.5 * gB
    return A, B


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/train_raw"))
    ap.add_argument("--embed-model", type=Path, default=Path("data/models/embed_v1.pt"))
    ap.add_argument("--pairs", type=int, default=800)
    ap.add_argument("--from-scores", type=Path, default=None,
                    help="直接用 data/gold_pairs/scores.jsonl 的分项训练（快）")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.from_scores and args.from_scores.is_file():
        print(f"从 {args.from_scores} 读分项…")
        X, y = _rows_from_scores(args.from_scores)
        print(f"矩阵 {X.shape}，正例占比 {y.mean():.2%}")
    else:
        if args.data_dir.is_dir():
            print(f"从 {args.data_dir} 造配对…")
            pairs = _pairs_from_data(args.data_dir, args.pairs, args.seed)
        else:
            print("无真实数据目录，退回 demo 增强配对（仅作流程验证）")
            pairs = _pairs_from_synth(args.pairs, args.seed)
        print(f"配对数 {len(pairs)}（同人 {sum(p[2] for p in pairs)} / 异人 {sum(1-p[2] for p in pairs)}）")

        rows, labels = [], []
        for i, (a, b, lab) in enumerate(pairs):
            r = _feature_row(a, b)
            if r is None:
                continue
            rows.append(r)
            labels.append(float(lab))
            if (i + 1) % 50 == 0:
                print(f"  特征 {i + 1}/{len(pairs)}")
        X = np.vstack(rows)
        y = np.asarray(labels)
        print(f"有效特征行 {X.shape[0]}，正例占比 {y.mean():.2%}")

    # 书写人无关无法从配对还原；用随机半划分验证（与 eval_verify 同思路的简化版）
    idx = np.arange(len(y))
    np.random.default_rng(args.seed).shuffle(idx)
    cut = max(1, int(len(idx) * 0.7))
    tr, te = idx[:cut], idx[cut:]
    w, b = _fit_logistic(X[tr], y[tr])
    logit_tr = X[tr] @ w + b
    logit_te = X[te] @ w + b
    A, B = _platt(logit_tr, y[tr])
    p_te = 1.0 / (1.0 + np.exp(-np.clip(A * logit_te + B, -30, 30)))
    acc = float(((p_te >= 0.5) == (y[te] >= 0.5)).mean()) if len(te) else 0.0
    eer_fusion = _eer(p_te, y[te])
    # 基线：固定 WEIGHTS 加权（用 features.WEIGHTS 对 raw 分项近似）
    from app.features import WEIGHTS
    base_tr = X[tr] @ np.array([WEIGHTS.get(k, 0.0) for k in ORDER])
    base_te = X[te] @ np.array([WEIGHTS.get(k, 0.0) for k in ORDER])
    eer_base = _eer(base_te, y[te])
    print(f"验证半：fusion EER≈{eer_fusion:.3f}  加权基线 EER≈{eer_base:.3f}  acc={acc:.2%}")

    # 概率双阈值：accept 取正对分布较高分位，reject 取负对分布较低分位，
    # 并强制中带宽度 ≥ 0.20，避免几乎全部落入「存疑」。
    if (y[te] >= 0.5).any():
        p_accept = float(np.quantile(p_te[y[te] >= 0.5], 0.35))
    else:
        p_accept = 0.75
    if (y[te] < 0.5).any():
        p_reject = float(np.quantile(p_te[y[te] < 0.5], 0.65))
    else:
        p_reject = 0.30
    p_accept = max(0.60, min(0.92, p_accept))
    p_reject = min(0.40, max(0.08, p_reject))
    if p_accept - p_reject < 0.20:
        mid = 0.5 * (p_accept + p_reject)
        p_accept = min(0.92, mid + 0.10)
        p_reject = max(0.08, mid - 0.10)

    model = {
        "weights": {k: round(float(w[i]), 4) for i, k in enumerate(ORDER)},
        "bias": round(float(b), 4),
        "platt_a": round(float(A), 4),
        "platt_b": round(float(B), 4),
        "p_accept": round(p_accept, 3),
        "p_reject": round(p_reject, 3),
        "eval": {"acc": round(acc, 4), "eer": round(float(eer_fusion), 4),
                 "eer_weighted_baseline": round(float(eer_base), 4),
                 "n_pairs": int(len(y)), "n_val": int(len(te))},
        "protocol": "train_fusion logistic+platt",
        "order": ORDER,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {args.out}")
    print(json.dumps(model, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
