"""按 EER / 固定 FAR 搜评级阈值，写回 app/thresholds.py 的 RECOMMENDED。

协议与 tools/eval_verify.py / tools/train_fusion.py 一致：
- 正对 = 同人（真实同人两份，或同图强增强模拟再写一次）
- 负对 = 异人同字
- 阈值在验证半上选、测试半上报

用法：
  python tools/calibrate_thresholds.py --pairs 1000
  python tools/calibrate_thresholds.py --data-dir data/train_raw --far 0.05
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.features import compare_images, score_band  # noqa: E402
from tools.train_fusion import _pairs_from_data, _pairs_from_synth  # noqa: E402

THRESH_PATH = Path(__file__).resolve().parent.parent / "app" / "thresholds.py"


def _eer_threshold(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    ths = np.linspace(0, 100, 401)
    far = np.array([(neg >= t).mean() for t in ths])
    frr = np.array([(pos < t).mean() for t in ths])
    k = int(np.argmin(np.maximum(far, frr)))
    return float(ths[k]), float(np.min(np.maximum(far, frr)))


def _far_threshold(neg: np.ndarray, far_target: float) -> float:
    """使 FAR=（异人分数≥阈值）≤ far_target 的最高阈值。"""
    if len(neg) == 0:
        return 65.0
    return float(np.quantile(neg, 1.0 - far_target))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/train_raw"))
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--far", type=float, default=0.05, help="固定 FAR 下取 accept 阈值")
    ap.add_argument("--halo", type=float, default=4.0)
    ap.add_argument("--write", action="store_true", help="写回 app/thresholds.py")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.data_dir.is_dir():
        pairs = _pairs_from_data(args.data_dir, args.pairs, args.seed)
    else:
        pairs = _pairs_from_synth(args.pairs, args.seed)

    scores, labels = [], []
    for i, (a, b, lab) in enumerate(pairs):
        try:
            s = float(compare_images(a, b)["score"])
        except Exception:  # noqa: BLE001
            continue
        scores.append(s)
        labels.append(lab)
        if (i + 1) % 50 == 0:
            print(f"  比对 {i + 1}/{len(pairs)}")
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if labels.sum() == 0 or (1 - labels).sum() == 0:
        raise SystemExit("同/异类配对不足，无法校准")
    print(f"配对 {len(scores)}：同人 {int(labels.sum())} / 异人 {int((1 - labels).sum())}")

    idx = np.arange(len(scores))
    np.random.default_rng(args.seed).shuffle(idx)
    cut = max(1, int(len(idx) * 0.7))
    tr, te = idx[:cut], idx[cut:]

    pos_tr, neg_tr = scores[tr][labels[tr] >= 0.5], scores[tr][labels[tr] < 0.5]
    pos_te, neg_te = scores[te][labels[te] >= 0.5], scores[te][labels[te] < 0.5]

    eer_th, eer = _eer_threshold(pos_tr, neg_tr)
    accept = _far_threshold(neg_tr, args.far)
    # reject：使 FRR（同人分数≤阈值）≈ FAR 的对称侧
    reject = float(np.quantile(pos_tr, args.far)) if len(pos_tr) else 35.0
    reject = min(reject, eer_th - 5.0)  # 保证与 accept 有间隔

    # 四档：以 eer_th 为「基本符合/稍有差异」分界，其余按同/异分位拉开
    t0 = eer_th
    t1 = float(np.quantile(pos_tr, 0.25)) if len(pos_tr) else 55.0
    t2 = float(np.quantile(neg_tr, 0.85)) if len(neg_tr) else 35.0
    t1 = min(t1, t0 - 2.0)
    t2 = min(t2, t1 - 2.0)

    # 测试半报告
    def _err(th):
        if len(pos_te) == 0 or len(neg_te) == 0:
            return 1.0, 1.0
        far = float((neg_te >= th).mean())
        frr = float((pos_te < th).mean())
        return far, frr

    far_t, frr_t = _err(eer_th)
    print(f"[验证半] EER 阈值={eer_th:.1f}  EER={eer:.2%}")
    print(f"[验证半] accept(FAR≤{args.far:.0%})={accept:.1f}  reject={reject:.1f}")
    print(f"[测试半] EER阈值 FAR={far_t:.2%} FRR={frr_t:.2%}")
    print(f"建议四档 bands=({t0:.1f}, {t1:.1f}, {t2:.1f})  accept={accept:.1f}  reject={reject:.1f}")

    rec = {
        "bands": (round(t0, 1), round(t1, 1), round(t2, 1)),
        "accept": round(accept, 1),
        "reject": round(reject, 1),
        "eer": round(float(eer), 4),
        "far_at_accept": round(float(_err(accept)[0]), 4),
        "protocol": f"calibrate_thresholds n={len(scores)} far={args.far}",
    }
    print("RECOMMENDED =", rec)

    if args.write:
        text = THRESH_PATH.read_text(encoding="utf-8")
        block = (
            "RECOMMENDED = {\n"
            f"    \"bands\": {rec['bands']!r},\n"
            f"    \"accept\": {rec['accept']},\n"
            f"    \"reject\": {rec['reject']},\n"
            f"    \"eer\": {rec['eer']},\n"
            f"    \"protocol\": {rec['protocol']!r},\n"
            "}\n"
        )
        # 替换 RECOMMENDED 块（含 None 或已有 dict）
        pat = re.compile(r"RECOMMENDED(?:: dict \| None)?\s*=\s*(?:None|\{.*?\n\})\n",
                         re.S)
        if pat.search(text):
            text = pat.sub("RECOMMENDED: dict | None = " + block, text, count=1)
        else:
            text += "\n\n# ---- 校准写入 ----\nRECOMMENDED: dict | None = " + block
        THRESH_PATH.write_text(text, encoding="utf-8")
        print(f"已写入 {THRESH_PATH}")
        # 自检：当前档位在抽样分上的分布
        for s in [80, 70, 62, 55, 45, 35, 20]:
            print(f"  score {s} → {score_band(float(s))}")


if __name__ == "__main__":
    main()
