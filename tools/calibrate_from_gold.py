"""用 data/gold_pairs/scores.jsonl 校准阈值，写回 app/thresholds.py。

用法：python tools/calibrate_from_gold.py [--write]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

SCORES = Path("data/gold_pairs/scores.jsonl")
THRESH = Path("app/thresholds.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=SCORES,
                    help="分项分数 jsonl（默认 data/gold_pairs/scores.jsonl）")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--far", type=float, default=0.05)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.scores.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    rows = [r for r in rows if "score" in r]
    scores = np.array([r["score"] for r in rows], float)
    labels = np.array([r["label"] for r in rows], float)
    print(f"来源 {args.scores}")
    print(f"n={len(scores)} pos={int(labels.sum())} neg={int((1-labels).sum())}")

    idx = np.arange(len(scores))
    np.random.default_rng(0).shuffle(idx)
    cut = max(1, int(len(idx) * 0.7))
    tr, te = idx[:cut], idx[cut:]
    pos_tr, neg_tr = scores[tr][labels[tr] >= 0.5], scores[tr][labels[tr] < 0.5]
    pos_te, neg_te = scores[te][labels[te] >= 0.5], scores[te][labels[te] < 0.5]

    ths = np.linspace(0, 100, 401)
    far = np.array([(neg_tr >= t).mean() for t in ths])
    frr = np.array([(pos_tr < t).mean() for t in ths])
    k = int(np.argmin(np.maximum(far, frr)))
    eer_th, eer = float(ths[k]), float(np.min(np.maximum(far, frr)))

    accept = float(np.quantile(neg_tr, 1.0 - args.far))
    reject = min(float(np.quantile(pos_tr, args.far)), eer_th - 5.0)
    # 四档拉开：基本符合=FAR≤5% 的 accept；稍有差异=EER 附近；差异显著=reject 附近；其余差异明显
    t0 = max(accept, eer_th + 2.0)
    t1 = eer_th
    t2 = max(reject, min(t1 - 4.0, float(np.quantile(neg_tr, 0.75))))
    # 保证严格递减且间距 ≥ 2
    if not (t0 > t1 > t2):
        t0, t1, t2 = 65.0, 55.0, 35.0

    far_t = float((neg_te >= eer_th).mean()) if len(neg_te) else 1.0
    frr_t = float((pos_te < eer_th).mean()) if len(pos_te) else 1.0
    print(f"[验证半] EER={eer:.3f} 阈值={eer_th:.1f}")
    print(f"[验证半] accept={accept:.1f} (FAR≤{args.far:.0%})  reject={reject:.1f}")
    print(f"[测试半] FAR={far_t:.3f} FRR={frr_t:.3f}")
    rec = {
        "bands": (round(t0, 1), round(t1, 1), round(t2, 1)),
        "accept": round(accept, 1),
        "reject": round(reject, 1),
        "eer": round(float(eer), 4),
        "protocol": "gold_pairs %s n=%d" % (args.scores.parent.name, len(scores)),
    }
    print("RECOMMENDED =", rec)

    if args.write:
        block = (
            "RECOMMENDED: dict | None = {\n"
            "    'bands': %r,\n"
            "    'accept': %r,\n"
            "    'reject': %r,\n"
            "    'eer': %r,\n"
            "    'protocol': %r,\n"
            "}\n"
        ) % (rec["bands"], rec["accept"], rec["reject"], rec["eer"], rec["protocol"])
        text = THRESH.read_text(encoding="utf-8")
        pat = re.compile(r"RECOMMENDED: dict \| None = \{.*?\n\}\n", re.S)
        if pat.search(text):
            text = pat.sub(block, text, count=1)
        else:
            pat2 = re.compile(r"RECOMMENDED(?:: dict \| None)?\s*=\s*None\n")
            if pat2.search(text):
                text = pat2.sub(block, text, count=1)
            else:
                text += "\n\n" + block
        THRESH.write_text(text, encoding="utf-8")
        print(f"已写入 {THRESH}")

    import importlib
    import app.thresholds as th
    importlib.reload(th)
    print("bands:", th.bands())
    for s in (80, 70, 62, 55, 50, 42, 35, 20):
        print(f"  {s} → {th.band_of(s)} / {th.decision_of(s)}")


if __name__ == "__main__":
    main()
