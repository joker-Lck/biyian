"""按新分界（65/55/35）刷新历史记录中的档位标签与报告。

只更新派生标签（档位、参考评级、报告文字），不改变已出具的评级与结论。

用法：
    python tools/refresh_bands.py            # 预览
    python tools/refresh_bands.py --apply    # 写入（自动备份）
"""
import argparse
import base64
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import db
from app.compare import (algo_rating_of, aggregate_rating, apply_assessment,
                         finalize_overall, norm_rating, _suggest_for)
from app.features import score_band
from app.report import build_report


def backup_db() -> Path:
    dst_path = db.DATA_DIR / f"biyian.db.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    src = sqlite3.connect(db.BIYIAN_DB)
    dst = sqlite3.connect(dst_path)
    with dst:
        src.backup(dst)
    dst.close()
    src.close()
    return dst_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    targets = []
    for row in db.list_runs_rows():
        run_id = row["run_id"]
        full = db.get_run_row(run_id)
        res = json.loads(full["result_json"] or "{}")
        if not any(b.get("assessment") for b in (res.get("questioned") or [])):
            continue
        meta = json.loads(full["meta_json"] or "{}")
        imgs = db.get_run_images(run_id)
        q_b64s = [base64.b64encode(png).decode()
                  for role, _i, _fn, png in imgs if role == "q"]
        for block in res.get("questioned") or []:
            for p in (block.get("pairs") or []) + (block.get("top_pairs") or []):
                p["algo_rating"] = algo_rating_of(p["algo"]["score"])
                if p.get("rating"):
                    p["rating"] = norm_rating(p["rating"])
            for e in block.get("excluded") or []:
                e["band"] = score_band(e.get("score", 0))
        for block in res.get("questioned") or []:
            deep = [p for p in (block.get("top_pairs") or []) if p.get("deep")]
            if deep:
                block["rating"] = aggregate_rating([p.get("algo_rating") or p["rating"] for p in deep])
                confs = [p.get("confidence") or "低" for p in deep]
                block["confidence"] = ("低" if "低" in confs
                                       else ("中" if "中" in confs else "高"))
                block["suggestion"] = _suggest_for(
                    block["rating"], block["confidence"],
                    deep[0].get("suggestion") or "",
                    [p.get("note") for p in deep if p.get("note")])
        apply_assessment(res["questioned"], q_b64s)
        overall, conf, suggestion = finalize_overall(res["questioned"])
        res["overall_rating"], res["overall_confidence"] = overall, conf
        res["suggestion"] = suggestion
        targets.append((run_id, res, meta))

    if not targets:
        print("无需刷新")
        return
    for run_id, _res, _meta in targets:
        print("刷新", run_id)
    if not args.apply:
        print("预览模式，未写入。加 --apply 执行。")
        return

    bak = backup_db()
    print("已备份：", bak)
    for run_id, res, meta in targets:
        report = build_report(res, meta)
        db.update_run(run_id, rating=res["overall_rating"],
                      confidence=res["overall_confidence"],
                      result=res, report=report)
        print("已更新", run_id)
    print("完成：", len(targets))


if __name__ == "__main__":
    main()
