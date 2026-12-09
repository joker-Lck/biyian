"""修复历史结果：把「字形读不出（草书/花体/签名式）」误判为「不可识别」的比对对，
恢复为可比对并重算评级/报告。

判定口径与 app.compare 一致：只有图像质量问题（模糊、遮挡、残缺、分辨率过低等）
才保留不可识别；字形不可 OCR 但笔画可辨的，恢复模型在比对阶段给出的评级。

用法：
    python tools/repair_legibility.py            # 只预览
    python tools/repair_legibility.py --apply    # 写入（先自动备份 biyian.db）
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
from app.compare import reassess_legibility
from app.report import build_report


def backup_db() -> Path:
    db.DATA_DIR.mkdir(parents=True, exist_ok=True)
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
    ap.add_argument("--apply", action="store_true", help="实际写入（默认只预览）")
    args = ap.parse_args()

    plan = []
    for row in db.list_runs_rows():
        run_id = row["run_id"]
        full = db.get_run_row(run_id)
        res = json.loads(full["result_json"] or "{}")
        meta = json.loads(full["meta_json"] or "{}")
        imgs = db.get_run_images(run_id)
        q_b64s = [base64.b64encode(png).decode()
                  for role, _i, _fn, png in imgs if role == "q"]
        # 只修复评级门控上线后的记录；更早的归档口径不同（无 assessment），
        # 强行重算会把旧结论改成「无法判断」，避免追溯性变更。
        if not any(b.get("assessment") for b in (res.get("questioned") or [])):
            continue
        trial = json.loads(json.dumps(res, ensure_ascii=False))
        fixed, changed = reassess_legibility(trial, q_b64s)
        if changed:
            plan.append((run_id, fixed, meta, changed,
                         res.get("overall_rating"), fixed["overall_rating"]))

    if not plan:
        print("没有需要修复的记录")
        return

    for run_id, _fixed, _meta, changed, old, new in plan:
        print(f"{run_id}: {old} → {new}（{len(changed)} 对）")
        for q, s in changed:
            print(f"   {q} × {s}")

    if not args.apply:
        print("\n预览模式，未写入。加 --apply 执行。")
        return

    bak = backup_db()
    print(f"\n已备份：{bak}")
    for run_id, fixed, meta, changed, _old, _new in plan:
        report = build_report(fixed, meta)
        db.update_run(run_id,
                      rating=fixed["overall_rating"],
                      confidence=fixed["overall_confidence"],
                      result=fixed, report=report)
        print(f"已更新 {run_id}（{len(changed)} 对）")
    print(f"完成：{len(plan)} 条记录")


if __name__ == "__main__":
    main()
