"""按新评级口径重算历史记录：≥1 份可用样本即评级，评级取算法特征加权结果。

适用：评级门控设为 3 份时期生成的记录（块级 rating 被强制为「无法判断」）。
不调用视觉模型，只重算聚合/评级/门控/报告。

用法：
    python tools/reassess_ratings.py            # 预览
    python tools/reassess_ratings.py --apply    # 写入（自动备份）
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
from app.compare import (_suggest_for, aggregate_rating, apply_assessment,
                         finalize_overall)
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


def recompute(res: dict, q_b64s: list[str]) -> dict:
    for block in res.get("questioned") or []:
        deep = [p for p in (block.get("top_pairs") or []) if p.get("deep")]
        if deep:
            block["rating"] = aggregate_rating([d.get("algo_rating") or d["rating"] for d in deep])
            confs = [d["confidence"] for d in deep]
            block["confidence"] = ("低" if "低" in confs
                                   else ("中" if "中" in confs else "高"))
            block["suggestion"] = _suggest_for(
                block["rating"], block["confidence"],
                deep[0].get("suggestion") or "",
                [d.get("note") for d in deep if d.get("note")])
        else:
            block["rating"] = "无法判断"
            block["confidence"] = "低"
    apply_assessment(res["questioned"], q_b64s)
    overall, conf, suggestion = finalize_overall(res["questioned"])
    res["overall_rating"] = overall
    res["overall_confidence"] = conf
    res["suggestion"] = suggestion
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    plan = []
    for row in db.list_runs_rows():
        run_id = row["run_id"]
        full = db.get_run_row(run_id)
        res = json.loads(full["result_json"] or "{}")
        if not any(b.get("assessment") for b in (res.get("questioned") or [])):
            continue  # 门控上线前的旧记录不做追溯
        meta = json.loads(full["meta_json"] or "{}")
        imgs = db.get_run_images(run_id)
        q_b64s = [base64.b64encode(png).decode()
                  for role, _i, _fn, png in imgs if role == "q"]
        trial = json.loads(json.dumps(res, ensure_ascii=False))
        fixed = recompute(trial, q_b64s)
        if fixed["overall_rating"] != res.get("overall_rating"):
            plan.append((run_id, fixed, meta,
                         res.get("overall_rating"), fixed["overall_rating"]))

    if not plan:
        print("没有需要重算的记录")
        return
    for run_id, _f, _m, old, new in plan:
        print(f"{run_id}: {old} → {new}")
    if not args.apply:
        print("\n预览模式，未写入。加 --apply 执行。")
        return

    bak = backup_db()
    print(f"\n已备份：{bak}")
    for run_id, fixed, meta, _old, _new in plan:
        report = build_report(fixed, meta)
        db.update_run(run_id, rating=fixed["overall_rating"],
                      confidence=fixed["overall_confidence"],
                      result=fixed, report=report)
        print(f"已更新 {run_id}")
    print(f"完成：{len(plan)} 条")


if __name__ == "__main__":
    main()
