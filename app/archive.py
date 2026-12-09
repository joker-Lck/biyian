"""分析记录与图片存档（薄封装）：数据统一落 SQLite，支持后期翻查与人工复审。

存储由 app.db 单一收口：
- data/biyian.db      主库（runs 摘要、run_images 图片 BLOB、reviews 人工复审）
- data/tsa_history.db 电子签名历史独立库（见 app.db / server /api/tsa*）

本模块保持公开 API 不变（save_run / save_review / list_runs / load_run /
build_review_package_zip / valid_package_indices / VERDICTS），供 server、cli
等调用方无感切换。旧文件式归档 archive/<run_id>/ 仅作迁移来源与备份，
由 app.db.migrate_legacy() 在服务启动时导入（幂等，不删除原文件）。
"""
from __future__ import annotations

import base64
import io
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

from app import db

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = ROOT / "archive"

VERDICTS = ("高度相似", "存疑", "字迹潦草", "不可识别", "建议纳入比对")


def _safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", str(name))[:60] or "未命名"


def _check_run_id(run_id: str) -> str:
    if not re.fullmatch(r"[0-9A-Za-z-]+", run_id or ""):
        raise ValueError("无效的 run_id")
    if not db.run_exists(run_id):
        raise FileNotFoundError(f"归档不存在：{run_id}")
    return run_id


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_run(result: dict, q_items: list[dict], samples: list[dict],
             meta: dict, report: str) -> str:
    """保存一次分析（结果 + 全部图片 BLOB）到主库，返回 run_id。"""
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    images: list[tuple[str, int, str, bytes]] = []
    for i, q in enumerate(q_items):
        images.append(("q", i, f"q{i}-{_safe(q.get('label', i))}.png",
                       base64.b64decode(q["b64"])))
    for j, s in enumerate(samples):
        images.append(("s", j, f"s{j}-{_safe(s.get('label', j))}.png",
                       base64.b64decode(s["b64"])))

    summary = {
        "run_id": run_id,
        "created_at": _now(),
        "questioned_name": meta.get("questioned_name", ""),
        "samples_name": meta.get("samples_name", ""),
        "scenario": meta.get("scenario", ""),
        "rating": result.get("overall_rating"),
        "confidence": result.get("overall_confidence"),
        "n_questioned": len(q_items),
        "n_samples": len(samples),
    }
    db.insert_run(summary, meta, result, report, images)
    return run_id


def save_review(run_id: str, reviews: list[dict]) -> dict:
    """保存人工复审（覆盖式）。

    reviews：[{"pair_key": "q0-s3", "verdict": 高度相似|存疑|字迹潦草|不可识别|建议纳入比对, "reason": str}]
    「不可识别」「建议纳入比对」必须附理由。
    """
    _check_run_id(run_id)
    out: dict[str, dict] = {}
    for r in reviews or []:
        key = str(r.get("pair_key") or "")
        verdict = str(r.get("verdict") or "")
        reason = str(r.get("reason") or "").strip()
        if not key:
            raise ValueError("复审记录缺少 pair_key")
        if verdict not in VERDICTS:
            raise ValueError(f"复审分类须为 {' / '.join(VERDICTS)}")
        if verdict == "不可识别" and not reason:
            raise ValueError("分类为「不可识别」时必须填写理由")
        if verdict == "建议纳入比对" and not reason:
            raise ValueError("结论为「建议纳入比对」时必须填写理由，便于追溯推翻 AI 筛除的依据")
        out[key] = {"verdict": verdict, "reason": reason, "at": _now()}
    payload = {"updated_at": _now(), "reviews": out}
    db.replace_reviews(run_id, [(k, v["verdict"], v["reason"], v["at"])
                                for k, v in out.items()])
    return payload


def _legible(feat: dict | None) -> bool:
    leg = (feat or {}).get("legibility")
    return not (isinstance(leg, dict) and leg.get("recognizable") is False)


def valid_package_indices(result: dict) -> dict:
    """AI 认为有效的检材/样本下标（可辨识且经 AI 评估）。

    兼容旧归档：无 package 字段时从特征里的 legibility 推导。
    """
    pkg = result.get("package")
    if isinstance(pkg, dict) and "questioned" in pkg and "samples" in pkg:
        return pkg
    qs = [i for i, b in enumerate(result.get("questioned") or [])
          if _legible(b.get("features"))]
    sfs = result.get("sample_features") or []
    ss = [j for j, f in enumerate(sfs) if f is not None and _legible(f)]
    return {"questioned": qs, "samples": ss}


BANDS = ("符合", "稍有差异", "差异显著", "差异明显")
RESULT_FOLDERS = ("高度相似", "存疑", "字迹潦草", "不可识别")


def build_review_package_zip(result: dict, images: dict, run_id: str) -> bytes:
    """人工复审包：按比对对成文件夹、按分类分目录。

    结构：
      复审包-<run_id>/
        00-复审说明.txt
        01-待人工复审/<算法档位>/<检材×样本>/检材.png + 样本.png + 比对信息.txt
        02-AI已判不可识别/<检材×样本>/… + AI判定理由.txt
        03-复审结果分类/{高度相似,存疑,字迹潦草,不可识别}/（空，供线下把比对对文件夹拖入归类）
        04-AI已筛除样本（附理由）/<检材×样本>/… + 筛除理由.txt（未参与比对，保留原图供复核）
    """
    import zipfile

    from app.features import score_band

    q_imgs = (images or {}).get("questioned") or []
    s_imgs = (images or {}).get("samples") or []
    folder = f"复审包-{run_id}"
    used: dict[str, int] = {}

    def _pair_dir(base: str, q_label: str, s_label: str) -> str:
        name = _safe(f"{q_label}×{s_label}")
        key = f"{base}/{name}"
        n = used.get(key, 0)
        used[key] = n + 1
        if n:
            name = f"{name}-{n}"
        return f"{folder}/{base}/{name}"

    def _img_name(role: str, label: str) -> str:
        name = _safe(label)
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            name += ".png"
        return f"{role}-{name}"

    pairs_info = 0
    excluded_info = 0
    excluded_lines: list[str] = []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, b in enumerate(result.get("questioned") or []):
            q_label = b.get("label") or f"检材{i + 1}"
            q_png = None
            if i < len(q_imgs):
                q_png = base64.b64decode(q_imgs[i]["data"])
            for p in b.get("top_pairs") or []:
                si = p.get("sample_index", -1)
                s_label = p.get("sample_label") or f"样本{si + 1}"
                ai = p.get("ai_review")
                if ai:
                    base = "02-AI已判不可识别"
                elif p.get("reviewable"):
                    base = f"01-待人工复审/{score_band((p.get('algo') or {}).get('score', 0))}"
                else:
                    continue
                pair_dir = _pair_dir(base, q_label, s_label)
                if q_png is not None:
                    z.writestr(f"{pair_dir}/{_img_name('检材', q_label)}", q_png)
                if 0 <= si < len(s_imgs):
                    z.writestr(f"{pair_dir}/{_img_name('样本', s_label)}",
                               base64.b64decode(s_imgs[si]["data"]))
                info = [
                    f"比对对：检材 {q_label} × 样本 {s_label}",
                    f"pair_key：q{i}-s{si}（网页端「人工复审」回填用）",
                    f"算法相似度：{(p.get('algo') or {}).get('score', '—')}"
                    f"（{score_band((p.get('algo') or {}).get('score', 0))}）",
                    f"算法评级：{p.get('algo_rating') or '—'}",
                    f"模型评级：{p.get('rating') or '—'}",
                ]
                if ai:
                    info.append(f"AI 预判：{ai.get('verdict')}（{ai.get('reason')}）")
                    z.writestr(f"{pair_dir}/AI判定理由.txt", "\n".join(info))
                else:
                    z.writestr(f"{pair_dir}/比对信息.txt", "\n".join(info))
                pairs_info += 1

            # 被书写状态筛查判为「无效」的样本：未参与比对，但原件必须留在人工区
            for p in b.get("pairs") or []:
                if p.get("usable", True):
                    continue
                si = p.get("sample_index", -1)
                s_label = p.get("sample_label") or f"样本{si + 1}"
                screen = p.get("screen") or {}
                reasons = screen.get("reasons") or ["筛查未通过（未记录具体理由）"]
                base = "04-AI已筛除样本（附理由）"
                pair_dir = _pair_dir(base, q_label, s_label)
                if q_png is not None:
                    z.writestr(f"{pair_dir}/{_img_name('检材', q_label)}", q_png)
                if 0 <= si < len(s_imgs):
                    z.writestr(f"{pair_dir}/{_img_name('样本', s_label)}",
                               base64.b64decode(s_imgs[si]["data"]))
                info = [
                    f"比对对：检材 {q_label} × 样本 {s_label}",
                    f"pair_key：q{i}-s{si}（网页端复核备查）",
                    f"算法相似度：{(p.get('algo') or {}).get('score', '—')}"
                    f"（{score_band((p.get('algo') or {}).get('score', 0))}）",
                    f"筛查判定：{screen.get('verdict') or '无效'}（已剔除出比对与评级）",
                    "筛除理由：",
                    *[f"  - {r}" for r in reasons],
                    "",
                    "说明：该样本未参与本次比对与评级，原图保留于此，供人工复核筛除是否恰当。",
                    "如认为不应筛除，请记录理由，并补充与检材同期、同书写条件、同书写模式的样本后重新分析。",
                ]
                z.writestr(f"{pair_dir}/筛除理由.txt", "\n".join(info))
                excluded_info += 1
                excluded_lines.append(
                    f"  - 检材 {q_label} × 样本 {s_label}："
                    + "；".join(reasons))

        for r in RESULT_FOLDERS:
            z.writestr(f"{folder}/03-复审结果分类/{r}/（把比对对文件夹拖到这里归类）.txt",
                       "复审完成后，把 01 目录下的比对对文件夹整体拖入对应分类文件夹；"
                       "并回到网页端按 pair_key 回填保存。")

        readme = "\n".join([
            f"笔鉴 · 人工复审包（{run_id}）",
            "",
            f"本次共 {pairs_info} 个比对对（每份检材 Top 深析对）。",
            (f"另有 {excluded_info} 份样本被 AI 书写状态筛查判为「无效」，"
             f"未参与比对；原图与理由保留在 04 目录，供人工复核。" if excluded_info
             else "本次无样本被筛查剔除。"),
            "",
            *(["被筛除样本（未参与比对，理由如下）：", *excluded_lines, ""]
              if excluded_info else []),
            "目录说明：",
            "  01-待人工复审/    按算法档位分文件夹（基本符合/稍有差异/差异显著/差异明显），",
            "                    每个比对对一个文件夹，内含检材与样本图片并排 + 比对信息.txt",
            "  02-AI已判不可识别/ AI 预判草书或难以辨识的比对对（附判定理由），一般无需再审",
            "  03-复审结果分类/   人工判定结果归类：把 01 里的比对对文件夹拖入",
            "                    高度相似 / 存疑 / 字迹潦草 / 不可识别 对应文件夹",
            "  04-AI已筛除样本（附理由）/ 书写状态筛查判为无效、未参与比对的样本；",
            "                    保留检材与样本原图 + 筛除理由.txt，供人工复核筛除是否恰当",
            "",
            "操作建议：按 01 的档位从高到低逐文件夹核对检材与样本图片，",
            "判定后把该比对对文件夹拖入 03 对应分类，并在网页端「人工复审」区",
            "按 比对信息.txt 中的 pair_key 回填并保存。",
            "",
            "法律边界：复审为人工辅助分类，不构成司法鉴定意见。",
        ])
        z.writestr(f"{folder}/00-复审说明.txt", readme)
    return buf.getvalue()


def list_runs() -> list[dict]:
    """按时间倒序返回归档摘要列表（含复审计数）。"""
    stats: dict[str, tuple[int, dict]] = {}
    for run_id, verdict, n in db.list_review_stats():
        reviewed, counts = stats.get(run_id, (0, {}))
        counts[verdict] = counts.get(verdict, 0) + n
        stats[run_id] = (reviewed + n, counts)
    runs = []
    for row in db.list_runs_rows():
        s = {
            "run_id": row["run_id"],
            "created_at": row["created_at"] or "",
            "questioned_name": row["questioned_name"] or "",
            "samples_name": row["samples_name"] or "",
            "scenario": row["scenario"] or "",
            "rating": row["rating"],
            "confidence": row["confidence"],
            "n_questioned": row["n_questioned"],
            "n_samples": row["n_samples"],
        }
        reviewed, counts = stats.get(row["run_id"], (0, {}))
        s["reviewed"] = reviewed
        s["review_counts"] = dict(counts)
        runs.append(s)
    return runs


def load_run(run_id: str) -> dict:
    """读取完整归档：分析结果、报告、人工复审、原图（base64）。"""
    _check_run_id(run_id)
    row = db.get_run_row(run_id)
    review = None
    review_rows = db.list_review_rows(run_id)
    if review_rows:
        review = {
            "updated_at": max((r["updated_at"] or "" for r in review_rows),
                              default=""),
            "reviews": {r["pair_key"]: {"verdict": r["verdict"],
                                        "reason": r["reason"],
                                        "at": r["updated_at"]}
                        for r in review_rows},
        }
    images: dict[str, list] = {"questioned": [], "samples": []}
    for role, _idx, filename, png in db.get_run_images(run_id):
        entry = {"filename": filename,
                 "data": base64.b64encode(png).decode()}
        images["questioned" if role == "q" else "samples"].append(entry)
    return {
        "run_id": run_id,
        "created_at": (row or {}).get("created_at") or "",
        "meta": json.loads((row or {}).get("meta_json") or "{}"),
        "result": json.loads((row or {}).get("result_json") or "{}"),
        "report": (row or {}).get("report") or "",
        "review": review,
        "images": images,
    }
