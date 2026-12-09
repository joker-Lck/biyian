"""数据访问层（单一收口）：SQLite 双库存储，替代旧的散落 JSON 文件归档。

data/biyian.db      —— 比对分析主库：runs / run_images / reviews
data/tsa_history.db —— 电子签名（TSA / PDF 签名检验）历史独立库：tsa_inspections

并发：server 为 ThreadingHTTPServer，此处采用共享连接 + check_same_thread=False
+ 进程内线程锁，配合 WAL 与 busy_timeout，避免并发读写冲突。

存量迁移：migrate_legacy() 把 archive/ 下旧文件式归档导入两库，按 run_id /
(filename, created_at) 幂等去重，不删除任何原文件（保留作备份）。
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BIYIAN_DB = DATA_DIR / "biyian.db"
TSA_HISTORY_DB = DATA_DIR / "tsa_history.db"
ARCHIVE_DIR = ROOT / "archive"  # 旧文件式归档目录（仅作迁移来源 / 备份）

_lock = threading.RLock()
_conns: dict[str, sqlite3.Connection] = {}

_MAIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT,
    questioned_name TEXT,
    samples_name TEXT,
    scenario TEXT,
    rating TEXT,
    confidence TEXT,
    n_questioned INTEGER,
    n_samples INTEGER,
    meta_json TEXT,
    result_json TEXT,
    report TEXT
);
CREATE TABLE IF NOT EXISTS run_images (
    run_id TEXT,
    role TEXT CHECK(role IN ('q','s')),
    idx INTEGER,
    filename TEXT,
    png BLOB,
    PRIMARY KEY (run_id, role, idx)
);
CREATE TABLE IF NOT EXISTS reviews (
    run_id TEXT,
    pair_key TEXT,
    verdict TEXT,
    reason TEXT,
    updated_at TEXT,
    PRIMARY KEY (run_id, pair_key)
);
"""

_TSA_SCHEMA = """
CREATE TABLE IF NOT EXISTS tsa_inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    created_at TEXT,
    result_json TEXT
);
"""


def _connect(path: Path, schema: str) -> sqlite3.Connection:
    key = str(path)
    con = _conns.get(key)
    if con is not None:
        return con
    with _lock:
        con = _conns.get(key)
        if con is not None:
            return con
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(path), check_same_thread=False, timeout=15.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.executescript(schema)
        _conns[key] = con
        return con


def _main() -> sqlite3.Connection:
    return _connect(BIYIAN_DB, _MAIN_SCHEMA)


def _tsa() -> sqlite3.Connection:
    return _connect(TSA_HISTORY_DB, _TSA_SCHEMA)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- 主库：runs

def run_exists(run_id: str) -> bool:
    with _lock:
        row = _main().execute(
            "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return row is not None


def insert_run(summary: dict, meta: dict, result: dict, report: str,
               images: list[tuple[str, int, str, bytes]]) -> None:
    """写入一次分析（runs 行 + 图片 BLOB），单事务原子提交。

    images：[(role 'q'|'s', idx, filename, png_bytes), ...]
    """
    run_id = str(summary.get("run_id") or "")
    con = _main()
    with _lock, con:
        con.execute(
            "INSERT INTO runs (run_id, created_at, questioned_name, samples_name,"
            " scenario, rating, confidence, n_questioned, n_samples,"
            " meta_json, result_json, report)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id,
             summary.get("created_at"),
             summary.get("questioned_name"),
             summary.get("samples_name"),
             summary.get("scenario"),
             summary.get("rating"),
             summary.get("confidence"),
             summary.get("n_questioned"),
             summary.get("n_samples"),
             json.dumps(meta or {}, ensure_ascii=False),
             json.dumps(result or {}, ensure_ascii=False),
             report or ""))
        con.executemany(
            "INSERT INTO run_images (run_id, role, idx, filename, png)"
            " VALUES (?,?,?,?,?)",
            [(run_id, role, idx, filename, png)
             for role, idx, filename, png in images])


def update_run(run_id: str, *, rating: str, confidence: str,
               result: dict, report: str) -> bool:
    """人工纳入样本重算后更新既有分析（不改 run_id / 图片 / 复审记录）。"""
    con = _main()
    with _lock, con:
        cur = con.execute(
            "UPDATE runs SET rating = ?, confidence = ?, result_json = ?, report = ?"
            " WHERE run_id = ?",
            (rating, confidence,
             json.dumps(result or {}, ensure_ascii=False),
             report or "", run_id))
    return cur.rowcount > 0


def list_runs_rows() -> list[dict]:
    """全部 runs 行（按 run_id 倒序，与旧目录名倒序一致）。"""
    with _lock:
        rows = _main().execute(
            "SELECT run_id, created_at, questioned_name, samples_name, scenario,"
            " rating, confidence, n_questioned, n_samples FROM runs"
            " ORDER BY run_id DESC").fetchall()
    return [dict(r) for r in rows]


def get_run_row(run_id: str) -> dict | None:
    """单行 runs（含 meta_json / result_json / report 原文）。"""
    with _lock:
        row = _main().execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def get_run_images(run_id: str) -> list[tuple[str, int, str, bytes]]:
    """图片行 (role, idx, filename, png_bytes)，按 role、idx 升序。"""
    with _lock:
        rows = _main().execute(
            "SELECT role, idx, filename, png FROM run_images WHERE run_id = ?"
            " ORDER BY role, idx", (run_id,)).fetchall()
    return [(r["role"], r["idx"], r["filename"], bytes(r["png"])) for r in rows]


# ------------------------------------------------------------- 主库：reviews

def replace_reviews(run_id: str,
                    rows: list[tuple[str, str, str, str]]) -> None:
    """覆盖式保存复审：清空该 run 旧行后写入 rows（单事务）。

    rows：[(pair_key, verdict, reason, updated_at), ...]
    """
    con = _main()
    with _lock, con:
        con.execute("DELETE FROM reviews WHERE run_id = ?", (run_id,))
        con.executemany(
            "INSERT INTO reviews (run_id, pair_key, verdict, reason, updated_at)"
            " VALUES (?,?,?,?,?)",
            [(run_id, key, verdict, reason, ts) for key, verdict, reason, ts in rows])


def list_review_rows(run_id: str) -> list[dict]:
    """单 run 的复审行（按写入顺序 = rowid）。"""
    with _lock:
        rows = _main().execute(
            "SELECT pair_key, verdict, reason, updated_at FROM reviews"
            " WHERE run_id = ? ORDER BY rowid", (run_id,)).fetchall()
    return [dict(r) for r in rows]


def list_review_stats() -> list[tuple[str, str, int]]:
    """全库复审统计 (run_id, verdict, count)。"""
    with _lock:
        rows = _main().execute(
            "SELECT run_id, verdict, COUNT(*) AS n FROM reviews"
            " GROUP BY run_id, verdict").fetchall()
    return [(r["run_id"], r["verdict"], r["n"]) for r in rows]


# ------------------------------------------------- 历史库：tsa_inspections

def insert_tsa(filename: str, result: dict, created_at: str | None = None) -> int:
    """写入一次电子签名检验记录，返回自增 id。"""
    con = _tsa()
    with _lock, con:
        cur = con.execute(
            "INSERT INTO tsa_inspections (filename, created_at, result_json)"
            " VALUES (?,?,?)",
            (filename or "", created_at or _now(),
             json.dumps(result or {}, ensure_ascii=False)))
        return int(cur.lastrowid)


def tsa_exists(filename: str, created_at: str) -> bool:
    with _lock:
        row = _tsa().execute(
            "SELECT 1 FROM tsa_inspections WHERE filename = ? AND created_at = ?",
            (filename, created_at)).fetchone()
    return row is not None


def list_tsa_history() -> list[dict]:
    """历史列表（时间倒序），每条含摘要字段供前端列表展示。"""
    with _lock:
        rows = _tsa().execute(
            "SELECT id, filename, created_at, result_json FROM tsa_inspections"
            " ORDER BY created_at DESC, id DESC").fetchall()
    out = []
    for r in rows:
        try:
            res = json.loads(r["result_json"] or "{}")
        except json.JSONDecodeError:
            res = {}
        if not isinstance(res, dict):
            res = {}
        out.append({
            "id": r["id"],
            "filename": r["filename"],
            "created_at": r["created_at"],
            "signature_count": res.get("signature_count", 0),
            "verdict": res.get("verdict", ""),
            "pades_level": res.get("pades_level", ""),
        })
    return out


def get_tsa_item(item_id: int) -> dict | None:
    """单条完整记录：id / filename / created_at / result（完整 result_json）。"""
    with _lock:
        row = _tsa().execute(
            "SELECT id, filename, created_at, result_json FROM tsa_inspections"
            " WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        return None
    try:
        res = json.loads(row["result_json"] or "{}")
    except json.JSONDecodeError:
        res = {}
    return {"id": row["id"], "filename": row["filename"],
            "created_at": row["created_at"], "result": res}


# --------------------------------------------------------------- 存量迁移

def migrate_legacy() -> dict:
    """把 archive/ 旧文件式归档导入 SQLite。幂等；不删除任何原文件。

    - archive/<run_id>/{summary.json,meta.json,review.json,q*.png,s*.png}
      → biyian.db（run 已存在则整单跳过）
    - archive/tsa/*.json → tsa_history.db（filename+created_at 已存在则跳过）
    """
    stats = {"runs_imported": 0, "runs_skipped": 0, "images_imported": 0,
             "reviews_imported": 0, "tsa_imported": 0, "tsa_skipped": 0,
             "errors": 0}
    if not ARCHIVE_DIR.is_dir():
        return stats

    for d in sorted(ARCHIVE_DIR.iterdir()):
        if not d.is_dir() or d.name == "tsa":
            continue
        run_id = d.name
        if not re.fullmatch(r"[0-9A-Za-z-]+", run_id):
            continue
        sfile, mfile = d / "summary.json", d / "meta.json"
        if not sfile.is_file() or not mfile.is_file():
            continue
        if run_exists(run_id):
            stats["runs_skipped"] += 1
            continue
        try:
            summary = json.loads(sfile.read_text(encoding="utf-8"))
            meta_full = json.loads(mfile.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stats["errors"] += 1
            continue

        row = {
            "run_id": run_id,
            "created_at": str(summary.get("created_at") or ""),
            "questioned_name": summary.get("questioned_name", ""),
            "samples_name": summary.get("samples_name", ""),
            "scenario": summary.get("scenario", ""),
            "rating": summary.get("rating"),
            "confidence": summary.get("confidence"),
            "n_questioned": summary.get("n_questioned"),
            "n_samples": summary.get("n_samples"),
        }
        images: list[tuple[str, int, str, bytes]] = []
        used: set[tuple[str, int]] = set()
        for role, pattern in (("q", "q*.png"), ("s", "s*.png")):
            for p in sorted(d.glob(pattern)):
                m = re.match(r"[qs](\d+)-", p.name)
                idx = int(m.group(1)) if m else 0
                while (role, idx) in used:  # 极端情况下同名序号去重
                    idx += 1
                used.add((role, idx))
                try:
                    images.append((role, idx, p.name, p.read_bytes()))
                except OSError:
                    stats["errors"] += 1

        review_rows: list[tuple[str, str, str, str]] = []
        rfile = d / "review.json"
        if rfile.is_file():
            try:
                payload = json.loads(rfile.read_text(encoding="utf-8"))
                rv = (payload.get("reviews") or {}) if isinstance(payload, dict) else {}
                fallback_at = str((payload or {}).get("updated_at") or "")
                for key, v in rv.items():
                    v = v if isinstance(v, dict) else {}
                    review_rows.append((str(key), str(v.get("verdict") or ""),
                                        str(v.get("reason") or ""),
                                        str(v.get("at") or fallback_at)))
            except (OSError, json.JSONDecodeError, AttributeError):
                stats["errors"] += 1

        try:
            insert_run(row, meta_full.get("meta") or {}, meta_full.get("result") or {},
                       meta_full.get("report") or "", images)
            if review_rows:
                replace_reviews(run_id, review_rows)
            stats["runs_imported"] += 1
            stats["images_imported"] += len(images)
            stats["reviews_imported"] += len(review_rows)
        except Exception:  # noqa: BLE001
            stats["errors"] += 1

    ts_dir = ARCHIVE_DIR / "tsa"
    if ts_dir.is_dir():
        for p in sorted(ts_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                stats["errors"] += 1
                continue
            if not isinstance(data, dict):
                stats["errors"] += 1
                continue
            filename = str(data.get("filename") or "")
            created_at = str(data.get("created_at") or "")
            if tsa_exists(filename, created_at):
                stats["tsa_skipped"] += 1
                continue
            result = data.get("result")
            try:
                insert_tsa(filename, result if isinstance(result, dict) else {},
                           created_at)
                stats["tsa_imported"] += 1
            except Exception:  # noqa: BLE001
                stats["errors"] += 1
    return stats
