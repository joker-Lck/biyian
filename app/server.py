"""笔鉴 Web 服务：静态托管 Vue 前端 + JSON API（分析记录与图片落 SQLite，可翻查）。

用法：
    python -m app.server             # http://127.0.0.1:8010
    python -m app.server --port 8010

API：
    GET  /api/health    -> {"ok": true, "mode": "vision|mock"}
    GET  /api/sample    -> 演示样例图片（base64 列表）
    POST /api/compare   -> 比对结果 + 报告（body: {questioned:{filename,data}, samples:[...], scenario}）
    POST /api/tsa       -> 电子签名 TSA 检验（body: {pdf:{filename,data}}，PDF ≤30MB）
    GET  /api/tsa/history -> 电子签名历史列表（独立库，按时间倒序）
    GET  /api/tsa/item?id=<n> -> 单条电子签名检验完整记录
    POST /api/export    -> Word 报告（body: {report, title}）
"""
from __future__ import annotations

import argparse
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from app.archive import (build_review_package_zip, list_runs,
                         load_run, save_review, save_run, valid_package_indices)
from app.compare import compare_all, include_pairs, llm_kind
from app.db import (get_tsa_item, insert_tsa, list_tsa_history,
                    migrate_legacy, update_run)
from app.docx_export import report_to_docx
from app.features import score_band
from app.imgprep import ImageError, prepare_image
from app.llm import get_llm
from app.report import build_report
from app.tsa import inspect_pdf_signatures

BASE = Path(__file__).resolve().parent.parent
DIST = BASE / "frontend" / "dist"
SAMPLES = BASE / "demo" / "samples"

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}

MAX_SAMPLES = 500
MAX_QUES = 5


class Handler(BaseHTTPRequestHandler):
    lock = threading.Lock()
    protocol_version = "HTTP/1.1"

    def _send(self, body: bytes, code: int = 200,
              ctype: str = "text/html; charset=utf-8",
              extra_headers: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _write_chunk(self, data: bytes) -> None:
        """HTTP/1.1 分块写入；空 bytes 为终止块。"""
        if data:
            self.wfile.write(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")
        else:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _send_json(self, obj, code: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   code, "application/json; charset=utf-8")

    def _serve_static(self, path: str) -> None:
        if not DIST.exists():
            self._send(b"<h1>frontend/dist missing - run npm run build</h1>")
            return
        rel = unquote(path.lstrip("/")) or "index.html"
        target = (DIST / rel).resolve()
        if not str(target).startswith(str(DIST.resolve())) or not target.is_file():
            target = DIST / "index.html"
        self._send(target.read_bytes(), 200, MIME.get(target.suffix, "application/octet-stream"))

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(b"", 204)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/health":
            llm = get_llm("auto")
            self._send_json({"ok": True, "mode": llm_kind(llm)})
        elif path == "/api/sample":
            self._send_json(_load_samples())
        elif path == "/api/runs":
            try:
                self._send_json({"runs": list_runs()})
            except Exception as err:  # noqa: BLE001
                self._send_json({"error": f"读取归档失败：{err}"}, 500)
        elif path == "/api/run":
            run_id = (parse_qs(parsed.query).get("run_id") or [""])[0]
            try:
                run = load_run(run_id)
                run["result"] = _normalize_history(run.get("result") or {})
                run["package"] = valid_package_indices(run.get("result") or {})
                self._send_json(run)
            except (ValueError, FileNotFoundError) as err:
                self._send_json({"error": str(err)}, 404)
            except Exception as err:  # noqa: BLE001
                self._send_json({"error": f"读取归档失败：{err}"}, 500)
        elif path == "/api/review-package":
            run_id = (parse_qs(parsed.query).get("run_id") or [""])[0]
            try:
                run = load_run(run_id)
                blob = build_review_package_zip(run["result"], run["images"],
                                                run_id)
            except (ValueError, FileNotFoundError) as err:
                self._send_json({"error": str(err)}, 404)
                return
            except Exception as err:  # noqa: BLE001
                self._send_json({"error": f"生成复审包失败：{err}"}, 500)
                return
            self._send(blob, 200, "application/zip",
                       {"Content-Disposition":
                        f'attachment; filename="biyjian-review-{run_id}.zip"'})
        elif path == "/api/tsa/history":
            try:
                self._send_json({"history": list_tsa_history()})
            except Exception as err:  # noqa: BLE001
                self._send_json({"error": f"读取签名历史失败：{err}"}, 500)
        elif path == "/api/tsa/item":
            raw_id = (parse_qs(parsed.query).get("id") or [""])[0]
            try:
                item_id = int(raw_id)
            except ValueError:
                self._send_json({"error": "id 须为整数"}, 400)
                return
            try:
                item = get_tsa_item(item_id)
            except Exception as err:  # noqa: BLE001
                self._send_json({"error": f"读取签名记录失败：{err}"}, 500)
                return
            if item is None:
                self._send_json({"error": f"记录不存在：{item_id}"}, 404)
                return
            self._send_json(item)
        else:
            self._serve_static(path)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8", errors="replace")

        if path == "/api/compare":
            try:
                payload = json.loads(raw or "{}")
            except json.JSONDecodeError:
                self._send_json({"error": "请求体须为 JSON"}, 400)
                return
            try:
                q_in = payload.get("questioned")
                if isinstance(q_in, dict):
                    q_in = [q_in]
                if not q_in or not isinstance(q_in, list):
                    raise ImageError(f"请上传 1–{MAX_QUES} 张检材图片")
                if len(q_in) > MAX_QUES:
                    raise ImageError(f"检材最多 {MAX_QUES} 张")
                q_items = []
                for node in q_in:
                    b64, meta = _decode_img(node)
                    q_items.append({"b64": b64, "label": meta["filename"] or "检材图片"})
                samples_in = payload.get("samples") or []
                if not samples_in:
                    raise ImageError("请至少上传 1 张样本图片")
                if len(samples_in) > MAX_SAMPLES:
                    raise ImageError(f"样本最多 {MAX_SAMPLES} 张")
                samples = []
                for s in samples_in:
                    b64, meta = _decode_img(s)
                    samples.append({"b64": b64, "label": meta["filename"] or "样本"})
            except ImageError as err:
                self._send_json({"error": str(err)}, 400)
                return

            scenario = (payload.get("scenario") or "").strip()[:200]
            llm = get_llm("auto")

            # 分析耗时可达数分钟：后台计算 + 心跳分块，防止浏览器 fetch 超时断连
            box: dict = {}

            def _work() -> None:
                try:
                    with self.lock:
                        box["result"] = compare_all(llm, q_items, samples)
                except Exception as err:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    box["error"] = str(err)

            t = threading.Thread(target=_work, daemon=True)
            t.start()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while t.is_alive():
                try:
                    self._write_chunk(b" ")
                except OSError:
                    return  # 客户端已断开，计算继续不输出
                t.join(timeout=20)

            if "error" in box:
                self._write_chunk(json.dumps(
                    {"error": f"分析失败：{box['error']}"},
                    ensure_ascii=False).encode("utf-8"))
                self._write_chunk(b"")
                return

            result = box["result"]
            meta = {
                "questioned_name": "、".join(q["label"] for q in q_items),
                "samples_name": ("、".join(s["label"] for s in samples)
                                 if len(samples) <= 10
                                 else f"{len(samples)} 张（{samples[0]['label']} 等）"),
                "scenario": scenario,
            }
            report = build_report(result, meta)
            try:
                run_id = save_run(result, q_items, samples, meta, report)
            except Exception as err:  # noqa: BLE001
                run_id = ""
                print(f"[archive] 存档失败：{err}", flush=True)

            self._write_chunk(json.dumps(
                result_payload(result, report, run_id),
                ensure_ascii=False).encode("utf-8"))
            self._write_chunk(b"")

        elif path == "/api/reinclude":
            # 人工复审推翻 AI 筛除：把指定比对对重新纳入并重算该对
            try:
                payload = json.loads(raw or "{}")
            except json.JSONDecodeError:
                self._send_json({"error": "请求体须为 JSON"}, 400)
                return
            run_id = str(payload.get("run_id") or "")
            includes = payload.get("pairs") or []
            if not run_id or not includes:
                self._send_json({"error": "需提供 run_id 与待纳入的比对对"}, 400)
                return
            if not isinstance(includes, list) or len(includes) > 20:
                self._send_json({"error": "单次最多重新纳入 20 个比对对"}, 400)
                return
            try:
                run = load_run(run_id)
            except (ValueError, FileNotFoundError) as err:
                self._send_json({"error": str(err)}, 404)
                return
            q_b64s = [i["data"] for i in (run["images"].get("questioned") or [])]
            s_b64s = [i["data"] for i in (run["images"].get("samples") or [])]
            llm = get_llm("auto")
            box: dict = {}

            def _work() -> None:
                try:
                    with self.lock:
                        result = include_pairs(llm, run["result"], q_b64s,
                                               s_b64s, includes)
                        report = build_report(result, run.get("meta") or {})
                        update_run(run_id,
                                   rating=result["overall_rating"],
                                   confidence=result["overall_confidence"],
                                   result=result, report=report)
                        box["result"] = result
                        box["report"] = report
                except Exception as err:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    box["error"] = str(err)

            t = threading.Thread(target=_work, daemon=True)
            t.start()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while t.is_alive():
                try:
                    self._write_chunk(b" ")
                except OSError:
                    return
                t.join(timeout=20)

            if "error" in box:
                self._write_chunk(json.dumps(
                    {"error": f"重新纳入失败：{box['error']}"},
                    ensure_ascii=False).encode("utf-8"))
                self._write_chunk(b"")
                return
            self._write_chunk(json.dumps(
                result_payload(box["result"], box["report"], run_id),
                ensure_ascii=False).encode("utf-8"))
            self._write_chunk(b"")

        elif path == "/api/review":
            try:
                payload = json.loads(raw or "{}")
            except json.JSONDecodeError:
                self._send_json({"error": "请求体须为 JSON"}, 400)
                return
            try:
                saved = save_review(payload.get("run_id") or "",
                                    payload.get("reviews") or [])
            except (ValueError, FileNotFoundError) as err:
                self._send_json({"error": str(err)}, 400)
                return
            except Exception as err:  # noqa: BLE001
                self._send_json({"error": f"保存复审失败：{err}"}, 500)
                return
            self._send_json({"ok": True, "review": saved})

        elif path == "/api/tsa":
            try:
                payload = json.loads(raw or "{}")
            except json.JSONDecodeError:
                self._send_json({"error": "请求体须为 JSON"}, 400)
                return
            node = payload.get("pdf")
            if not isinstance(node, dict):
                self._send_json({"error": "请上传 PDF 文件"}, 400)
                return
            data_b64 = (node.get("data") or "").strip()
            if "," in data_b64[:64]:  # dataURL 形式
                data_b64 = data_b64.split(",", 1)[1]
            try:
                data = base64.b64decode(data_b64)
            except Exception:  # noqa: BLE001
                self._send_json({"error": "PDF 内容不是有效的 base64"}, 400)
                return
            if len(data) > 30 * 1024 * 1024:
                self._send_json({"error": "PDF 超过 30MB 上限"}, 400)
                return
            if not data.startswith(b"%PDF"):
                self._send_json({"error": "文件不是有效的 PDF"}, 400)
                return
            try:
                res = inspect_pdf_signatures(data)
            except Exception as err:  # noqa: BLE001 异常必须回 JSON，断连会被浏览器报成 Failed to fetch
                self._send_json({"error": f"签名检验失败：{err}"}, 500)
                return
            res["filename"] = (node.get("filename") or "文件.pdf")[:120]
            try:  # 结果写入电子签名历史库，供追溯（不保存 PDF 原件）
                res["id"] = insert_tsa(res["filename"], res)
            except Exception:  # noqa: BLE001
                pass
            self._send_json(res)

        elif path == "/api/export":
            try:
                payload = json.loads(raw or "{}")
            except json.JSONDecodeError:
                self._send_json({"error": "请求体须为 JSON"}, 400)
                return
            report = (payload.get("report") or "").strip()
            if not report:
                self._send_json({"error": "report 不能为空"}, 400)
                return
            title = (payload.get("title") or "笔迹比对分析报告（AI 辅助）").strip()
            try:
                blob = report_to_docx(report, title)
            except Exception as err:  # noqa: BLE001 回 JSON 错误，避免断连（Failed to fetch）
                self._send_json({"error": f"导出失败：{err}"}, 500)
                return
            self._send(blob, 200,
                       "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                       {"Content-Disposition": 'attachment; filename="biyjian-report.docx"'})
        else:
            self._send_json({"error": "Not Found"}, 404)

    def log_message(self, *args) -> None:
        pass


def result_payload(result: dict, report: str, run_id: str) -> dict:
    """比对结果 → 前端 JSON（compare 与 reinclude 共用）。"""
    def _pair_json(p: dict) -> dict:
        return {"sample_index": p["sample_index"],
                "sample_label": p["sample_label"],
                "rating": p["rating"], "confidence": p["confidence"],
                "band": score_band(p["algo"]["score"]),
                "suggestion": p["suggestion"], "markdown": p["markdown"],
                "algo": p["algo"], "algo_rating": p["algo_rating"],
                "note": p.get("note", ""),
                "legibility_note": p.get("legibility_note", ""),
                "ai_review": p.get("ai_review"),
                "reviewable": p.get("reviewable"),
                "usable": p.get("usable", True),
                "screen": p.get("screen")}

    return {
        "run_id": run_id,
        "llm_mode": result.get("llm_mode", "vision"),
        "package": result.get("package") or valid_package_indices(result),
        "sample_screening": result.get("sample_screening") or [],
        "rating": result["overall_rating"],
        "confidence": result["overall_confidence"],
        "suggestion": result["suggestion"],
        "questioned": [
            {"label": b["label"],
             "rating": b["rating"],
             "confidence": b["confidence"],
             "suggestion": b["suggestion"],
             "assessment": b.get("assessment"),
             "excluded": b.get("excluded") or [],
             "extras": b.get("extras"),
             "top_pairs": [_pair_json(p) for p in b["top_pairs"]],
             "algo_rank": [
                 {"sample_index": p["sample_index"],
                  "sample_label": p["sample_label"],
                  "score": p["algo"]["score"],
                  "band": score_band(p["algo"]["score"]),
                  "algo_rating": p["algo_rating"],
                  "deep": p["deep"],
                  "usable": p.get("usable", True),
                  "screen": p.get("screen")}
                 for p in b["pairs"]],
             }
            for b in result["questioned"]
        ],
        "report": report,
        "disclaimer": "本分析不构成司法鉴定意见，不评价证据证明力。",
    }


def _decode_img(node) -> tuple[str, dict]:
    if not isinstance(node, dict):
        raise ImageError("图片字段缺失")
    data_b64 = (node.get("data") or "").strip()
    if "," in data_b64[:64]:  # dataURL 形式
        data_b64 = data_b64.split(",", 1)[1]
    try:
        data = base64.b64decode(data_b64)
    except Exception as err:  # noqa: BLE001
        raise ImageError("图片内容不是有效的 base64") from err
    return prepare_image(node.get("filename") or "", data)


def _normalize_history(result: dict) -> dict:
    """归档旧数据补 algo_rank / excluded，保证历史记录也能看到排序与筛除清单。"""
    for b in result.get("questioned") or []:
        pairs = b.get("pairs") or []
        for p in pairs + (b.get("top_pairs") or []):
            p["band"] = score_band((p.get("algo") or {}).get("score", 0))
        if not b.get("algo_rank"):
            b["algo_rank"] = [
                {"sample_index": p.get("sample_index"),
                 "sample_label": p.get("sample_label"),
                 "score": (p.get("algo") or {}).get("score"),
                 "band": score_band((p.get("algo") or {}).get("score", 0)),
                 "algo_rating": p.get("algo_rating"),
                 "deep": p.get("deep", False),
                 "usable": p.get("usable", True),
                 "screen": p.get("screen")}
                for p in pairs]
        if b.get("excluded") is None:
            b["excluded"] = [
                {"sample_index": p.get("sample_index"),
                 "sample_label": p.get("sample_label"),
                 "score": (p.get("algo") or {}).get("score"),
                 "band": score_band((p.get("algo") or {}).get("score", 0)),
                 "verdict": (p.get("screen") or {}).get("verdict") or "无效",
                 "reasons": (p.get("screen") or {}).get("reasons")
                            or ["筛查未通过（未记录具体理由）"]}
                for p in pairs if not p.get("usable", True)]
    return result


def _load_samples() -> dict:
    out = []
    if SAMPLES.exists():
        for p in sorted(SAMPLES.glob("*.png")) + sorted(SAMPLES.glob("*.jpg")):
            out.append({
                "name": p.name,
                "data": base64.b64encode(p.read_bytes()).decode(),
            })
    return {"samples": out}


def main() -> None:
    ap = argparse.ArgumentParser(description="笔鉴 Web 服务")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    try:  # 存量 JSON 归档一次性导入 SQLite（幂等，不删原文件）
        m = migrate_legacy()
        print(f"[migrate] 存量迁移：{m}", flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"[migrate] 存量迁移失败（服务继续启动）：{err}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    mode = "Vue 前端" if DIST.exists() else "无前端（仅 API）"
    llm = get_llm("auto")
    print(f"笔鉴已启动：http://{args.host}:{args.port}  （{mode}，LLM={llm_kind(llm)}，Ctrl+C 退出）")
    server.serve_forever()


if __name__ == "__main__":
    main()
