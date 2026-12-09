"""API 端到端验收（临时）：走 HTTP 完整链路。"""
import base64
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
base = ROOT / "demo" / "samples"


def img(name):
    return {"filename": name,
            "data": base64.b64encode((base / name).read_bytes()).decode()}


payload = {
    "questioned": img("writer_a-检材.png"),
    "samples": [img("writer_a-样本1.png"), img("writer_b-样本1.png")],
    "scenario": "API 验收：借条签名争议",
}
req = urllib.request.Request(
    "http://127.0.0.1:8010/api/compare",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
print("POST /api/compare ... (1-2 min)")
with urllib.request.urlopen(req, timeout=300) as resp:
    r = json.loads(resp.read().decode("utf-8"))

print(f"rating={r['rating']}  confidence={r['confidence']}")
print(f"suggestion={r['suggestion'][:120]}")
for p in r["pairs"]:
    print(f"  pair vs {p['sample_label']}: rating={p['rating']} conf={p['confidence']} algo={p['algo']['score']}")
print(f"report_len={len(r['report'])}")

# 导出 Word
req2 = urllib.request.Request(
    "http://127.0.0.1:8010/api/export",
    data=json.dumps({"report": r["report"], "title": "笔迹比对分析报告（AI 辅助）"}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req2, timeout=60) as resp:
    blob = resp.read()
out = ROOT / "demo" / "验收报告.docx"
out.write_bytes(blob)
print(f"docx={out} size={len(blob)}")

md = ROOT / "demo" / "验收报告.md"
md.write_text(r["report"], encoding="utf-8")
print("OK")
