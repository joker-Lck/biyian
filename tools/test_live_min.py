"""最小实时验证：1检材×1样本，走 HTTP + 真实模型，校验新响应结构。"""
import base64
import http.client
import json
import time
from pathlib import Path

BASE = "demo/samples"


def img(p):
    return {"filename": Path(p).name,
            "data": base64.b64encode(Path(p).read_bytes()).decode()}


payload = {
    "questioned": [img(f"{BASE}/writer_a-检材.png")],
    "samples": [img(f"{BASE}/writer_a-样本1.png")],
    "scenario": "最小实时验证",
}
conn = http.client.HTTPConnection("127.0.0.1", 8010, timeout=900)
t0 = time.time()
conn.request("POST", "/api/compare", body=json.dumps(payload).encode(),
             headers={"Content-Type": "application/json"})
resp = conn.getresponse()
body = resp.read()
dt = time.time() - t0
conn.close()
print(f"status={resp.status} in {dt:.0f}s", flush=True)
assert resp.status == 200, body[:300]
j = json.loads(body)
assert "llm_mode" in j, f"error response: {body[:300]}"
assert j["llm_mode"] == "vision", j["llm_mode"]
qs = j["questioned"]
assert len(qs) == 1
q = qs[0]
assert len(q["algo_rank"]) == 1
assert len(q["top_pairs"]) == 1 and q["top_pairs"][0]["markdown"]
print(f"  q: rating={q['rating']} conf={q['confidence']}", flush=True)
print(f"  overall: {j['rating']} / {j['confidence']}", flush=True)
assert "四、算法量化比对（全量）" in j["report"]
assert "五、特征比对分析" in j["report"]
assert "检材最多" not in body.decode()
print("ALL PASS", flush=True)
