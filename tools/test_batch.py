"""批量流水线冒烟测试（mock LLM，不调真实模型）。"""
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.compare import compare_all
from app.llm import MockLLM
from app.report import build_report

base = ROOT / "demo" / "samples"


def item(p):
    return {"b64": base64.b64encode(Path(p).read_bytes()).decode(),
            "label": Path(p).name}


# 检材 2 × 样本 3（mock LLM → Top-3 全深析；含 1 个"草书"样本验证 AI 预判）
q_items = [item(base / "writer_a-检材.png"), item(base / "writer_b-样本1.png")]
samples = [item(base / "writer_a-样本1.png"), item(base / "writer_a-样本2.png"),
           item(base / "writer_b-样本1.png")]
samples[2]["label"] = "草书样本.png"  # mock 按标签模拟草书不可识别

result = compare_all(MockLLM(), q_items, samples, top_k=3)

assert result["llm_mode"] == "mock"
assert len(result["questioned"]) == 2
for b in result["questioned"]:
    assert len(b["pairs"]) == 3, f"pairs should be 3, got {len(b['pairs'])}"
    assert len(b["top_pairs"]) == 3
    scores = [p["algo"]["score"] for p in b["pairs"]]
    assert scores == sorted(scores, reverse=True), "pairs must be rank-sorted"
    by_label = {p["sample_label"]: p for p in b["top_pairs"]}
    cursive = by_label["草书样本.png"]
    assert cursive["ai_review"] and cursive["ai_review"]["verdict"] == "不可识别", \
        f"cursive should be auto-classified: {cursive['ai_review']}"
    assert cursive["reviewable"] is False
    assert "草书" in cursive["ai_review"]["reason"]
    for name, p in by_label.items():
        if name != "草书样本.png":
            assert p["ai_review"] is None and p["reviewable"] is True, name
    print(f"{b['label']}: rating={b['rating']} conf={b['confidence']} "
          f"scores={scores} ai_review={ {n: (p['ai_review'] or {}).get('verdict') for n, p in by_label.items()} }")

print(f"overall: {result['overall_rating']} / {result['overall_confidence']}")

report = build_report(result, {
    "questioned_name": "q1.png、q2.png",
    "samples_name": "s1.png 等 3 张",
    "scenario": "批量冒烟",
})
for marker in ["## 二、检材特征分析", "## 三、重点样本特征分析",
               "## 四、算法量化比对（全量）", "档位分布：",
               "## 五、特征比对分析", "## 六、比对结果参考",
               "综合评级"]:
    assert marker in report, f"report missing: {marker}"
print(f"report OK ({len(report)} chars)")
print("ALL PASS")
