"""验证：人工推翻 AI 筛除后，样本恢复可用、评级门控随之重算。"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import compare, dynamics
from app.llm import MockLLM
from app.report import build_report

S = Path("demo/samples")

orig = dynamics.screen_sample
state = {"n": 0}


def fake_screen(q, s):
    """第二次筛查强制判无效，制造一个被筛除样本。"""
    state["n"] += 1
    if state["n"] == 2:
        return {"verdict": "无效",
                "reasons": ["测试：样本书写状态异常（伪装/慢写迹象明显）"]}
    return orig(q, s)


compare.dynamics.screen_sample = fake_screen


def item(p):
    return {"b64": base64.b64encode(p.read_bytes()).decode(), "label": p.name}


q = [item(S / "writer_a-检材.png")]
ss = [item(S / "writer_a-样本1.png"), item(S / "writer_b-样本1.png"),
      item(S / "writer_a-样本2.png")]

res = compare.compare_all(MockLLM(), q, ss)
block = res["questioned"][0]
bad = block["excluded"][0]
# 新口径：≥1 份可用样本即评级，样本少只降置信度
assert block["assessment"]["status"] == "issued", "2 份可用样本也应评级"
assert block["assessment"]["n_usable"] == 2
assert block["rating"] != "无法判断", "有可用样本就应给出评级"
assert block["assessment"]["sample_caveat"], "样本 <3 份应提示置信度低"

res = compare.include_pairs(
    MockLLM(), res, [it["b64"] for it in q], [it["b64"] for it in ss],
    [{"q": 0, "s": bad["sample_index"], "reason": "人工核对笔速差异属书写工具造成"}])
block = res["questioned"][0]

assert not block["excluded"], "纳入后不应再有筛除样本"
assert block["assessment"]["n_usable"] == 3, "纳入后可用样本应为 3"
assert block["assessment"]["status"] == "issued"
assert block["rating"] != "无法判断"
assert not block["assessment"]["sample_caveat"], "3 份样本不应再有样本量提示"

inc = [p for p in block["pairs"] if p["sample_index"] == bad["sample_index"]][0]
assert inc["usable"] and inc["deep"], "纳入的比对对应可用且已深析"
assert "人工复审建议纳入" in inc["screen"]["reasons"][0], "纳入理由需留痕"
assert inc["markdown"], "纳入的比对对应有 VLM 分析文本"

report = build_report(res, {"questioned_name": q[0]["label"], "samples_name": "3"})
assert "已出具**算法相似度参考档位**" in report, "报告评级状态应同步更新"
assert "符合分项占比" in report, "报告应披露符合分项占比"

# 模型弃权时不应一票否决：按算法评级出具
from app.compare import reconcile
r, conf, note = reconcile("无法判断", "基本符合", "低")
assert r == "基本符合" and "算法" in note, "模型无法判断时应回落到算法评级"

print("OK: 1 份样本即评级 / 人工纳入 / 模型弃权回落算法")
