"""验证预筛剔除：明显草书 / 明显复印件不进入特征评级，但留在剔除列并附理由。"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import compare, forensics
from app.llm import MockLLM

S = Path("demo/samples")


def item(p):
    return {"b64": base64.b64encode(p.read_bytes()).decode(), "label": p.name}


q = [item(S / "writer_a-检材.png")]
ss = [item(S / "writer_a-样本1.png"), item(S / "writer_b-样本1.png")]
_ORIG_FEATURES = compare.extract_features


def run_cursive():
    def fake_features(llm, b64, label):
        if "writer_a-样本1" in label:
            return {"script_type": "草书", "legibility": {"recognizable": True, "reason": ""}}
        return {"script_type": "楷书", "legibility": {"recognizable": True, "reason": ""}}
    compare.extract_features = fake_features
    try:
        res = compare.compare_all(MockLLM(), q, ss)
    finally:
        compare.extract_features = _ORIG_FEATURES
    block = res["questioned"][0]
    bad = [p for p in block["pairs"] if not p["usable"]]
    assert bad, "草书样本应被剔除"
    assert "草书" in bad[0]["screen"]["reasons"][0]
    assert all(p["sample_index"] != bad[0]["sample_index"] for p in block["top_pairs"]), \
        "草书样本不应进入评级对"
    assert any("草书" in e["reasons"][0] for e in block["excluded"]), "剔除列需附理由"
    return block


def run_photocopy():
    real = forensics.analyze

    def fake(png):
        return {"verdict": "复印件特征为主", "confidence": "高",
                "notes": ["边缘过渡带极窄、网点明显"]}

    forensics.analyze = fake
    try:
        res = compare.compare_all(MockLLM(), q, ss)
    finally:
        forensics.analyze = real
    block = res["questioned"][0]
    bad = [p for p in block["pairs"] if not p["usable"]]
    assert len(bad) == 2, "明显复印件样本应全部被剔除"
    assert all("复印件" in p["screen"]["reasons"][0] for p in bad)
    assert len(block["excluded"]) == 2
    assert all("复印件" in e["reasons"][0] for e in block["excluded"])
    return block


b1 = run_cursive()
b2 = run_photocopy()
print("OK: 草书/复印件进入剔除列并附理由，不参与评级")
print("   草书剔除后评级对:", [p["sample_label"] for p in b1["top_pairs"]])
print("   复印件剔除后评级对:", [p["sample_label"] for p in b2["top_pairs"]])
