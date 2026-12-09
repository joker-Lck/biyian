"""验证可辨性口径：字形读不出 ≠ 不可比对；只有图像质量问题才判不可识别。"""
import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import compare
from app.llm import MockLLM

S = Path("demo/samples")


def item(p):
    return {"b64": base64.b64encode(p.read_bytes()).decode(), "label": p.name}


q = [item(S / "writer_a-检材.png")]
ss = [item(S / "writer_a-样本1.png")]


def run_with(reason: str) -> dict:
    compare.extract_features = lambda llm, b64, label: {
        "legibility": {"recognizable": False, "reason": reason}}
    res = compare.compare_all(MockLLM(), q, ss)
    return res["questioned"][0]["top_pairs"][0]


# 1) 花体/签名式写法：笔画可辨 → 保留比对评级，附可辨性说明
p = run_with("单字草写/花体签名式写法，笔形与规范楷书对应关系不明确，难以辨识为具体汉字")
assert p["rating"] in ("基本符合", "稍有差异", "差异显著", "差异明显"), \
    f"花体/签名式写法不应被吞成无法判断，实际 {p['rating']}"
assert p["ai_review"] is None, "不应进入「AI 已判不可识别」"
assert "可辨" in (p.get("legibility_note") or ""), "应附可辨性说明"

# 1b) 模型写「图像本身清晰，非因模糊所致」：否定片段不能误判为图像质量问题
p = run_with("签名式写迹，字形无法对应到确定的汉字（图像本身清晰，非因模糊所致）")
assert p["rating"] != "无法判断", "否定的「模糊」表述不应把清晰图判成不可识别"

# 2) 图像质量问题：模糊/遮挡 → 不可识别 + 无法判断
p = run_with("图像严重模糊且局部遮挡，笔画无法辨认")
assert p["ai_review"] and p["ai_review"]["verdict"] == "不可识别"
assert p["rating"] == "无法判断"
assert not p.get("legibility_note")

print("OK: 字形不可 OCR 仍可比对；图像质量差才判不可识别")
