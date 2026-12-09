"""真实 VLM 比对质量测试（临时）：一对样本，看可解释分析质量。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.compare import compare_all, compare_pair, extract_features
from app.imgprep import prepare_image
from app.llm import get_llm
from app.report import build_report

base = ROOT / "demo" / "samples"
q_b64, _ = prepare_image("writer_a-检材.png", (base / "writer_a-检材.png").read_bytes())
s_b64, _ = prepare_image("writer_a-样本1.png", (base / "writer_a-样本1.png").read_bytes())

llm = get_llm("auto")
print(f"LLM={type(llm).__name__} model={os.environ.get('LLM_MODEL')}")

print("1) 特征提取（检材）...")
qf = extract_features(llm, q_b64, "检材（有争议笔迹）")
print(f"   content={qf.get('content')}  habits={qf.get('habits')}")

print("2) 双图比对...")
from app.features import compare_images
import base64
algo = compare_images(base64.b64decode(q_b64), base64.b64decode(s_b64))
print(f"   algo score={algo['score']}")
pair = compare_pair(llm, q_b64, s_b64, algo, "writer_a-样本1.png")
print(f"   rating={pair['rating']}  conf={pair['confidence']}")
print("--- 比对分析 markdown ---")
print(pair["markdown"])
