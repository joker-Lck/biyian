"""全流水线冒烟测试：mock LLM 跑通 compare → report → docx（临时）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.cli import main as cli_main

base = ROOT / "demo" / "samples"
out_md = ROOT / "demo" / "测试报告-mock.md"
out_docx = ROOT / "demo" / "测试报告-mock.docx"

sys.argv = ["biyjian", "compare",
            "-q", str(base / "writer_a-检材.png"),
            "-s", str(base / "writer_a-样本1.png"), str(base / "writer_b-样本1.png"),
            "-o", str(out_md), "--docx", str(out_docx),
            "--scenario", "冒烟测试：借条签名争议", "--llm", "mock"]
rc = cli_main()
print(f"CLI exit={rc}")
print(f"md exists={out_md.exists()} size={out_md.stat().st_size if out_md.exists() else 0}")
print(f"docx exists={out_docx.exists()} size={out_docx.stat().st_size if out_docx.exists() else 0}")
if out_md.exists():
    text = out_md.read_text(encoding="utf-8")
    print("--- report head ---")
    print("\n".join(text.splitlines()[:25]))
