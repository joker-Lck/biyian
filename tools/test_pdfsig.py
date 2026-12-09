"""验证 PDF 签名值校验（CMS/RSA）与 PAdES 定级（ETSI EN 319 142-1）。"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.tsa import _pades_level, inspect_pdf_signatures
from tools.make_signed_pdf import make

tmp = Path(tempfile.mkdtemp(prefix="bijian-pdfsig-"))
good = tmp / "good.pdf"
bad = tmp / "bad.pdf"
make(good)
make(bad, tamper=True)

res = inspect_pdf_signatures(good.read_bytes())
sig = res["signatures"][0]
assert res["signature_count"] == 1
assert sig["integrity"] == "通过", sig["integrity"]
assert res["integrity_verdict"] == "通过"
assert res["pades_level"] == "B-B", res["pades_level"]
assert res["verdict"] == "未附加可信时间戳"
assert sig.get("signer") == "BiJian Demo Signer", sig.get("signer")

res2 = inspect_pdf_signatures(bad.read_bytes())
assert res2["signatures"][0]["integrity"].startswith("不通过"), res2["signatures"][0]["integrity"]
assert res2["integrity_verdict"] == "不通过"
assert res2["verdict"] == "签名值校验不通过"

# PAdES 分级：签名时间戳 → B-T；+DSS → B-LT；+文档时间戳 → B-LTA
assert _pades_level(False, False, False) == "B-B"
assert _pades_level(True, False, False) == "B-T"
assert _pades_level(False, True, False) == "B-T"
assert _pades_level(True, False, True) == "B-LT"
assert _pades_level(False, True, True) == "B-LTA"
assert _pades_level(True, True, True) == "B-LTA"

print("OK: CMS 验签通过/篡改失败；PAdES 分级 B-B/B-T/B-LT/B-LTA 正确")
