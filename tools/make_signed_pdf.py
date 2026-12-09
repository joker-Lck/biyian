"""生成一份真实可验签的 PDF（自签名证书 + CMS detached 签名，用于回归测试/演示）。

用法：
    python tools/make_signed_pdf.py OUTPUT.pdf [--tamper]

依赖：openssl 命令行（生成证书与 CMS 签名）。不引入 Python 密码库。
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

CONTENTS_HEX_LEN = 8192   # /Contents 占位长度（hex 字符数）
BR_WIDTH = 12             # ByteRange 数字宽度


def _build_pdf(contents_hex: str) -> bytes:
    """构造一个带 /Sig 域的最小 PDF（ByteRange 占位为 0）。"""
    body = b"BT /F1 24 Tf 72 720 Td (BiJian signed PDF demo) Tj ET"
    objs = []
    objs.append(b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] /SigFlags 3 >> >>")
    objs.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                b"/Resources << /Font << /F1 7 0 R >> >> /Contents 4 0 R /Annots [5 0 R] >>")
    objs.append(b"<< /Length " + str(len(body)).encode() + b" >>\nstream\n" + body + b"\nendstream")
    objs.append(b"<< /Type /Annot /Subtype /Widget /FT /Sig /T (sig1) "
                b"/Rect [50 50 250 100] /F 4 /P 3 0 R /V 6 0 R >>")
    br = f"[0 {'0' * BR_WIDTH} {'0' * BR_WIDTH} {'0' * BR_WIDTH}]".encode()
    objs.append(b"<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /ETSI.CAdES.detached "
                b"/ByteRange " + br + b" /Contents <" + contents_hex.encode()
                + b"> /M (D:20260101080000Z) >>")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.6\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


def _run(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.PIPE)


def make(out_path: Path, tamper: bool = False) -> None:
    work = Path(tempfile.mkdtemp(prefix="bijian-sign-"))
    _run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
          "-keyout", "key.pem", "-out", "cert.pem", "-days", "365", "-nodes",
          "-subj", "/CN=BiJian Demo Signer/O=BiJian"], work)

    pdf = _build_pdf("0" * CONTENTS_HEX_LEN)
    lt = pdf.index(b"<" + b"0" * 8)          # /Contents 的 '<'
    gt = pdf.index(b">", lt)                 # /Contents 的 '>'
    r1 = lt
    r2_start = gt + 1
    r2_len = len(pdf) - r2_start
    br = f"[0 {r1:0{BR_WIDTH}d} {r2_start:0{BR_WIDTH}d} {r2_len:0{BR_WIDTH}d}]".encode()
    old_br = f"[0 {'0' * BR_WIDTH} {'0' * BR_WIDTH} {'0' * BR_WIDTH}]".encode()
    assert len(br) == len(old_br), "ByteRange 占位宽度不一致"
    pdf = pdf.replace(old_br, br, 1)

    content = pdf[:r1] + pdf[r2_start:]
    (work / "content.bin").write_bytes(content)
    _run(["openssl", "cms", "-sign", "-binary", "-in", "content.bin",
          "-signer", "cert.pem", "-inkey", "key.pem", "-md", "sha256",
          "-outform", "DER", "-out", "sig.der"], work)

    sig_hex = (work / "sig.der").read_bytes().hex().upper()
    if len(sig_hex) > CONTENTS_HEX_LEN:
        raise SystemExit(f"签名 {len(sig_hex)} hex 超过占位 {CONTENTS_HEX_LEN}")
    filled = sig_hex + "0" * (CONTENTS_HEX_LEN - len(sig_hex))
    pdf = pdf[:lt + 1] + filled.encode() + pdf[lt + 1 + CONTENTS_HEX_LEN:]

    if tamper:
        # 在正文流里改一个字节（落在 ByteRange 覆盖范围内）→ 验签应失败
        pos = pdf.index(b"BiJian signed PDF demo")
        pdf = pdf[:pos] + b"X" + pdf[pos + 1:]

    out_path.write_bytes(pdf)
    print(f"已生成：{out_path}（{len(pdf)} bytes，签名 {len(sig_hex) // 2} bytes）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--tamper", action="store_true")
    args = ap.parse_args()
    make(Path(args.output), args.tamper)


if __name__ == "__main__":
    main()
