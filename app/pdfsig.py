"""PDF 数字签名值校验（CMS SignedData / PKCS#7，RSA PKCS#1 v1.5）。

只做「验证」侧：解析 /Contents 里的 CMS，按 /ByteRange 拼接原文、重算摘要、
校验 signedAttrs.messageDigest、再用证书公钥验签名值。不依赖第三方密码库，
RSA 用内建整数运算完成。

限制（会在结果里明确标注）：
- 支持 RSA（pkcs1v15）签名；ECDSA / SM2 暂不校验签名值（标「无法验证」）；
- 支持 CMS signedAttrs 形式（PDF 常见）；无 signedAttrs 的罕见形式按原文验签；
- 不校验证书链、吊销状态（需信任锚与在线查询，另行处理）。
"""
from __future__ import annotations

import hashlib

# ---------------------------------------------------------------- DER 基础

class DerError(ValueError):
    pass


def _read_len(buf: bytes, pos: int) -> tuple[int, int]:
    if pos >= len(buf):
        raise DerError("length 截断")
    b = buf[pos]
    pos += 1
    if b < 0x80:
        return b, pos
    n = b & 0x7F
    if n == 0 or pos + n > len(buf):
        raise DerError("length 非法")
    return int.from_bytes(buf[pos:pos + n], "big"), pos + n


def _tlv(buf: bytes, pos: int) -> tuple[int, bytes, int, int]:
    """返回 (tag, body, body_start, next_pos)。"""
    if pos >= len(buf):
        raise DerError("tlv 截断")
    tag = buf[pos]
    length, body_start = _read_len(buf, pos + 1)
    end = body_start + length
    if end > len(buf):
        raise DerError("tlv 数据截断")
    return tag, buf[body_start:end], body_start, end


def _children(buf: bytes, start: int, end: int, want: int | None = None):
    pos = start
    while pos < end:
        tag, body, bstart, nxt = _tlv(buf, pos)
        if want is None or tag == want:
            yield tag, body, pos, bstart, nxt
        pos = nxt


def _oid(body: bytes) -> str:
    if not body:
        return ""
    first = body[0]
    parts = [first // 40, first % 40]
    val = 0
    for b in body[1:]:
        val = (val << 7) | (b & 0x7F)
        if not b & 0x80:
            parts.append(val)
            val = 0
    return ".".join(str(p) for p in parts)


def _int(body: bytes) -> int:
    return int.from_bytes(body or b"\x00", "big")


def _s(body: bytes) -> str:
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        return body.decode("latin-1", "replace")


def _name_str(tag: int, body: bytes) -> str:
    """X.509 Name 里的字符串类型：BMPString/UTF8String/PrintableString 等。"""
    if tag == 0x1E:      # BMPString
        return body.decode("utf-16-be", "replace")
    if tag == 0x0C:      # UTF8String
        return body.decode("utf-8", "replace")
    return _s(body)


# ---------------------------------------------------------------- 摘要与 RSA

_OID_DIGEST = {
    "2.16.840.1.101.3.4.2.1": ("sha256", "SHA-256"),
    "2.16.840.1.101.3.4.2.2": ("sha384", "SHA-384"),
    "2.16.840.1.101.3.4.2.3": ("sha512", "SHA-512"),
    "1.3.14.3.2.26": ("sha1", "SHA-1"),
}

# DigestInfo DER 前缀（不含摘要本身）
_DIGESTINFO = {
    "sha256": bytes.fromhex("3031300d060960864801650304020105000420"),
    "sha384": bytes.fromhex("3041300d060960864801650304020205000430"),
    "sha512": bytes.fromhex("3051300d060960864801650304020305000440"),
    "sha1": bytes.fromhex("3021300906052b0e03021a05000414"),
}

_OID_RSA = "1.2.840.113549.1.1.1"


def _digest(name: str, data: bytes) -> bytes:
    return hashlib.new(name, data).digest()


def _rsa_verify(n: int, e: int, signature: bytes, digest_name: str,
                digest_value: bytes) -> tuple[bool, str]:
    """RSA PKCS#1 v1.5 验签（只做验证，公钥运算）。"""
    k = (n.bit_length() + 7) // 8
    if len(signature) > k:
        return False, "签名值长度超过模长"
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False, "签名值越界"
    m = pow(s, e, n).to_bytes(k, "big")
    prefix = _DIGESTINFO.get(digest_name)
    if prefix is None:
        return False, f"不支持的摘要算法 {digest_name}"
    expected = b"\x00\x01" + b"\xff" * (k - len(prefix) - len(digest_value) - 3) \
        + b"\x00" + prefix + digest_value
    if len(m) != len(expected):
        return False, "填充长度不符"
    if m != expected:
        return False, "签名值与摘要不匹配（内容可能被篡改，或非该证书所签）"
    return True, ""


# ---------------------------------------------------------------- ASN.1 结构

def _alg(content: bytes) -> tuple[str, dict]:
    """AlgorithmIdentifier 内容 → (oid, params)。"""
    tag, oid_body, _, nxt = _tlv(content, 0)
    oid = _oid(oid_body)
    params = {}
    if nxt < len(content):
        ptag, pbody, _, _ = _tlv(content, nxt)
        params["tag"] = ptag
        params["body"] = pbody
    return oid, params


def _name_cn(raw: bytes) -> str:
    """从 Name DER 里提取 CN（2.5.4.3），失败返回空串。"""
    try:
        _, body, _, _ = _tlv(raw, 0)  # SEQUENCE
        for _t, rdn, *_ in _children(body, 0, len(body)):
            for _t2, atv, *_ in _children(rdn, 0, len(rdn)):
                pos = 0
                tag, oid_body, _, nxt = _tlv(atv, 0)
                if _oid(oid_body) != "2.5.4.3":
                    continue
                vtag, val, _, _ = _tlv(atv, nxt)
                return _name_str(vtag, val)
    except Exception:  # noqa: BLE001
        pass
    return ""


def _cert_info(der: bytes) -> dict:
    """Certificate → {serial, issuer_cn, subject_cn, not_before, not_after, n, e, key_type}。"""
    tag, cert, _, _ = _tlv(der, 0)          # Certificate SEQUENCE
    tag, tbs, tstart, tend = _tlv(cert, 0)  # TBSCertificate
    fields = []
    pos = 0
    # 可选 [0] version
    tag, body, bstart, nxt = _tlv(tbs, pos)
    if tag == 0xA0:
        pos = nxt
    serial_tag, serial_body, _, nxt = _tlv(tbs, pos)
    serial = _int(serial_body)
    pos = nxt
    _sig_tag, _sig_body, _, nxt = _tlv(tbs, pos)  # signature
    pos = nxt
    iss_tag, issuer_body, _, nxt = _tlv(tbs, pos)
    issuer_cn = _name_cn(tbs[pos:nxt])
    pos = nxt
    val_tag, validity_body, _, nxt = _tlv(tbs, pos)
    times = []
    for _t, tb, *_ in _children(validity_body, 0, len(validity_body)):
        times.append(_s(tb))
    pos = nxt
    sub_tag, subject_body, _, nxt = _tlv(tbs, pos)
    subject_cn = _name_cn(tbs[pos:nxt])
    pos = nxt
    spki_tag, spki_body, _, _ = _tlv(tbs, pos)
    # SPKI: SEQUENCE { AlgorithmIdentifier, BIT STRING }
    _, alg_body, _, spki_next = _tlv(spki_body, 0)
    key_oid, _p = _alg(alg_body)
    bit_tag, bit_body, _, _ = _tlv(spki_body, spki_next)
    key_bytes = bit_body[1:] if bit_body and bit_body[0] == 0 else bit_body
    n = e = None
    if key_oid == _OID_RSA:
        _, rsa_body, _, _ = _tlv(key_bytes, 0)
        _, n_body, _, rsa_next = _tlv(rsa_body, 0)
        _, e_body, _, _ = _tlv(rsa_body, rsa_next)
        n, e = _int(n_body), _int(e_body)
    return {"serial": serial, "issuer_cn": issuer_cn, "subject_cn": subject_cn,
            "not_before": times[0] if times else "", "not_after": times[1] if len(times) > 1 else "",
            "n": n, "e": e, "key_oid": key_oid}


def parse_signed_data(der: bytes) -> dict:
    """解析 CMS ContentInfo/SignedData。"""
    tag, ci, _, _ = _tlv(der, 0)
    tag, oid_body, _, nxt = _tlv(ci, 0)
    if _oid(oid_body) != "1.2.840.113549.1.7.2":
        raise DerError("不是 CMS SignedData")
    tag, wrapped, _, _ = _tlv(ci, nxt)   # [0] EXPLICIT
    tag, sd, _, _ = _tlv(wrapped, 0)     # SignedData SEQUENCE
    pos = 0
    _, _ver, _, pos = _tlv(sd, pos)      # version
    _, _digests, _, pos = _tlv(sd, pos)  # digestAlgorithms
    _, eci, _, pos = _tlv(sd, pos)       # encapContentInfo
    certs = []
    signer_infos_raw = b""
    signer_infos_off = None
    while pos < len(sd):
        tag, body, bstart, nxt = _tlv(sd, pos)
        if tag == 0xA0:                  # certificates
            for _t, _cbody, cstart, _bst, cend in _children(sd, bstart, nxt):
                certs.append(sd[cstart:cend])
        elif tag == 0x31:                # signerInfos
            signer_infos_raw, signer_infos_off = body, bstart
        pos = nxt
    if signer_infos_off is None:
        raise DerError("缺少 signerInfos")
    infos = []
    for _t, si, *_ in _children(sd, signer_infos_off, signer_infos_off + len(signer_infos_raw)):
        infos.append(_parse_signer_info(si, certs))
    return {"signers": infos}


def _parse_signer_info(si_body: bytes, certs: list[bytes]) -> dict:
    pos = 0
    _, _ver, _, pos = _tlv(si_body, pos)
    sid_tag, sid_body, sid_start, pos = _tlv(si_body, pos)
    serial = None
    issuer_raw = b""
    if sid_tag == 0x30:  # IssuerAndSerialNumber
        _, issuer, _, nxt = _tlv(sid_body, 0)
        issuer_raw = sid_body[0:nxt]
        _, ser, _, _ = _tlv(sid_body, nxt)
        serial = _int(ser)
    dig_tag, dig_body, _, pos = _tlv(si_body, pos)
    dig_oid, _ = _alg(dig_body)
    signed_attrs = None
    signed_attrs_raw = b""
    attrs_start = pos
    tag, body, bstart, nxt = _tlv(si_body, pos)
    if tag == 0xA0:
        signed_attrs = body
        signed_attrs_raw = si_body[attrs_start:nxt]
        pos = nxt
        tag, body, bstart, nxt = _tlv(si_body, pos)
    sig_alg_tag, sig_alg_body, _, pos = (tag, body, bstart, nxt)
    sig_alg_oid, _ = _alg(sig_alg_body)
    _, sig_body, _, pos = _tlv(si_body, pos)
    signer = None
    for c in certs:
        try:
            info = _cert_info(c)
        except Exception:  # noqa: BLE001
            continue
        if serial is not None and info["serial"] == serial:
            signer = info
            signer["der"] = c
            break
    return {
        "digest_oid": dig_oid,
        "signature_oid": sig_alg_oid,
        "signature": sig_body,
        "signed_attrs": signed_attrs_raw,   # 含 [0] 标签的完整 TLV
        "signed_attrs_body": signed_attrs,  # 去掉标签/长度后的属性内容
        "cert": signer,
        "issuer_raw_len": len(issuer_raw),
    }


def _message_digest_attr(attrs_body: bytes) -> bytes | None:
    """signedAttrs 里 messageDigest（1.2.840.113549.1.9.4）的值。"""
    for _t, attr, *_ in _children(attrs_body, 0, len(attrs_body)):
        _, oid_body, _, nxt = _tlv(attr, 0)
        if _oid(oid_body) != "1.2.840.113549.1.9.4":
            continue
        _, vals, _, _ = _tlv(attr, nxt)   # SET OF
        _, val, _, _ = _tlv(vals, 0)
        return val
    return None


def verify_cms(der: bytes, content: bytes) -> dict:
    """校验 CMS 签名值。返回 {ok, reason, digest, signer, signature_oid}。"""
    try:
        sd = parse_signed_data(der)
    except Exception as err:  # noqa: BLE001
        return {"ok": None, "reason": f"CMS 结构解析失败：{err}"}
    if not sd["signers"]:
        return {"ok": None, "reason": "CMS 中没有 SignerInfo"}
    si = sd["signers"][0]
    name, label = _OID_DIGEST.get(si["digest_oid"], (None, si["digest_oid"]))
    if name is None:
        return {"ok": None, "reason": f"不支持的摘要算法 {si['digest_oid']}"}
    digest = _digest(name, content)
    if si["signed_attrs"]:
        md = _message_digest_attr(si["signed_attrs_body"] or b"")
        if md is None:
            return {"ok": False, "reason": "signedAttrs 缺少 messageDigest"}
        if md != digest:
            return {"ok": False, "reason": "signedAttrs.messageDigest 与文档摘要不一致"}
        # 验签对象是 SET OF signedAttrs：把 [0] 标签换成 SET(0x31)
        signed = b"\x31" + si["signed_attrs"][1:]
        signed_digest = _digest(name, signed)
    else:
        signed = content
        signed_digest = digest
    cert = si["cert"]
    if not cert:
        return {"ok": None, "reason": "CMS 中找不到签名者证书"}
    if cert.get("n") is None:
        return {"ok": None, "reason": f"暂不支持的公钥类型 {cert.get('key_oid')}"}
    ok, why = _rsa_verify(cert["n"], cert["e"], si["signature"], name, signed_digest)
    return {"ok": ok, "reason": why, "digest": name, "signer": cert,
            "signature_oid": si["signature_oid"]}
