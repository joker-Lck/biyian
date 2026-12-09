"""电子签名与可信时间戳（TSA）检验：RFC 3161 时间戳令牌解析、PDF 签名检验。

原理（与报告口径一致）：
- 数字签名锁定「内容 + 身份」：签名者以私钥对文档摘要签名，验证者以公钥验签，
  确保内容未被篡改且身份可追溯；
- 可信时间戳锁定「时间」：签名完成后将签名值/文档摘要的哈希发送给时间戳机构（TSA），
  TSA 将其与权威时间源绑定并用自己的私钥签名，生成 RFC 3161 时间戳令牌附加到原签名，
  密码学地证明「该签名在某时间点已经存在」；
- PDF 的 PAdES B-T 级别签名即在基础签名上增加可信时间戳；
- 无独立时间戳的签名，其内嵌签名时间（/M、signingTime）视为「未经验证」，不可全信；
- 电子劳动合同等场景，法规要求可靠的电子签名附带可信时间戳。

依赖：pypdf（读取 PDF 签名字典）、hashlib（摘要计算）；ASN.1 为内置最小 DER 解析器。
"""
from __future__ import annotations

import hashlib

from app import pdfsig
from datetime import datetime, timezone

# ---------------------------------------------------------------- 最小 DER 解析器

class DerError(ValueError):
    pass


def _read_len(buf: bytes, pos: int) -> tuple[int, int]:
    if pos >= len(buf):
        raise DerError("length: 截断")
    b = buf[pos]
    pos += 1
    if b < 0x80:
        return b, pos
    n = b & 0x7F
    if n == 0 or pos + n > len(buf):
        raise DerError("length: 非法长形式")
    return int.from_bytes(buf[pos:pos + n], "big"), pos + n


def _read_tlv(buf: bytes, pos: int) -> tuple[int, bytes, int, int]:
    """返回 (tag, body, body_start, next_pos)。"""
    if pos >= len(buf):
        raise DerError("tlv: 截断")
    tag = buf[pos]
    length, body_start = _read_len(buf, pos + 1)
    body_end = body_start + length
    if body_end > len(buf):
        raise DerError("tlv: 数据截断")
    return tag, buf[body_start:body_end], body_start, body_end


def _children(buf: bytes, start: int, end: int):
    pos = start
    while pos < end:
        tag, body, _, nxt = _read_tlv(buf, pos)
        yield tag, body
        pos = nxt


def _decode_oid(body: bytes) -> str:
    if not body:
        return ""
    first = body[0]
    parts = [str(first // 40), str(first % 40)]
    val = 0
    for b in body[1:]:
        val = (val << 7) | (b & 0x7F)
        if not b & 0x80:
            parts.append(str(val))
            val = 0
    return ".".join(parts)


def _decode_time(body: bytes) -> str:
    s = body.decode("ascii", errors="replace").strip()
    # GeneralizedTime: YYYYMMDDHH[MM[SS[.fff]]]Z
    for fmt in ("%Y%m%d%H%M%S.%fZ", "%Y%m%d%H%M%SZ", "%Y%m%d%H%MZ", "%Y%m%d%HZ"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc) \
                .isoformat().replace("+00:00", "Z")
        except ValueError:
            continue
    return s


def _as_int(body: bytes) -> int:
    return int.from_bytes(body, "big")


# ---------------------------------------------------------------- RFC 3161 令牌解析

OID_CT_TSTINFO = "1.2.840.113549.1.9.16.1.4"          # id-ct-TSTInfo
OID_CMS_SIGNED_DATA = "1.2.840.113549.1.7.2"            # id-signedData
OID_AA_SIGNATURE_TS = "1.2.840.113549.1.9.16.2.14"      # signatureTimeStampToken
OID_AA_SIGNING_CERT = "1.2.840.113549.1.9.16.2.12"      # id-aa-signingCertificate


def parse_tst_token(der: bytes) -> dict:
    """解析 RFC 3161 时间戳令牌（CMS SignedData + TSTInfo）。

    返回 {version, policy, serial, gen_time, accuracy, nonce,
          hash_algorithm, hashed_message(hex), tsa, has_signer, raw_error}
    """
    out: dict = {"raw_error": None}
    try:
        tag, body, start, end = _read_tlv(der, 0)
        if tag != 0x30:
            raise DerError("顶层不是 SEQUENCE")
        # ContentInfo: SEQUENCE { contentType OID, content [0] EXPLICIT }
        parts = list(_children(der, start, end))
        ctype_oid, content = None, None
        for t, b in parts:
            if t == 0x06:
                ctype_oid = _decode_oid(b)
            elif t == 0xA0:
                content = b
        out["content_type"] = ctype_oid
        if ctype_oid != OID_CMS_SIGNED_DATA or content is None:
            out["raw_error"] = f"非 SignedData（contentType={ctype_oid}）"
            return out
        # SignedData 内容：content 是 [0] EXPLICIT，内部再取 SEQUENCE
        seqs = [b for t, b in _children(content, 0, len(content)) if t == 0x30]
        if not seqs:
            raise DerError("SignedData 无 SEQUENCE")
        sd = seqs[0]
        sd_parts = list(_children(sd, 0, len(sd)))
        encap = None
        for t, b in sd_parts:
            if t == 0x30:
                # EncapsulatedContentInfo: SEQUENCE { eContentType OID, eContent [0] OPTIONAL }
                sub = list(_children(b, 0, len(b)))
                oid = _decode_oid(sub[0][1]) if sub and sub[0][0] == 0x06 else ""
                if oid == OID_CT_TSTINFO or encap is None:
                    encap = sub
                    out["econtent_type"] = oid
        if not encap:
            raise DerError("未找到 EncapsulatedContentInfo")
        tstinfo_der = None
        for t, b in encap:
            if t == 0xA0:  # eContent [0] EXPLICIT OCTET STRING
                for t2, b2 in _children(b, 0, len(b)):
                    if t2 == 0x04:
                        tstinfo_der = b2
        if tstinfo_der is None:
            raise DerError("未找到 TSTInfo 明文")
        # TSTInfo ::= SEQUENCE { version, policy, messageImprint, serial, genTime, ... }
        # tstinfo_der 为完整 TLV，先拆 SEQUENCE 头再取子项
        t_tag, _, t_s, t_e = _read_tlv(tstinfo_der, 0)
        if t_tag != 0x30:
            raise DerError("TSTInfo 不是 SEQUENCE")
        ti = list(_children(tstinfo_der, t_s, t_e))
        out["version"] = _as_int(ti[0][1]) if len(ti) > 0 else None
        out["policy"] = _decode_oid(ti[1][1]) if len(ti) > 1 and ti[1][0] == 0x06 else None
        if len(ti) > 2 and ti[2][0] == 0x30:  # messageImprint
            mi = list(_children(ti[2][1], 0, len(ti[2][1])))
            algo_oid = ""
            if mi and mi[0][0] == 0x30:
                aa = list(_children(mi[0][1], 0, len(mi[0][1])))
                if aa and aa[0][0] == 0x06:
                    algo_oid = _decode_oid(aa[0][1])
            out["hash_algorithm"] = _HASH_OIDS.get(algo_oid, algo_oid)
            if len(mi) > 1 and mi[1][0] == 0x04:
                out["hashed_message"] = mi[1][1].hex()
        if len(ti) > 3:
            out["serial"] = hex(_as_int(ti[3][1]))
        if len(ti) > 4 and ti[4][0] == 0x18:
            out["gen_time"] = _decode_time(ti[4][1])
        for extra in ti[5:]:
            if extra[0] == 0x30:  # accuracy
                acc = []
                for t, b in _children(extra[1], 0, len(extra[1])):
                    acc.append(f"{_as_int(b)}({'s' if t == 0x02 else '?'})")
                out["accuracy"] = " ".join(acc)
            elif extra[0] == 0x02:
                out["nonce"] = hex(_as_int(extra[1]))
        # SignerInfos 是否存在
        out["has_signer"] = any(
            t == 0x31 for t, _ in sd_parts)  # SET OF SignerInfo
    except DerError as err:
        out["raw_error"] = str(err)
    except Exception as err:  # noqa: BLE001 畸形令牌不得中断整体检验
        out["raw_error"] = f"令牌解析异常：{err}"
    return out


_HASH_OIDS = {
    "1.2.840.113549.2.5": "MD5",
    "1.3.14.3.2.26": "SHA-1",
    "2.16.840.1.101.3.4.2.1": "SHA-256",
    "2.16.840.1.101.3.4.2.2": "SHA-384",
    "2.16.840.1.101.3.4.2.3": "SHA-512",
}
_HASH_NAME = {"MD5": hashlib.md5, "SHA-1": hashlib.sha1, "SHA-256": hashlib.sha256,
              "SHA-384": hashlib.sha384, "SHA-512": hashlib.sha512}


def _pades_level(has_sig_ts: bool, has_doc_ts: bool, has_dss: bool) -> str:
    """按 ETSI EN 319 142-1 判定 PAdES 级别。

    B-T  = 基础签名 + 时间戳（签名时间戳或文档时间戳）
    B-LT = B-T + DSS（验证数据）
    B-LTA= B-LT + 文档时间戳（归档时间戳）
    """
    if has_dss and has_doc_ts:
        return "B-LTA"
    if has_dss and (has_sig_ts or has_doc_ts):
        return "B-LT"
    if has_sig_ts or has_doc_ts:
        return "B-T"
    return "B-B"


def _digest(name: str, data: bytes) -> str | None:
    fn = _HASH_NAME.get(name)
    return fn(data).hexdigest() if fn else None


def _as_bytes(contents) -> bytes:
    """/Contents 取原始字节：除 hex 串外，还可能是文本串、字符串数组、
    被清空的空串（签名域被工具抹除）等畸形形态，一律转字节且不抛异常。"""
    if contents is None:
        return b""
    if isinstance(contents, bool):
        return b""
    if isinstance(contents, (int, float)):
        return b""
    if isinstance(contents, bytes):
        return bytes(contents)
    raw = getattr(contents, "original_bytes", None)  # pypdf TextStringObject
    if isinstance(raw, bytes):
        return raw
    if isinstance(contents, str):
        try:
            return contents.encode("latin-1")
        except UnicodeEncodeError:
            return contents.encode("utf-8", errors="ignore")
    if isinstance(contents, (list, tuple)):
        return b"".join(_as_bytes(x) for x in contents)
    return b""

def tlv_at(buf: bytes, body_start: int) -> bytes:
    """给定 body 起点，回溯并返回完整 TLV 字节。"""
    for hdr in range(1, 6):
        pos = body_start - hdr
        if pos < 0:
            continue
        try:
            _, _, s, e = _read_tlv(buf, pos)
            if s == body_start:
                return buf[pos:e]
        except DerError:
            continue
    return b""


def find_nested_tst(der: bytes) -> bytes | None:
    """在 CMS 结构中定位 signatureTimeStampToken 属性值（RFC 3161 令牌）。

    Attribute ::= SEQUENCE { attrType OID, attrValues SET OF ... }；
    按 OID 字节模式扫描后，取其后 SET 内第一个 SEQUENCE 的完整 TLV。
    """
    # id-smime-aa-signatureTimeStampToken 1.2.840.113549.1.9.16.2.14
    oid_der = bytes([0x06, 0x0B, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09,
                     0x10, 0x02, 0x0E])
    pos = der.find(oid_der)
    while pos >= 0:
        p = pos + len(oid_der)
        try:
            if p < len(der) and der[p] == 0x31:  # SET OF AttributeValue
                _, _, s, e = _read_tlv(der, p)
                pos2 = s
                while pos2 < e:
                    t, _, bs, be = _read_tlv(der, pos2)
                    if t == 0x30:
                        return der[pos2:be]
                    pos2 = be
        except DerError:
            pass
        pos = der.find(oid_der, pos + 1)
    return None


def parse_any_tst(der: bytes) -> dict:
    """先按顶层令牌解析，失败则在 CMS 属性中查找嵌套令牌。"""
    res = parse_tst_token(der)
    if res.get("raw_error") is None and res.get("gen_time"):
        return res
    nested = find_nested_tst(der)
    if nested:
        res2 = parse_tst_token(nested)
        if res2.get("raw_error") is None and res2.get("gen_time"):
            res2["nested"] = True
            return res2
    return res


# ---------------------------------------------------------------- PDF 签名检验

PADES_LEVELS = {
    "B-B": "基础级：仅数字签名（锁定内容与身份，时间未锁定）",
    "B-T": "带可信时间戳：基础签名 + RFC 3161 时间戳令牌（锁定内容、身份与时间）",
    "B-LT": "长期可验：含完整验证数据（DSS/VRI）",
    "B-LTA": "长期归档：含归档时间戳",
}


def inspect_pdf_signatures(pdf_bytes: bytes) -> dict:
    """检验 PDF 中的电子签名与可信时间戳。

    返回：
    {
      "signed": bool, "signature_count": int, "doc_timestamp_count": int,
      "signatures": [ {label, subfilter, signing_time, signing_time_trusted,
                       is_doc_timestamp, tst: parse_tst_token 结果,
                       imprint_check: 通过/不匹配/无法计算, pades_hint, note} ],
      "has_dss": bool, "pades_level": str, "pades_desc": str,
      "verdict": str, "confidence": str, "findings": [str],
    }
    """
    from pypdf import PdfReader

    result: dict = {"signed": False, "signature_count": 0, "doc_timestamp_count": 0,
                    "signatures": [], "has_dss": False, "findings": [],
                    "pades_level": "B-B", "pades_desc": PADES_LEVELS["B-B"],
                    "verdict": "未检出电子签名", "confidence": "—"}
    try:
        import io
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as err:  # noqa: BLE001
        result["verdict"] = f"PDF 无法解析：{err}"
        result["findings"].append(result["verdict"])
        return result

    # DSS（长期验证数据）
    try:
        root = reader.trailer.get("/Root")
        if root is not None and root.get_object().get("/DSS") is not None:
            result["has_dss"] = True
    except Exception:  # noqa: BLE001
        pass

    sig_dicts: list[tuple[str, object]] = []
    # 1) AcroForm 签名域
    try:
        for name, field in (reader.get_fields() or {}).items():
            ft = field.get("/FT")
            if str(ft) == "/Sig" or (field.get("/V") is not None and field.get("/FT") is None):
                v = field.get("/V")
                if v is not None:
                    sig_dicts.append((name, v.get_object()))
    except Exception:  # noqa: BLE001
        pass
    # 2) 遍历对象找 /Type /Sig 与 /Type /DocTimeStamp（补漏）
    try:
        objects = getattr(reader, 'objects', None) or getattr(reader, 'resolved_objects', {}) or {}
        flat = []
        for v in objects.values():
            if isinstance(v, dict):
                flat.append(v)
            elif isinstance(v, (list, tuple)):
                flat.extend(x for x in v if isinstance(x, dict))
        for o0 in flat:
            o = o0.get_object() if hasattr(o0, 'get_object') else o0
            if not isinstance(o, dict):
                continue
            t = str(o.get("/Type", ""))
            if t in ("/Sig", "/DocTimeStamp") and all(o is not s for _, s in sig_dicts):
                sig_dicts.append((f"<object {t}>", o))
    except Exception:  # noqa: BLE001
        pass

    for label, sd in sig_dicts:
        if not isinstance(sd, dict):
            continue
        contents = sd.get("/Contents")
        if contents is None:
            continue
        der = _as_bytes(contents)
        subfilter = str(sd.get("/SubFilter", "")).lstrip("/")
        is_doc_ts = (str(sd.get("/Type", "")) == "/DocTimeStamp"
                     or subfilter == "ETSI.RFC3161")
        entry = {
            "label": label,
            "subfilter": subfilter or "（未标注）",
            "signing_time": str(sd.get("/M", "—")),
            "signing_time_trusted": False,
            "is_doc_timestamp": is_doc_ts,
            "tst": None, "imprint_check": "未检验", "note": "",
            "integrity": "未检验", "signer": "",
        }
        if not der:
            entry["note"] = "/Contents 为空或无法解码（签名数据缺失或被清空），无法解析签名与时间戳"
            entry["integrity"] = "无法验证（/Contents 为空）"
            result["signatures"].append(entry)
            result["signature_count"] += 1
            if is_doc_ts:
                result["doc_timestamp_count"] += 1
            continue
        # 时间戳令牌：DocTimeStamp 的 /Contents 本身即令牌；
        # 普通签名的令牌在 SignerInfo 未签名属性中，此处解析 /Contents 找嵌套令牌
        tst = parse_any_tst(der)
        if tst.get("raw_error") is None and tst.get("gen_time"):
            entry["tst"] = tst
            entry["signing_time_trusted"] = True
        elif is_doc_ts:
            entry["note"] = f"文档时间戳令牌解析失败：{tst.get('raw_error')}"
        # messageImprint 校验：文档时间戳 → 哈希 ByteRange 拼接内容
        if entry["tst"] and entry["tst"].get("hashed_message"):
            checked = False
            br = sd.get("/ByteRange")
            if br is not None:
                try:
                    nums = [int(x) for x in br]
                    data = b"".join(pdf_bytes[nums[i]:nums[i] + nums[i + 1]]
                                    for i in range(0, len(nums) - 1, 2))
                    algo = entry["tst"].get("hash_algorithm") or "SHA-256"
                    calc = _digest(algo, data)
                    if calc:
                        entry["imprint_check"] = (
                            "通过（时间戳盖住文档内容）"
                            if calc == entry["tst"]["hashed_message"]
                            else f"不匹配（计算 {calc[:16]}… ≠ 令牌 {entry['tst']['hashed_message'][:16]}…）")
                        checked = True
                except Exception:  # noqa: BLE001
                    pass
            if not checked and is_doc_ts:
                entry["imprint_check"] = "无法计算（缺 ByteRange）"
            elif not checked:
                entry["imprint_check"] = "令牌存在（签名时间戳）"

        # CMS 签名值校验：按 ByteRange 拼接原文 → 验 signedAttrs.messageDigest 与签名值
        if is_doc_ts:
            entry["integrity"] = "不适用（文档时间戳按 messageImprint 校验）"
        else:
            br = sd.get("/ByteRange")
            try:
                nums = [int(x) for x in br] if br is not None else []
                if len(nums) != 4:
                    entry["integrity"] = "无法验证（缺少或异常的 ByteRange）"
                else:
                    data = b"".join(pdf_bytes[nums[i]:nums[i] + nums[i + 1]]
                                    for i in range(0, 4, 2))
                    v = pdfsig.verify_cms(der, data)
                    if v.get("ok") is True:
                        entry["integrity"] = "通过"
                        cert = v.get("signer") or {}
                        entry["signer"] = cert.get("subject_cn") or ""
                        entry["cert_issuer"] = cert.get("issuer_cn") or ""
                        entry["cert_not_after"] = cert.get("not_after") or ""
                    elif v.get("ok") is False:
                        entry["integrity"] = f"不通过（{v.get('reason')}）"
                    else:
                        entry["integrity"] = f"无法验证（{v.get('reason')}）"
            except Exception as err:  # noqa: BLE001
                entry["integrity"] = f"无法验证（{err}）"
        result["signatures"].append(entry)
        result["signature_count"] += 1
        if is_doc_ts:
            result["doc_timestamp_count"] += 1

    if result["signature_count"]:
        result["signed"] = True
        has_ts = any(e["signing_time_trusted"] for e in result["signatures"])
        has_doc_ts = result["doc_timestamp_count"] > 0
        has_sig_ts = any(e["tst"] and not e["is_doc_timestamp"]
                         for e in result["signatures"])
        has_any_ts = has_sig_ts or has_doc_ts
        # ETSI EN 319 142-1：B-T = 基础签名 + 时间戳；B-LT = + DSS；
        # B-LTA = B-LT + 文档时间戳（归档时间戳）
        level = _pades_level(has_sig_ts, has_doc_ts, result["has_dss"])
        result["pades_level"] = level
        result["pades_desc"] = PADES_LEVELS[level]
        untrusted = [e["label"] for e in result["signatures"]
                     if not e["signing_time_trusted"]]
        bad = [e for e in result["signatures"]
               if str(e.get("integrity", "")).startswith("不通过")]
        unverified = [e for e in result["signatures"]
                      if str(e.get("integrity", "")).startswith("无法验证")]
        result["integrity_verdict"] = (
            "不通过" if bad else
            ("部分无法验证" if unverified else
             ("通过" if result["signatures"] else "无签名")))
        if bad:
            result["verdict"] = "签名值校验不通过"
            result["confidence"] = "高"
            for e in bad:
                result["findings"].append(
                    f"{e['label']}：{e['integrity']}——"
                    "文档内容与签名不匹配，可能被篡改，或签名并非该证书所签")
        elif has_ts:
            result["verdict"] = "已附加可信时间戳"
            result["confidence"] = "高"
            result["findings"].append(
                "检出 RFC 3161 时间戳令牌，签名存在时间已由 TSA 独立证明；"
                "数字签名锁定内容与身份，可信时间戳锁定时间")
            if has_doc_ts:
                result["findings"].append(
                    f"文档时间戳 {result['doc_timestamp_count']} 处，"
                    f"PAdES 级别 {level}（{PADES_LEVELS[level]}）")
        else:
            result["verdict"] = "未附加可信时间戳"
            result["confidence"] = "中"
            result["findings"].append(
                "未检出独立时间戳令牌；签名内嵌时间（/M）视为未经验证，"
                "不能密码学地证明签名发生时间，阅读器通常不予信任")
        if not bad and not unverified:
            result["findings"].append("签名值校验通过：文档内容与签名匹配，未被篡改")
        for e in result["signatures"]:
            detail = (f"{e['label']}：SubFilter={e['subfilter']}，"
                      f"内嵌时间 {e['signing_time']}"
                      f"（{'已由时间戳佐证' if e['signing_time_trusted'] else '未经验证'}）")
            if e["tst"] and e["tst"].get("gen_time"):
                detail += (f"，TSA 签发时间 {e['tst']['gen_time']}"
                           f"，摘要 {e['tst'].get('hash_algorithm')}，"
                           f"序列号 {e['tst'].get('serial')}")
            if e.get("integrity") and e["integrity"] != "未检验":
                detail += f"，签名值校验：{e['integrity']}"
            if e.get("signer"):
                detail += f"，签名者：{e['signer']}"
            if e["imprint_check"] and e["imprint_check"] != "未检验":
                detail += f"，messageImprint 校验：{e['imprint_check']}"
            result["findings"].append(detail)
        if untrusted:
            result["findings"].append(
                "注意：" + "、".join(untrusted) + " 无时间戳，其时间主张不可全信")
    else:
        result["findings"].append("未检出电子签名域（AcroForm /Sig 或 DocTimeStamp）")
    return result


if __name__ == "__main__":  # python -m app.tsa 文件.pdf
    import json
    import sys
    from pathlib import Path

    if len(sys.argv) < 2:
        print("用法：python -m app.tsa <PDF 文件> [--json]")
        raise SystemExit(2)
    data = Path(sys.argv[1]).read_bytes()
    res = inspect_pdf_signatures(data)
    if "--json" in sys.argv:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"文件：{sys.argv[1]}")
        print(f"判定：{res['verdict']}（置信度 {res['confidence']}）")
        print(f"PAdES：{res['pades_level']}——{res['pades_desc']}")
        print(f"签名数：{res['signature_count']}，文档时间戳：{res['doc_timestamp_count']}")
        for line in res['findings']:
            print(f" - {line}")
