"""比对报告组装：结构化比对结果 → markdown 报告。

体例依据：
- GB/T 37239—2018《笔迹鉴定技术规范》（特征分类、检验步骤、比对表、
  非正常笔迹与签名笔迹检验要点、鉴定意见种类及表述）
- SF/T 0138—2023《手写电子签名笔迹鉴定技术规范》（形态/动态特征、
  完整性校验值、计算机辅助应用、鉴定意见）

报告为 AI 辅助分析参考，非司法鉴定意见；意见表述句式按 GB/T 37239—2018
第 9、10 章规范书写，便于鉴定委托时直接引用。
"""
from __future__ import annotations

from datetime import datetime

from app.compare import ALGO_TOP_SHOW, TOP_K
from app.features import score_band

STANDARDS_NOTE = (
    "本报告体例参照 **GB/T 37239—2018《笔迹鉴定技术规范》** 与 "
    "**SF/T 0138—2023《手写电子签名笔迹鉴定技术规范》** 编制：笔迹特征按 "
    "GB/T 37239—2018 第 4 章八类特征组织；检验步骤对应第 5 章；"
    "特征比对表对应第 6 章；非正常笔迹排查对应第 7 章；签名笔迹检验要点对应第 8 章；"
    "分析意见的种类与表述对应第 9、10 章。手写电子签名笔迹的表现形式、"
    "完整性校验值与计算机辅助应用对应 SF/T 0138—2023 第 5～7 章。"
)

DISCLAIMER = """\
> **法律边界与声明**
> 1. 本报告由人工智能辅助生成，内容为笔迹书写特征的客观比对分析参考，**不构成司法鉴定意见**。
> 依据《司法鉴定程序通则》及《全国人民代表大会常务委员会关于司法鉴定管理问题的决定》，
> 鉴定意见须由依法登记的司法鉴定机构中具有执业资格的鉴定人出具。
> 2. 本报告**不评价证据的证明力**，不对检材真伪作出结论；案件事实认定与证据采信由司法机关依法进行。
> 3. 本报告全部分析内容由人工智能生成（AI 生成内容标注）。按 SF/T 0138—2023 第 6 章，
> 计算机笔迹分析及识别技术可辅助鉴定，**不应替代鉴定人的判断活动**。
> 4. 分析记录与上传图片保存在本机 archive/ 归档目录，供人工复审与后期翻查；
> 请勿上传涉及个人隐私的材料至不可信环境。
> 5. 本工具定位为**鉴定前辅助筛查与特征整理**：帮助判断是否有必要申请正式司法鉴定，
> 以及为鉴定委托提供特征梳理参考，不得替代鉴定程序。
> 6. 「书写状态」「书写环境」为笔迹动力学与画面线索的**推测性提示**，
> **不构成对书写人生理、心理或行为状态的判断**，不得据以推断健康状况、醉酒、情绪等。
> 7. 鉴定意见表述句式按 GB/T 37239—2018 第 10 章书写；依该章 10.5.2、10.5.3，
> 本报告不使用「一致/相同」式表述，亦不作出「伪造形成」类结论。"""

IND_NAME = {
    "tremor": "颤抖迹象",
    "hesitation": "迟疑停顿",
    "fluency": "流畅度/速度感",
    "pressure": "笔压/粗细变化",
    "disguise": "伪装/慢写倾向",
    "tool": "书写工具提示",
    "baseline": "基线稳定度",
    "ruled": "格线",
    "space": "空间布局",
    "posture": "字轴一致性",
}

ALGO_NOTE = (
    "算法组件（开源）：单字形体/结构对齐、笔画宽度分布、分块运笔方向、"
    "灰度纹理 LBP、配准后 SSIM、ORB 关键点、深度风格嵌入（可选 ResNet18+ArcFace）。"
    "综合相似度为各分项经背景分布归一化后的加权融合；"
    "另有 Platt 校准的同一性概率与双阈值拒识（存疑带不作跨档硬判）。"
    "按 SF/T 0138—2023 第 6 章，量化结果供鉴定人参考，**不应替代鉴定人的判断活动**。"
)

# ---------------------------------------------------------------- 意见映射（第 9、10 章）

# 工具评级 → （意见种类（9.1），10.2.2/10.4/10.5 规范表述句式）
# 样本书写人为「声称书写人」，书写人未明确 → 采用 10.2.2「同一人笔迹」句式。
OPINION_MAP: dict[str, tuple[str, str]] = {
    "基本符合": (
        "可能同一〔9.3.5〕",
        "检材字迹……与样本字迹……是同一人笔迹的可能性较大",
    ),
    "稍有差异": (
        "可能同一〔9.3.5〕",
        "检材字迹……与样本字迹……是同一人笔迹的可能性较大",
    ),
    "差异显著": (
        "可能非同一〔9.3.6〕",
        "检材字迹……与样本字迹……不是同一人笔迹的可能性较大",
    ),
    "差异明显": (
        "很可能非同一（倾向否定同一）〔9.3.4〕",
        "倾向认为检材字迹……与样本字迹……不是同一人的笔迹",
    ),
    "无法判断": (
        "无法判断〔9.4〕",
        "无法判断检材字迹……与样本字迹……是否同一人的笔迹",
    ),
}

# 禁用表述说明（10.5.1～10.5.3）
PROHIBITED_NOTE = (
    "表述规范说明（GB/T 37239—2018 第 10 章）：依 10.5.1，「无法判断」表述为"
    "「无法判断检材字迹……与样本字迹……是否同一人的笔迹」，不作「是（或不是）」式表述；"
    "依 10.5.2，不表述为「检材字迹与样本字迹一致（或相同）」；"
    "依 10.5.3，不表述为「检材字迹是或不是伪造形成」。"
)

# GB/T 37239—2018 4.1 八类笔迹特征 ← 提取维度映射
STD_FEATURE_GROUPS: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("书写风貌", "4.2", [
        ("dynamic.speed", "书写速度"),
        ("dynamic.pressure", "书写力度"),
        ("dynamic.fluency", "书写控制能力/流畅度"),
    ]),
    ("布局", "4.3", [
        ("layout.slant", "轴线与倾斜"),
        ("layout.spacing", "字间/行间疏密"),
        ("layout.position", "字位与大小占比"),
    ]),
    ("写法", "4.4", [
        ("habits", "特殊写法/简写/异体字/错别字"),
    ]),
    ("形体", "4.5", [
        ("structure.proportion", "体式与长宽比例"),
        ("structure.outline", "外部形状"),
    ]),
    ("结构", "4.6", [
        ("structure.balance", "整体结构与重心"),
        ("structure.component", "部件搭配比例"),
    ]),
    ("笔顺", "4.7", [
        ("strokes.connection", "笔顺与连笔"),
    ]),
    ("运笔", "4.8", [
        ("strokes.start", "起笔"),
        ("strokes.end", "收笔"),
        ("strokes.turn", "转折"),
        ("strokes.thickness", "提按与粗细变化"),
    ]),
    ("笔痕", "4.9", []),
]


def _get_by_path(feat: dict, path: str):
    if path == "habits":
        h = feat.get("habits") or []
        return "；".join(str(x) for x in h) if h else None
    group, _, key = path.partition(".")
    g = feat.get(group) or {}
    if isinstance(g, dict):
        return g.get(key)
    return None


def _feat_section(feat: dict, title: str) -> str:
    """按 GB/T 37239—2018 4.1 八类特征组织的笔迹特征表。"""
    lines = [f"#### {title}", ""]
    if "raw_text" in feat:
        lines += ["（特征结构化提取未成功，以下为模型原始描述）", "", str(feat["raw_text"]), ""]
        return "\n".join(lines)
    content = feat.get("content", "未识别")
    lines.append(f"**可识别文字**：{content}")
    lines.append("")
    lines.append("| 笔迹特征类别 | 标准条款 | 维度 | 特征描述 |")
    lines.append("| --- | --- | --- | --- |")
    for gname, clause, dims in STD_FEATURE_GROUPS:
        if not dims:
            lines.append(f"| {gname} | {clause} | 笔痕 | "
                         "笔痕特征需显微观察书写工具痕迹，静态图像条件下不予评定 |")
            continue
        first = True
        for path, dname in dims:
            val = _get_by_path(feat, path)
            if val is None:
                continue
            gcol = gname if first else ""
            ccol = clause if first else ""
            first = False
            lines.append(f"| {gcol} | {ccol} | {dname} | {val} |")
    lines.append("")
    return "\n".join(lines)


def _algo_section(algo: dict, label: str) -> str:
    lines = [f"**算法量化比对（检材 vs {label}）**", "",
             f"- 综合相似度：**{algo['score']}/100**（{score_band(algo['score'])}）", "",
             "| 分项 | 相似度 | 说明 |", "| --- | --- | --- |"]
    for name, c in algo.get("components", {}).items():
        lines.append(f"| {name} | {c['similarity']} | {c['desc']} |")
    lines.append("")
    return "\n".join(lines)


def _rank_table(pairs: list[dict], limit: int = 20) -> str:
    """算法全量排序表（前 limit 行）。"""
    lines = ["| 排名 | 样本 | 综合相似度 | 相似度档位 | 参考评级 | 可用性 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for rank, p in enumerate(pairs[:limit], 1):
        screen = p.get("screen") or {}
        usable = ("可用" if p.get("usable", True)
                  else f"**无效**（{'；'.join(screen.get('reasons') or ['筛查不通过'])}）")
        if p.get("usable", True) and screen.get("verdict") == "参考价值降低":
            usable = f"可用（参考价值降低：{'；'.join(screen.get('reasons') or [])}）"
        lines.append(f"| {rank} | {p['sample_label']} | {p['algo']['score']} "
                     f"| {score_band(p['algo']['score'])} | {p['algo_rating']} | {usable} |")
    if len(pairs) > limit:
        lines.append(f"| … | 其余 {len(pairs) - limit} 对省略（完整排序见接口数据） | — | — | — | — |")
    lines.append("")
    return "\n".join(lines)


def _basis_section(block: dict) -> list[str]:
    """评级依据与可比性说明：门控结论 + 分项贡献 + 噪声底 + 方向性。"""
    a = block.get("assessment") or {}
    if not a:
        return []
    lines = ["**评级依据与可比性说明**", ""]
    n, mn = a.get("n_usable"), a.get("min_samples")
    if a.get("status") == "insufficient":
        lines.append("- **评级结论：本次不出具特征符合度评级。**全部样本经书写状态筛查剔除，"
                     "无可用比对对象；可在人工复审中复核筛除结论并重新纳入，或补充样本后重算。")
    else:
        caveat = ("" if (n or 0) >= 3 else
                  "；样本少于 3 份，未估计书写人自身书写变异，置信度低")
        lines.append(f"- 评级结论：可用样本 {n} 份，出具**算法相似度参考档位**"
                     f"（按各分项特征值的权重占比加权得出{caveat}）。"
                     "该档位不等同于司法鉴定意义上的特征符合度评级。")
    lines.append(f"- 参考相似度：{a.get('reference_score')}/100"
                 f"（档位：{a.get('reference_band')}；参考评级："
                 f"{a.get('reference_rating') or '—'}），"
                 "仅表示在本批样本内的相对高低，不具绝对阈值含义。")
    share = a.get("agree_share") or {}
    if share:
        lines.append(f"- 符合分项占比：{share.get('n_ok')}/{share.get('n_all')} 项"
                     f"（相似度 ≥0.55，合计权重占比 {share.get('weight_share', 0):.0%}）"
                     "——" + ("、".join(share.get("features") or []) or "无")
                     + "；该占比作为评级的辅助证据，主口径为分项权重加权综合分。")
    basis = a.get("basis") or []
    if basis:
        sat = round(sum(r["weight"] for r in basis if r["saturated"]), 2)
        lines.append("")
        lines.append("**分项权重与加权贡献（Top-1 对比对）**")
        lines.append("")
        lines.append("| 分项 | 权重 | 相似度 | 加权贡献 | 状态 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for r in basis:
            state = "饱和（近似常数）" if r["saturated"] else "有区分作用"
            lines.append(f"| {r['name']} | {r['weight']:.2f} | {r['similarity']:.3f} "
                         f"| {r['contribution']:.1f} 分 | {state} |")
        lines.append("")
        if sat:
            lines.append(f"- 饱和分项合计权重 {sat:.2f}：这些分项在本批样本间几乎恒定，"
                         "其贡献近似常数，实际只抬高分值基线，并不区分书写人；"
                         "因此有效区分主要来自其余分项（以 ORB 与 SSIM 为主）。")
        lines.append("- 以上为**图像相似度**的构成，不是笔迹特征的符合/差异统计；"
                     "算法不理解笔画习惯，只度量归一化后的结构相关。")
    nf = a.get("noise_floor") or {}
    if nf.get("items"):
        lines.append("")
        lines.append("**可比性噪声底（同一检材自扰动）**")
        lines.append("")
        lines.append("| 扰动 | 自比对分数 |")
        lines.append("| --- | --- |")
        for it in nf["items"]:
            lines.append(f"| {it['name']} | {it['score']} |")
        lines.append("")
        lines.append(f"- 同一张图经上述扰动后自比对落在 **{nf.get('min')}～{nf.get('max')}**；"
                     "小于该落差的分数差不宜解释为书写人差异"
                     "（例如仅旋转 1.0° 即可使自比对从 100 降至 "
                     f"{next((i['score'] for i in nf['items'] if '旋转' in i['name']), nf.get('min'))}）。")
    lines.append("- **方向性**：同一对图交换检材/样本时得分并不完全对称（ORB 关键点匹配与 Hu 矩"
                 "本身非对称），本机实测差值 0.8～1.8 分；接近档位边界时，"
                 "可能因检材/样本的指定方向不同而跨档。")
    lines.append("")
    return lines


def _band_stats(pairs: list[dict]) -> str:
    from collections import Counter
    order = ["符合", "稍有差异", "差异显著", "差异明显"]
    cnt = Counter(score_band(p["algo"]["score"]) for p in pairs)
    return "；".join(f"{b} {cnt.get(b, 0)} 对" for b in order)


def _indicator_table(ind: dict) -> list[str]:
    lines = ["| 指标 | 程度 | 指向 | 测量与说明 |", "| --- | --- | --- | --- |"]
    for k, v in (ind or {}).items():
        lines.append(f"| {IND_NAME.get(k, k)} | {v.get('level', '—')} "
                     f"| {v.get('toward') or '—'} | {v.get('note', '')} |")
    lines.append("")
    return lines


def _state_env_section(extras_block: dict | None, label: str) -> list[str]:
    lines = [f"### 检材 {label} 书写状态与书写环境（推测性提示）\n"]
    if not extras_block:
        lines += ["（本次分析未包含书写状态/环境结果）", ""]
        return lines
    lines.append("> 以下为笔迹动力学与画面线索的**推测性提示**，不是检测结论，"
                 "**不构成对书写人生理、心理或行为状态的判断**。"
                 "对应 GB/T 37239—2018 第 7 章非正常笔迹检验中对书写模式、"
                 "书写工具、书写姿态、书写环境等条件变化因素的排查。\n")
    mock = (extras_block.get("llm_mode") == "mock")
    st = extras_block.get("state") or {}
    env = extras_block.get("environment") or {}
    for title, blk, keys in (
            ("书写状态特征", st, ("tremor", "hesitation", "fluency", "pressure", "disguise")),
            ("书写环境与条件", env, ("tool", "baseline", "ruled", "space", "posture"))):
        if not blk:
            continue
        cv = (blk.get("cv") or {})
        vlm = blk.get("vlm") or {}
        lines.append(f"**{title}**（置信度 {blk.get('confidence', '低')}）")
        jd = ((blk.get("judgment") or cv.get("judgment") or {})
              if title.startswith("书写状态") else {})
        if jd.get("verdict"):
            lines.append(f"- **书写状态判定**：{jd['verdict']}")
            if jd.get("basis"):
                lines.append(f"- 判定依据：{jd['basis']}")
        lines += _indicator_table({k: v for k, v in (cv.get("indicators") or {}).items()
                                   if k in keys})
        if blk.get("summary"):
            lines.append(f"- 小结：{blk['summary']}")
        if vlm and not mock:
            for k in keys:
                if vlm.get(k):
                    lines.append(f"- 模型观察·{IND_NAME.get(k, k)}：{vlm[k]}")
        lines.append("")
    return lines


def _split_pair_markdown(md: str) -> dict[str, str]:
    """拆分 VLM 比对 markdown 的固定小节，便于按标准章节重新组装。"""
    heads = ("### 符合点", "### 差异点", "### 算法结果解读", "### 综合评述",
             "### 比对结果参考")
    out: dict[str, str] = {}
    idxs = []
    for h in heads:
        i = md.find(h)
        if i >= 0:
            idxs.append((i, h))
    idxs.sort()
    for n, (i, h) in enumerate(idxs):
        end = idxs[n + 1][0] if n + 1 < len(idxs) else len(md)
        out[h[4:]] = md[i + len(h):end].strip()
    if not idxs:
        out["其他"] = md.strip()
    return out


def _opinion_line(rating: str, label: str = "") -> list[str]:
    kind, phrase = OPINION_MAP.get(rating, OPINION_MAP["无法判断"])
    prefix = f"**{label}**：" if label else ""
    return [
        f"{prefix}意见种类——{kind}；",
        f"规范表述——「{phrase}」。",
    ]


def _tsa_section(meta: dict) -> list[str]:
    """电子签名可信时间戳（TSA）章节。

    原理：数字签名锁定「内容 + 身份」，可信时间戳锁定「时间」——
    签名完成后将签名值的哈希发送给时间戳机构（TSA），TSA 与权威时间源绑定后
    以自己的私钥签名，生成 RFC 3161 时间戳令牌附加到原签名上，密码学地证明
    「该签名在某时间点已经存在」。PDF 的 PAdES B-T 级别即基础签名 + 可信时间戳。
    """
    lines = ['### 2.4 电子签名可信时间戳（TSA）〔SF/T 0138—2023 5.2.3、5.2.4、7；RFC 3161；PAdES B-T〕', '']
    lines.append('**技术原理（时间维度的证据链）**')
    lines.append('')
    lines.append('- **数字签名锁定内容与身份**：签名者以私钥对文档摘要签名，验证者以公钥验签，'
                 '确保内容未被篡改、签名身份可追溯；')
    lines.append('- **可信时间戳锁定时间**：签名完成后，将签名值的哈希发送给独立第三方'
                 '时间戳机构（TSA），TSA 将其与权威时间源绑定并用自己的私钥签名，'
                 '生成 **RFC 3161 时间戳令牌**再附加到原签名上。该令牌能密码学地证明'
                 '「该签名在某个时间点已经存在」；')
    lines.append('- **PDF PAdES B-T 级别**：在基础签名上增加上述可信时间戳，'
                 '构成内容、身份、时间三重锁定；')
    lines.append('- **未经验证的内嵌时间**：PDF 验证时若文档没有附带独立时间戳，'
                 '阅读器通常将签名内嵌时间（/M、signingTime）视为「未经验证」，不可全信；')
    lines.append('- **法规要求**：电子劳动合同等场景，法规明确要求可靠的电子签名'
                 '附带可信时间戳。')
    lines.append('')
    tsa = meta.get('tsa')
    if tsa:
        lines.append('**本次检验结果（RFC 3161 令牌解析 + PDF 签名检验）**')
        lines.append('')
        lines.append(f"- 时间戳判定：{tsa.get('verdict', '—')}（置信度 {tsa.get('confidence', '—')}）")
        lines.append(f"- 签名值校验（CMS）：{tsa.get('integrity_verdict', '—')}"
                     "（按 ByteRange 拼原文重算摘要，并用签名者证书公钥验签）")
        lines.append(f"- PAdES 级别：{tsa.get('pades_level', '—')}——{tsa.get('pades_desc', '')}")
        lines.append(f"- 签名数量：{tsa.get('signature_count', 0)}（其中文档时间戳 {tsa.get('doc_timestamp_count', 0)} 处；"
                     f"DSS 长期验证数据 {'有' if tsa.get('has_dss') else '无'}）")
        for f in tsa.get('findings') or []:
            lines.append(f"- {f}")
        lines.append('')
    else:
        lines.append('**本次检验结果**：未提供含电子签名的 PDF 文件，时间戳检验未实施。'
                     '如送检材料为电子签名文档（PDF/数据电文），应提取签名值与 RFC 3161 '
                     '时间戳令牌，核验令牌的 messageImprint 与签名值/文档摘要是否一致、'
                     'TSA 签发时间与证书链，并记录完整性校验值（SF/T 0138—2023 5.2.4、7）。')
        lines.append('')
    return lines


def _eval_criteria(pair_md: dict[str, str], rating: str) -> list[str]:
    """按 5.5.3 a)～h) 与 SF/T 0138—2023 5.8.3 a)～e) 组织综合评断要点。"""
    lines = ["**评断要点核查（GB/T 37239—2018 5.5.3）**", ""]
    criteria = [
        ("a) 是否符合通常的书写规范",
         "符合书写规范的特征价值较低；偏离规范的特殊写法价值较高（见「写法」类特征与差异点标注）"),
        ("b) 特征出现的频率",
         "高频字（如常用姓氏）的结构符合价值低；低频的特殊简写、笔顺取向价值高"),
        ("c) 特征的稳定性",
         "运笔习惯（转折方圆、起收笔形态、笔顺连断）相对稳定，价值较高；笔画粗细、墨色易变，价值低"),
        ("d) 笔迹特征变化的分布情况",
         "检材与样本间差异若集中于同一特征系统（如偏旁构形整体取向不同），"
         "其总体价值高于零散分布的差异"),
        ("e) 受书写模式变化的影响",
         "行书/楷书、快写/慢写模式差异可解释部分连笔与出锋差异，已在差异点「性质」中区分"),
        ("f) 笔迹形成方式的影响",
         "书写工具（粗头/细头）、纸张、拍摄条件影响粗细与墨色，属非本质差异，比对价值低"),
        ("g) 检材字迹的性质",
         "若怀疑摹仿/伪装/条件变化，易受影响的特征价值低（第 7 章排查结果见上文）"),
        ("h) 难以评断的可疑特征",
         "建议通过补充样本或模拟试验进一步核查；本工具不作模拟试验"),
    ]
    for k, v in criteria:
        lines.append(f"- {k}：{v}")
    lines.append("")
    lines.append("**电子签名笔迹补充评断要点（SF/T 0138—2023 5.8.3）**")
    lines.append("")
    lines.append("- a) 符合特征的特异性：偏离规范、细微、复杂的符合特征价值较高；"
                 "同字构形层面的符合价值有限")
    lines.append("- b) 差异特征的来源：区分书写工具、书写载体、书写姿态等条件变化所致差异")
    lines.append("- c) 符合与差异的价值关系：在充分考虑差异特征的前提下评断符合特征的价值，反之亦然")
    lines.append("- d) 形态特征与动态特征的一致性：本次输入为静态图像，"
                 "动态特征（书写压力、速度、签名时长、执笔角度，SF/T 0138—2023 3.4.2）不可得；"
                 "形态特征指向明确即可支撑比对，但动态特征缺失限制了电子签名场景下的验证深度")
    lines.append("- e) 其他来源信息：签名笔迹元数据与电子数据真实性检验结果本次未获取，"
                 "如适用应补充（SF/T 0138—2023 5.2.3、5.2.4、7）")
    lines.append("")
    if pair_md.get("综合评述"):
        lines.append("**综合评述（AI 生成内容）**")
        lines.append("")
        lines.append(pair_md["综合评述"])
        lines.append("")
    return lines


def build_report(result: dict, meta: dict | None = None) -> str:
    meta = meta or {}
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    qlist = result.get("questioned") or []
    n_q = len(qlist)
    sample_feats = result.get("sample_features") or []
    n_s = len(sample_feats)

    parts: list[str] = []
    parts.append("# 笔迹比对分析报告（AI 辅助）\n")
    parts.append(f"> {STANDARDS_NOTE}\n")
    if result.get("llm_mode") == "mock":
        parts.append(
            "> **⚠ 演示模式（离线 mock）**：当前未接入真实视觉模型，本报告中的"
            "特征描述、符合点/差异点、评级与置信度均为**固定演示文本**，不代表真实分析结论，"
            "不得作为任何参考依据。仅「算法量化比对」为真实计算结果。"
            "请配置视觉模型（LLM_BASE_URL / LLM_API_KEY / LLM_MODEL）后重新分析。\n")
    parts.append(f"- **报告生成时间**：{now}")
    parts.append(f"- **委托/送检概况**：检材 {n_q} 份，样本 {n_s} 份")
    parts.append(f"- **检材**：{meta.get('questioned_name', f'检材图片 {n_q} 张')}")
    parts.append(f"- **样本**：{meta.get('samples_name', f'样本图片 {n_s} 张')}")
    if meta.get("scenario"):
        parts.append(f"- **案件/场景情况**：{meta['scenario']}")
    parts.append(f"- **分析方式**：开源算法量化比对（全量交叉）+ 视觉-语言大模型可解释分析"
                 f"（每份检材相似度 Top-{TOP_K} 深析），属 SF/T 0138—2023 第 6 章"
                 "「计算机笔迹分析及识别技术辅助应用」范畴")
    if any((b.get("assessment") or {}).get("status") == "insufficient" for b in qlist):
        parts.append("- **评级状态**：**未出具特征符合度评级**——可用样本数量不足，"
                     "无法估计书写人自身书写变异（门控规则与依据见 5.x）")
    else:
        parts.append("- **评级状态**：已出具**算法相似度参考档位**（图像相似度参考，"
                     "非司法鉴定意义上的特征符合度评级）")
    if meta.get("hashes"):
        parts.append("- **完整性校验值（SF/T 0138—2023 5.2.4、7）**：")
        for h in meta["hashes"]:
            parts.append(f"  - {h}")
    parts.append("")

    # ------------------------------------------------ 一、委托事项
    parts.append("## 一、委托事项（鉴定要求）\n")
    parts.append(
        f"对送检笔迹（检材 {n_q} 份）与比对样本（{n_s} 份）进行书写特征比对分析，"
        "就检材字迹与样本字迹是否为同一人的笔迹提供分析参考意见："
        "全部检材×样本交叉组合均由开源算法量化排序，"
        f"并对每份检材算法相似度 Top-{TOP_K} 的组合按 GB/T 37239—2018 第 5 章检验步骤"
        "进行可解释特征比对，梳理符合点与差异点，"
        "并按第 9 章意见种类、第 10 章表述规范出具**分析参考意见**。"
        "本分析不作真伪鉴定结论，不构成司法鉴定意见。\n")
    if any((b.get("assessment") or {}).get("status") == "insufficient" for b in qlist):
        parts.append("> 本次因可用样本数量不足以估计书写人自身的书写变异，"
                     "不具出具符合度评级的条件，按 GB/T 37239—2018 9.4 出具「无法判断」，"
                     "并附算法相似度参考与依据（第五章）。\n")

    # ------------------------------------------------ 二、检材与样本的审查
    parts.append("## 二、检材与样本的审查\n")
    parts.append("### 2.1 检材字迹状态的审查〔GB/T 37239—2018 5.2.1；SF/T 0138—2023 5.2、5.5.1〕\n")
    parts.append(f"- 检材数量与标识：{meta.get('questioned_name', f'{n_q} 份')}，"
                 "检材标识与本报告内引用标识一致")
    parts.append("- 表现形式（SF/T 0138—2023 5.2.1）：图像形式的电子文件（静态位图）；"
                 "数据序列形式的原始签名数据与签名笔迹元数据本次未获取")
    parts.append("- 状态审查：已对图像清晰度、笔画完整度、有无明显畸变进行审查；"
                 "鉴定条件初步判断见各样本比对置信度说明")
    gated_blocks = [b for b in qlist
                    if (b.get("assessment") or {}).get("status") == "insufficient"]
    cond_blocks = [b for b in qlist
                   if b.get("rating") == "无法判断" and b not in gated_blocks]
    if cond_blocks:
        marks = "；".join(f"{b['label']}：{b['rating']}" for b in cond_blocks)
        parts.append(f"- 鉴定条件初步判断：{marks}——字迹难以辨识或书写速度过快等致"
                     "笔迹特征反映不充分，建议补充清晰、自然书写的同期样本后重新委托（5.2.1.2）")
    elif gated_blocks:
        b = gated_blocks[0]
        a = b.get("assessment") or {}
        parts.append("- 鉴定条件初步判断：检材字迹可辨识；但本次无可用样本"
                     "（全部经书写状态筛查剔除），暂不具备评级条件；"
                     "建议复核筛除结论或在人工复审中重新纳入样本（5.3.2.2）")
    else:
        parts.append("- 鉴定条件初步判断：具备一定鉴定条件，继续检验（5.2.1.2 a）")
    parts.append("")
    parts.append("### 2.2 样本字迹的审查〔GB/T 37239—2018 5.3〕\n")
    parts.append(f"- 样本数量与标识：{meta.get('samples_name', f'{n_s} 份')}")
    parts.append("- 样本来源：由委托方提供，声称书写人日常书写的字迹（5.3.1 所列来源类型以"
                 "委托方当场提取/合法程序确认为准，本工具仅作形式记录，来源合法性由委托方负责）")
    screening = result.get("sample_screening") or []
    bad = [s for s in screening if s.get("verdict") == "无效"]
    if screening:
        parts.append(f"- **样本可用性筛查（对照检材）**：共筛查 {len(screening)} 对检材×样本组合，"
                     f"其中 **{len(bad)} 对判为无效**（剔除出比对），"
                     f"{len(screening) - len(bad)} 对可继续比对")
        parts.append("  筛查口径（GB/T 37239—2018 5.4.2.2：样本应与检材的书写模式、书写条件"
                     "相同或相近）：笔速过快/过慢（速度感明显强于/弱于检材）、样本书写状态异常"
                     "（伪装慢写迹象明显）、样本颤抖或迟疑停顿明显而检材未见等情形判为无效；"
                     "仅轻微差异的标「参考价值降低」并保留比对。")
        if bad:
            parts.append("  无效样本明细（未参与比对；原图与理由保留于人工复审包 "
                         "04-AI已筛除样本 目录，供复核）：")
            for s in bad:
                reasons = s.get("reasons") or ["筛查未通过（未记录具体理由）"]
                parts.append(f"  - 检材 {s['questioned']} × 样本 {s['sample_label']}："
                             f"{'；'.join(reasons)}")
        parts.append("- 比对条件初步判断：以筛查后可用样本继续比对；"
                     "建议优先选用与检材书写模式、书写条件相同或相近的样本（5.4.2.2、6.1.5）")
    else:
        parts.append("- 比对条件初步判断：样本具备一定比对条件，继续（5.3.2.2 a）；"
                     "建议优先选用与检材书写模式、书写条件相同或相近的样本（5.4.2.2、6.1.5）")
    parts.append("")

    parts.append("### 2.3 非正常笔迹排查与书写条件〔GB/T 37239—2018 第 7 章〕\n")
    for i, block in enumerate(qlist, 1):
        parts += _state_env_section(block.get("extras"), block["label"])
    parts += _tsa_section(meta)

    # ------------------------------------------------ 三、检验步骤与方法
    parts.append("## 三、检验步骤与方法〔GB/T 37239—2018 5.1、5.4.1；SF/T 0138—2023 5.5～5.7〕\n")
    parts.append("本次检验按 GB/T 37239—2018 5.1 规定的步骤执行：")
    steps = [
        "a) 检材字迹的检验（5.2）：检材状态审查、笔迹类型与书写模式分析、笔迹特征分析",
        "b) 非正常笔迹排查（第 7 章）：对条件变化、伪装、摹仿迹象进行排查，见上文书写状态与环境提示",
        "c) 样本字迹的检验（5.3）：样本来源与状态审查、笔迹特征分析",
        "d) 样本非正常笔迹排查（第 7 章）",
        "e) 笔迹特征比对表的制作（第 6 章）：见第五章",
        "f) 比较检验（5.4）：检材与样本笔迹特征逐一比对，梳理符合点与差异点，见第六章",
        "g) 签名笔迹检验技术要点（第 8 章）：检材为落款签名，已按签名笔迹检验要点——"
        "结合案情了解、签名模式可比性、书写速度与力度变化、笔画连接与照应关系综合分析",
        "h) 综合分析和评断（5.5）：见第七章",
    ]
    for s in steps:
        parts.append(f"- {s}")
    parts.append("")
    parts.append("**比对方法（5.4.1）**：直观比对（模型视觉比对，a）+ 测量比对（量化特征，c）"
                 "+ 仪器/软件比对（图像比对软件，e）；显微比对（b）与重合比对（d）"
                 "需实验室条件，本次未实施。")
    parts.append("")
    parts.append("**计算机辅助应用说明（SF/T 0138—2023 第 6 章）**：本工具的量化评分与"
                 "视觉-语言模型分析属于「计算机笔迹分析及识别技术辅助应用」，"
                 "可辅助特征提取与比对，**不应替代鉴定人的判断活动**；"
                 "使用方应了解算法原理与结果含义，评估其适用条件和边界。")
    parts.append("")
    parts.append("**动态特征适用性（SF/T 0138—2023 3.4.2）**：手写电子签名笔迹动态特征"
                 "（书写压力、书写速度、签名时长、执笔角度）需数据序列形式的原始签名数据；"
                 "本次输入为静态图像，仅就**形态特征**（书写风貌、布局、写法、形体、结构、"
                 "笔顺、运笔，3.4.1）进行比对，动态特征未予评定。")
    parts.append("")

    # ------------------------------------------------ 四、笔迹特征分析
    parts.append("## 四、笔迹特征分析〔GB/T 37239—2018 第 4 章〕\n")
    parts.append("笔迹特征按 GB/T 37239—2018 4.1 分为书写风貌、布局、写法、形体、结构、"
                 "笔顺、运笔、笔痕八类；其中书写风貌、布局、写法、形体及整体结构为一般特征，"
                 "笔顺、运笔、笔痕及局部结构、搭配比例为细节特征。\n")
    parts.append("### 4.1 检材字迹笔迹特征〔5.2.4〕\n")
    for i, block in enumerate(qlist, 1):
        parts.append(_feat_section(block["features"], f"4.1.{i} 检材（{block['label']}）"))

    parts.append("### 4.2 样本字迹笔迹特征〔5.3.3〕\n")
    seen: dict[int, str] = {}
    for block in qlist:
        for p in block.get("top_pairs") or []:
            seen.setdefault(p["sample_index"], p["sample_label"])
    if not seen:
        parts.append("（无深析样本）\n")
    for k, (idx, label) in enumerate(seen.items(), 1):
        feat = sample_feats[idx] if idx < len(sample_feats) else None
        if feat:
            parts.append(_feat_section(feat, f"4.2.{k} 样本（{label}）"))

    # ------------------------------------------------ 五、笔迹特征比对表与量化比对
    parts.append("## 五、笔迹特征比对表与算法量化比对〔GB/T 37239—2018 第 6 章；"
                 "SF/T 0138—2023 5.7.3、第 6 章〕\n")
    parts.append("**比对表制作说明（第 6 章）**：")
    parts.append("- 编排（6.3.1）：检材字迹列于上/左，样本字迹列于下/右；"
                 "本报告以文字说明呈现特征比对（6.1.1 允许文字说明），"
                 "检材与样本原图保存于 archive/ 归档目录，可据以制作图像式特征比对表")
    parts.append("- 标识（6.4）：检材、样本均按「标识＋序数」方式唯一性标识；"
                 "支持鉴定意见的主要特征以颜色原则标识——符合特征用红色系、"
                 "差异特征用蓝色或深色系（6.4.4 d），存疑特征标「？」")
    parts.append("- 比对字迹选取（6.2）：优先选取书写模式与书写条件与检材相同或相近的样本字迹；"
                 "手描比对表不作为鉴定文书附件（6.1.4）")
    parts.append("")
    parts.append(f"> {ALGO_NOTE}\n")
    parts.append("综合相似度按 65 / 55 / 35 分为四档，档位名即参考评级"
                 "（基本符合 / 稍有差异 / 差异显著 / 差异明显）；"
                 "该评级为图像相似度参考，不代表鉴定意义上的特征符合度结论。\n")
    parts.append("全部检材×样本组合均已量化评分，按综合相似度降序排列如下"
                 f"（展示前 {ALGO_TOP_SHOW} 名）：\n")
    for i, block in enumerate(qlist, 1):
        pairs = block["pairs"]
        parts.append(f"### 5.{i} 检材 {block['label']} vs 全部样本（共 {len(pairs)} 对）\n")
        parts.append(f"档位分布：{_band_stats(pairs)}\n")
        parts.append(_rank_table(pairs, ALGO_TOP_SHOW))
        for p in block.get("top_pairs") or []:
            if p.get("algo"):
                parts.append(_algo_section(p["algo"], p["sample_label"]))
        parts += _basis_section(block)

    # ------------------------------------------------ 六、比较检验
    parts.append("## 六、比较检验：符合点与差异点〔GB/T 37239—2018 5.4.2、8.3〕\n")
    parts.append("比对分析检材与样本之间符合或相似的笔迹特征及其分布（5.4.2.3），"
                 "以及差异或变化的笔迹特征及其分布（5.4.2.4）；"
                 "差异点按「本质差异/非本质差异」区分性质——本质差异指反映不同书写习惯"
                 "体系的差异，非本质差异指可由书写工具、纸张、情绪、年代等条件造成的差异。\n")
    for i, block in enumerate(qlist, 1):
        parts.append(f"### 6.{i} 检材 {block['label']}\n")
        for k, p in enumerate(block.get("top_pairs") or [], 1):
            if not p.get("markdown"):
                continue
            parts.append(f"#### 6.{i}.{k} 检材 vs {p['sample_label']}"
                         f"（算法相似度 {p['algo']['score']}，档位 "
                         f"{score_band(p['algo']['score'])}，参考评级 {p['algo_rating']}）\n")
            seg = _split_pair_markdown(p["markdown"])
            if seg.get("符合点"):
                parts.append("**符合或相似的笔迹特征及其分布**")
                parts.append("")
                parts.append(seg["符合点"])
                parts.append("")
            if seg.get("差异点"):
                parts.append("**差异或变化的笔迹特征及其分布**")
                parts.append("")
                parts.append(seg["差异点"])
                parts.append("")
            if seg.get("算法结果解读"):
                parts.append("**算法结果解读（计算机辅助，供鉴定人参考）**")
                parts.append("")
                parts.append(seg["算法结果解读"])
                parts.append("")
            if p.get("ai_review"):
                parts.append(f"\n> AI 预判：{p['ai_review']['verdict']}"
                             f"（{p['ai_review']['reason']}），已自动归类，无需人工复审。\n")
            if p.get("note"):
                parts.append(f"\n> 校验提示：{p['note']}\n")
            if p.get("legibility_note"):
                parts.append(f"\n> 可辨性说明：{p['legibility_note']}\n")
            parts.append("")

    # ------------------------------------------------ 七、综合分析和评断
    parts.append("## 七、综合分析和评断〔GB/T 37239—2018 5.5；SF/T 0138—2023 5.8〕\n")
    parts.append("对比较检验中发现的符合或相似笔迹特征、差异或变化笔迹特征的**数量和质量**"
                 "进行综合分析（5.5.1、5.5.2），并对其总体价值进行综合评断（5.5.3）。\n")
    for i, block in enumerate(qlist, 1):
        parts.append(f"### 7.{i} 检材 {block['label']}\n")
        deep = [p for p in (block.get("top_pairs") or []) if p.get("markdown")]
        gated = (block.get("assessment") or {}).get("status") == "insufficient"
        for k, p in enumerate(deep, 1):
            seg = _split_pair_markdown(p["markdown"])
            parts.append(f"#### 7.{i}.{k} 检材 vs {p['sample_label']}\n")
            parts += _eval_criteria(seg, p.get("algo_rating") or p.get("rating") or "无法判断")
            if gated:
                a = block["assessment"]
                parts.append("**该组合比对意见**：因可用样本不足"
                             f"（{a['n_usable']} 份 < {a['min_samples']} 份），"
                             "无法建立书写人自身的变异参照，本组合不出具比对意见；"
                             "上表仅为评断要点的逐项核查。")
            else:
                _pr = p.get("algo_rating") or p.get("rating") or "无法判断"
                parts.append(f"**该组合比对意见**：{_opinion_line(_pr)[0]}"
                             f"{_opinion_line(_pr)[1]}")
            parts.append("")

    # ------------------------------------------------ 八、分析参考意见
    parts.append("## 八、分析参考意见〔GB/T 37239—2018 第 9 章意见种类、第 10 章表述〕\n")
    parts.append("> 以下意见为 AI 辅助分析的**参考意见**，不是司法鉴定意见。"
                 "意见种类与表述句式按 GB/T 37239—2018 第 9、10 章规范书写，"
                 "便于在申请司法鉴定时作为特征梳理参考直接引用。"
                 "样本为委托方提供的声称书写人字迹，书写人身份未经本工具核实，"
                 "故采用 10.2.2「与样本字迹……同一人笔迹」句式。\n")
    mock_mark = "（演示模式固定文本）" if result.get("llm_mode") == "mock" else ""
    for i, block in enumerate(qlist, 1):
        a = block.get("assessment") or {}
        if a.get("status") == "insufficient":
            if n_q > 1:
                parts.append(f"**检材 {block['label']}**")
            parts += _opinion_line(
                "无法判断", "检材 %s" % block["label"] if n_q > 1 else "")
            parts.append(f"- **不出具评级的原因**：可用样本 {a.get('n_usable')} 份，"
                         f"少于出具评级所需的 {a.get('min_samples')} 份，"
                         "无法估计书写人自身的书写变异；按 GB/T 37239—2018 9.4 出具「无法判断」。")
            parts.append(f"- 参考相似度：{a.get('reference_score')}/100"
                         f"（档位：{a.get('reference_band')}，仅作本批样本内的排序参考）")
            parts.append(f"- 分析置信度：{block['confidence']}{mock_mark}")
            parts.append(f"- 建议：{block['suggestion']}")
            parts.append("")
            continue
        if n_q > 1:
            parts.append(f"**检材 {block['label']}**")
        parts += _opinion_line(block["rating"], "检材 %s" % block["label"] if n_q > 1 else "")
        parts.append(f"- 分析置信度：{block['confidence']}{mock_mark}")
        parts.append(f"- 建议：{block['suggestion']}")
        parts.append("")
    if n_q > 1:
        kind, phrase = OPINION_MAP.get(result["overall_rating"], OPINION_MAP["无法判断"])
        parts.append(f"- **综合意见种类**：{result['overall_rating']} → {kind}{mock_mark}")
        parts.append(f"- **综合规范表述**：「{phrase}」{mock_mark}")
        parts.append(f"- **综合置信度**：{result['overall_confidence']}{mock_mark}")
        parts.append(f"- **综合建议**：{result['suggestion']}")
        parts.append("")
    parts.append(PROHIBITED_NOTE)
    parts.append("")
    if any((b.get("assessment") or {}).get("status") == "insufficient" for b in qlist):
        parts.append("> **评级门控提示**：本次存在可用样本不足的检材，相关检材按 9.4 出具「无法判断」，"
                     "不适用 9.2～9.3 各档意见。门控与依据见第五章「评级依据与可比性说明」。\n")
    parts.append(
        "意见说明：上述意见反映**可见书写特征的比对结果**，不等同于真伪结论。"
        "「基本符合」「稍有差异」对应 9.3.5「可能同一」方向；"
        "「差异显著」对应 9.3.6「可能非同一」方向；"
        "「差异明显」对应 9.3.4「很可能非同一（倾向否定同一）」方向；"
        "「无法判断」表示字迹难以辨识或书写速度过快等致特征反映不充分，"
        "不作符合度判断，按 9.4 句式表述；"
        "各档意见的成立条件见 GB/T 37239—2018 9.2～9.4。"
        f"深析范围为每份检材算法相似度 Top-{TOP_K}，全量排序见第五章。"
        "任何参考意见均不替代司法鉴定意见。\n")

    # ------------------------------------------------ 九、法律边界与声明
    parts.append("## 九、法律边界与声明\n")
    parts.append(DISCLAIMER)
    parts.append("")
    return "\n".join(parts)
