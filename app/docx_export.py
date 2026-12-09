"""比对分析报告 → Word（.docx）导出。

复用规鉴排版风格：python-docx 命名样式 + A4 中文公文边距 + 藏青标题。
"""
from __future__ import annotations

import io
import re
from datetime import datetime

NAVY = (0x1F, 0x3A, 0x5F)
BODY = (0x1F, 0x1F, 0x1F)
MUTED = (0x59, 0x59, 0x59)


def _set_all_font(style_or_run, name: str) -> None:
    """把拉丁（数字/英文）与中文槽位统一为同一字体，避免数字与汉字字体混排。"""
    from docx.oxml.ns import qn

    style_or_run.font.name = name  # w:ascii + w:hAnsi
    rpr = style_or_run.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for slot in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rfonts.attrib.pop(qn(f"w:{slot}"), None)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:cs"), name)



def report_to_docx(markdown: str, title: str = "笔迹比对分析报告（AI 辅助）") -> bytes:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Cm, Pt, RGBColor
    except ImportError as err:
        raise RuntimeError("Word 导出需要 python-docx：pip install python-docx") from err

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = sec.right_margin = Cm(3.18)

    # 数字字体统一：拉丁（数字/英文）与中文统一为宋体，正文数字不再落到 Calibri
    doc_font = "宋体"
    for sname in ("Normal", "Title", "Heading 1", "Heading 2", "Heading 3",
                  "List Bullet", "Quote"):
        try:
            _set_all_font(doc.styles[sname], doc_font)
        except KeyError:
            pass

    normal = doc.styles["Normal"]
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(*BODY)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15

    h = doc.add_heading(title, level=0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in h.runs:
        run.font.color.rgb = RGBColor(*NAVY)
        run.font.size = Pt(22)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = meta.add_run(
        f"笔鉴——笔迹比对智能分析助手 ｜ 生成时间 {datetime.now():%Y-%m-%d %H:%M}"
    )
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(*MUTED)

    in_table = False
    for line in (markdown or "").splitlines():
        line = line.rstrip()
        if not line.strip():
            in_table = False
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            p = doc.add_paragraph()
            _add_rich(p, "　｜　".join(cells))
            in_table = True
            continue
        in_table = False
        if line.startswith("### "):
            p = doc.add_heading(line[4:].strip(), level=1)
            for run in p.runs:
                run.font.color.rgb = RGBColor(*NAVY)
        elif line.startswith("## "):
            p = doc.add_heading(line[3:].strip(), level=2)
            for run in p.runs:
                run.font.color.rgb = RGBColor(*NAVY)
        elif line.startswith("# "):
            continue  # 主标题已单独输出
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            _add_rich(p, line[2:])
        elif line.startswith("> "):
            p = doc.add_paragraph(style="Quote")
            _add_rich(p, line[2:])
        else:
            p = doc.add_paragraph()
            _add_rich(p, line)

    tail = doc.add_paragraph()
    run = tail.add_run(
        "本报告由 AI 辅助生成，不构成司法鉴定意见，不评价证据证明力；"
        "正式鉴定须委托依法登记的司法鉴定机构。"
    )
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(*MUTED)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _add_rich(paragraph, text: str) -> None:
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not seg:
            continue
        run = paragraph.add_run(seg)
        if i % 2 == 1:
            run.bold = True
