"""笔鉴 CLI：命令行比对与报告导出。

用法：
    python -m app.cli compare --questioned 检材.png --samples 样本1.png 样本2.png -o 报告.md
    python -m app.cli compare --questioned 检材.png --samples 样本1.png --docx 报告.docx
    python -m app.cli sample-demo      # 生成演示样例图片到 demo/samples/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.compare import compare_all
from app.llm import get_llm
from app.report import build_report


def cmd_compare(args) -> int:
    from app.imgprep import ImageError, prepare_image

    if not 1 <= len(args.questioned) <= 5:
        print("错误：检材须 1–5 张", file=sys.stderr)
        return 1
    if len(args.samples) > 500:
        print("错误：样本最多 500 张", file=sys.stderr)
        return 1
    try:
        q_items = []
        for qp in args.questioned:
            b64, meta = prepare_image(qp, Path(qp).read_bytes())
            q_items.append({"b64": b64, "label": Path(qp).name})
        samples = []
        for sp in args.samples:
            b64, meta = prepare_image(sp, Path(sp).read_bytes())
            samples.append({"b64": b64, "label": Path(sp).name})
    except (OSError, ImageError) as err:
        print(f"错误：{err}", file=sys.stderr)
        return 1

    llm = get_llm(args.llm)
    print(f"分析中（检材 {len(q_items)} 张 × 样本 {len(samples)} 张，"
          f"LLM={type(llm).__name__}）...")
    result = compare_all(llm, q_items, samples)
    meta = {
        "questioned_name": "、".join(Path(p).name for p in args.questioned),
        "samples_name": ("、".join(Path(s).name for s in args.samples)
                         if len(args.samples) <= 10
                         else f"{len(args.samples)} 张（{Path(args.samples[0]).name} 等）"),
        "scenario": args.scenario or "",
    }
    report = build_report(result, meta)

    from app.archive import save_run
    run_id = save_run(result, q_items, samples, meta, report)

    print(f"\n综合评级：{result['overall_rating']} ｜ 置信度：{result['overall_confidence']}")
    for b in result["questioned"]:
        if len(result["questioned"]) > 1:
            print(f"  {b['label']}：{b['rating']}（置信度 {b['confidence']}）")
    print(f"建议：{result['suggestion']}")
    print(f"已存档：data/biyian.db（run_id={run_id}，分析记录与图片，可后期翻查）\n")

    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
        print(f"报告已写入 {args.output}")
    if args.docx:
        from app.docx_export import report_to_docx
        Path(args.docx).write_bytes(report_to_docx(report))
        print(f"Word 报告已写入 {args.docx}")
    if not args.output and not args.docx:
        print(report)
    return 0


def cmd_sample_demo(_args) -> int:
    from tools.gen_samples import generate_all
    out = generate_all()
    print(f"已生成 {len(out)} 张演示样例到 demo/samples/")
    for p in out:
        print(f"  {p}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="biyjian", description="笔鉴——笔迹比对智能分析助手")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="比对检材与样本并生成报告")
    c.add_argument("--questioned", "-q", nargs="+", required=True,
                   help="检材图片路径（1~5 张）")
    c.add_argument("--samples", "-s", nargs="+", required=True,
                   help="样本图片路径（1~500 张）")
    c.add_argument("--output", "-o", help="报告 markdown 输出路径")
    c.add_argument("--docx", help="报告 Word 输出路径")
    c.add_argument("--scenario", help="场景说明（如：借条签名争议）")
    c.add_argument("--llm", default="auto", choices=["auto", "mock", "api"])
    c.set_defaults(func=cmd_compare)

    d = sub.add_parser("sample-demo", help="生成演示样例图片")
    d.set_defaults(func=cmd_sample_demo)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
