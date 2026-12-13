# -*- coding: utf-8 -*-
"""设计走查采集脚本：截图 + DOM 数值审计（间距/字号/对比度/溢出）。"""
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8010/"


def audit(page):
    return page.evaluate(
        """() => {
      const out = {views: [], overflow: [], contrast: [], texts: {}};
      const vw = document.documentElement.clientWidth;
      document.querySelectorAll('*').forEach(el => {
        const r = el.getBoundingClientRect();
        if (r.width > 0 && (r.right > vw + 2 || r.left < -2)) {
          out.overflow.push({tag: el.tagName, cls: el.className && el.className.toString().slice(0,60),
            left: Math.round(r.left), right: Math.round(r.right)});
        }
      });
      const lum = (c) => {
        const m = c.match(/\\d+/g).map(Number);
        const f = v => { v/=255; return v<=0.03928 ? v/12.92 : Math.pow((v+0.055)/1.055, 2.4); };
        return 0.2126*f(m[0]) + 0.7152*f(m[1]) + 0.0722*f(m[2]);
      };
      const cr = (a,b) => { const la=lum(a), lb=lum(b); const hi=Math.max(la,lb), lo=Math.min(la,lb);
        return (hi+0.05)/(lo+0.05); };
      const sels = ['h2','.sub','.btn.primary','.tag','.input','.panel-head h3','.md-body','.foot',
                    '.rail-label','.suggestion','.tray-title','.comp-name'];
      for (const s of sels) {
        const el = document.querySelector(s);
        if (!el) continue;
        const cs = getComputedStyle(el);
        let bg = 'rgba(0, 0, 0, 0)', n = el;
        while (n && (bg === 'rgba(0, 0, 0, 0)' || bg === 'transparent')) {
          bg = getComputedStyle(n).backgroundColor; n = n.parentElement;
        }
        out.views.push({sel: s, font: cs.fontFamily.slice(0,40), size: cs.fontSize,
          weight: cs.fontWeight, lh: cs.lineHeight, color: cs.color, bg,
          contrast: Math.round(cr(cs.color, bg)*100)/100,
          radius: cs.borderRadius});
      }
      out.texts.title = document.title;
      out.texts.h2 = (document.querySelector('h2')||{}).innerText;
      out.texts.wordmark = (document.querySelector('.wordmark')||{}).innerText;
      out.texts.footer = (document.querySelector('.foot')||{}).innerText;
      return out;
    }"""
    )


def main():
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        ctx = b.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

        page.goto(BASE, wait_until="networkidle")
        page.screenshot(path=str(OUT / "01-hand-upload.png"), full_page=True)
        report = {"upload_dark": audit(page)}

        # 演示样例 → 比对
        page.click("text=一键体验")
        page.wait_for_selector("text=已选样本", timeout=10000)
        page.screenshot(path=str(OUT / "02-hand-filled.png"), full_page=True)
        page.click("text=开始比对分析")
        page.wait_for_selector("text=比对结论", timeout=300000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "03-hand-result.png"), full_page=True)
        report["result_dark"] = audit(page)

        # 复审 / 报告独立视图（步骤条 4/5）
        page.click(".stepper li:has-text('人工复审')")
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / "04-review.png"), full_page=True)
        report["review"] = audit(page)
        page.click(".stepper li:has-text('分析报告')")
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT / "05-report.png"), full_page=True)
        report["report"] = audit(page)

        # 电子签名页
        page.click(".rail-item:has-text('电子签名')")
        page.wait_for_selector("text=可信时间戳", timeout=5000)
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / "06-esign.png"), full_page=True)
        report["esign_dark"] = audit(page)

        report["console_errors"] = errors[:10]
        (OUT / "dom-audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        b.close()
        print("OK ->", OUT)


if __name__ == "__main__":
    main()
