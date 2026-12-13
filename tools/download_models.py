"""一键下载外部权重/数据集（网络好时跑；带断点续传与校验）。

用法：
  python tools/download_models.py --list
  python tools/download_models.py --target uvdoc      # 已内置跳过
  python tools/download_models.py --target cvl
  python tools/download_models.py --target all

说明：本机实测 huggingface.co / drive.google.com / 1drv.ms / zenodo 大文件
可能因网络策略失败；脚本会重试并给出人工下载地址。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
DATASETS = ROOT / "data" / "datasets"

TARGETS = {
    "uvdoc": {
        "url": "https://raw.githubusercontent.com/tanguymagne/UVDoc/main/model/best_model.pkl",
        "out": MODELS / "uvdoc_best_model.pkl",
        "expect": 32158393,
        "note": "UVDoc 预训练权重（SIGGRAPH Asia 2023，MIT）",
    },
    "cvl": {
        "url": "https://zenodo.org/api/records/1492267/files/cvl-database-cropped-1-1.zip/content",
        "out": DATASETS / "cvl" / "cvl-database-cropped-1-1.zip",
        "expect": 1216296328,
        "note": "CVL 1.1 裁剪版（同句多人书写，金标准首选；Zenodo 免申请）",
    },
    "cvl_full": {
        "url": "https://zenodo.org/api/records/1492267/files/cvl-database-1-1.zip/content",
        "out": DATASETS / "cvl" / "cvl-database-1-1.zip",
        "expect": 4216852947,
        "note": "CVL 1.1 全页版 4.2GB",
    },
    "docgeonet": {
        "url": "https://drive.google.com/drive/folders/1-OEvGQ36GEF9fI1BnAEHj_aByHorl7C7",
        "out": MODELS / "docgeonet",
        "expect": None,
        "manual": "gdown --folder https://drive.google.com/drive/folders/1-OEvGQ36GEF9fI1BnAEHj_aByHorl7C7",
        "note": "DocGeoNet preprocess.pth + DocGeoNet.pth → data/models/docgeonet/",
    },
    "doctr": {
        "url": "https://drive.google.com/drive/folders/1eZRxnRVpf5iy3VJakJNTKWw5Zk9g-F_0",
        "out": MODELS / "doctr",
        "expect": None,
        "manual": "gdown --folder https://drive.google.com/drive/folders/1eZRxnRVpf5iy3VJakJNTKWw5Zk9g-F_0  # 或百度 pan.baidu.com/s/1pUY_vtBqNt4p6Kgf5QbCMg 码 h4az",
        "note": "DocTr seg.pth + geotr.pth + illtr.pth",
    },
    "docres": {
        "url": "https://1drv.ms/f/s!Ak15mSdV3Wy4iahoKckhDPVP5e2Czw?e=iClwdK",
        "out": MODELS / "docres",
        "expect": None,
        "manual": "浏览器打开 OneDrive 链接下载 mbd.pkl + docres.pkl",
        "note": "DocRes mbd.pkl + docres.pkl → data/models/docres/",
    },
}


def _download(url: str, dest: Path, expect: int | None, retries: int = 8) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        have = dest.stat().st_size if dest.exists() else 0
        if expect and have >= expect:
            print(f"  已完整 {dest} ({have})")
            return True
        print(f"  尝试 {attempt + 1}/{retries}  已有 {have}")
        req = urllib.request.Request(
            url,
            headers={"Range": f"bytes={have}-" if have else "",
                     "User-Agent": "Mozilla/5.0 biyian-downloader/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r, \
                    dest.open("ab" if have else "wb") as f:
                total = 0
                while True:
                    chunk = r.read(4 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
                if total == 0 and have and expect and have < expect:
                    print("  服务端未返回剩余字节，重试")
                    time.sleep(2)
                    continue
        except Exception as e:  # noqa: BLE001
            print(f"  失败 {type(e).__name__}: {e}")
            time.sleep(2)
    final = dest.stat().st_size if dest.exists() else 0
    if expect and final >= expect:
        print(f"  完成 {dest} ({final})")
        return True
    print(f"  未完成 {dest} ({final}/{expect})")
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="all")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for name, t in TARGETS.items():
            out = t["out"]
            size = out.stat().st_size if out.is_file() else (0 if not out.exists() else -1)
            status = "OK" if (t.get("expect") and size >= t["expect"]) else (
                "dir" if out.is_dir() else "缺")
            print(f"{name:12s} {status:6s} {t['note']}")
            print(f"             → {out}")
            if t.get("manual"):
                print(f"             人工：{t['manual']}")
        return 0

    names = list(TARGETS) if args.target == "all" else [args.target]
    ok = 0
    for name in names:
        t = TARGETS.get(name)
        if not t:
            print(f"未知目标 {name}；用 --list 查看")
            continue
        print(f"\n=== {name}: {t['note']}")
        if t.get("expect") is None:
            print(f"  需人工下载：{t.get('manual') or t['url']}")
            continue
        if _download(t["url"], t["out"], t.get("expect")):
            ok += 1
        else:
            print(f"  人工地址：{t.get('manual') or t['url']}")
    print(f"\n完成 {ok}/{len(names)}")
    return 0 if ok == len(names) else 1


if __name__ == "__main__":
    raise SystemExit(main())
