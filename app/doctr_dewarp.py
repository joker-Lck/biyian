"""DocTr 深度页去弯曲（ACM MM 2021）——外挂预训练权重适配层。

权重（已解压）：
  data/models/doctr/seg.pth      # U2NETP 文档掩码
  data/models/doctr/geotr.pth    # 几何展开
  data/models/doctr/illtr.pth    # 光照矫正（可选，本适配层只用几何）

源码：tools/vendor/doctr/（fh2019ustc/DocTr）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_VENDOR = _ROOT / "tools" / "vendor" / "doctr"
_DIR = _ROOT / "data" / "models" / "doctr"
_STATE: dict | None = None


def model_dir() -> Path:
    return Path(os.environ.get("BIYIAN_DOCTR_DIR") or _DIR)


def _paths() -> tuple[Path, Path]:
    d = model_dir()
    return d / "seg.pth", d / "geotr.pth"


def available() -> bool:
    seg, geo = _paths()
    if not (seg.is_file() and geo.is_file()):
        return False
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return _VENDOR.is_dir()


def _load() -> dict:
    global _STATE
    if _STATE is not None:
        return _STATE
    import torch
    import torch.nn as nn
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    from GeoTr import GeoTr  # type: ignore
    from seg import U2NETP  # type: ignore

    class GeoTr_Seg(nn.Module):
        def __init__(self):
            super().__init__()
            self.msk = U2NETP(3, 1)
            self.GeoTr = GeoTr(num_attn_layers=6)

        def forward(self, x):
            msk, _1, _2, _3, _4, _5, _6 = self.msk(x)
            msk = (msk > 0.5).float()
            x = msk * x
            bm = self.GeoTr(x)
            bm = (2 * (bm / 286.8) - 1) * 0.99
            return bm

    def _reload(model, path, skip: int):
        md = model.state_dict()
        pd = torch.load(str(path), map_location="cpu")
        pd = {k[skip:]: v for k, v in pd.items() if k[skip:] in md}
        md.update(pd)
        model.load_state_dict(md)

    seg_p, geo_p = _paths()
    net = GeoTr_Seg()
    _reload(net.msk, seg_p, 6)
    _reload(net.GeoTr, geo_p, 7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    _STATE = {"net": net, "device": device, "torch": torch}
    return _STATE


def dewarp(gray: np.ndarray) -> np.ndarray | None:
    if not available():
        return None
    try:
        st = _load()
        torch = st["torch"]
        import cv2
        import torch.nn.functional as F
        h, w = gray.shape
        rgb = np.stack([gray, gray, gray], axis=2).astype(np.float32) / 255.0
        im = cv2.resize(rgb, (288, 288)).transpose(2, 0, 1)
        x = torch.from_numpy(im).float().unsqueeze(0).to(st["device"])
        with torch.no_grad():
            bm = st["net"](x).cpu()
        bm0 = cv2.resize(bm[0, 0].numpy(), (w, h))
        bm1 = cv2.resize(bm[0, 1].numpy(), (w, h))
        bm0 = cv2.blur(bm0, (3, 3))
        bm1 = cv2.blur(bm1, (3, 3))
        lbl = torch.from_numpy(np.stack([bm0, bm1], axis=2)).unsqueeze(0)
        out = F.grid_sample(
            torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float(),
            lbl, align_corners=True)
        arr = (out[0] * 255).permute(1, 2, 0).numpy()
        return np.clip(arr, 0, 255).astype(np.uint8)[:, :, 0]
    except Exception:  # noqa: BLE001
        return None
