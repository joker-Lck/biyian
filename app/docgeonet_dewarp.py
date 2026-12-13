"""DocGeoNet 深度页去弯曲（ECCV 2022）——外挂预训练权重适配层。

权重（需自行放入，见 tools/download_models.py）：
  data/models/docgeonet/preprocess.pth   # U2NETP 文档掩码
  data/models/docgeonet/DocGeoNet.pth    # 主矫正网

源码：tools/vendor/docgeonet/（fh2019ustc/DocGeoNet）。
依赖 torch；缺权重/缺 torch 时 available()=False，由 app.rectify 降级。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_VENDOR = _ROOT / "tools" / "vendor" / "docgeonet"
_DIR = _ROOT / "data" / "models" / "docgeonet"
_STATE: dict | None = None


def model_dir() -> Path:
    return Path(os.environ.get("BIYIAN_DOCGEONET_DIR") or _DIR)


def _paths() -> tuple[Path, Path]:
    d = model_dir()
    return d / "preprocess.pth", d / "DocGeoNet.pth"


def available() -> bool:
    seg, rec = _paths()
    if not (seg.is_file() and rec.is_file()):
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
    from model import DocGeoNet  # type: ignore
    from seg import U2NETP  # type: ignore

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.msk = U2NETP(3, 1)
            self.DocTr = DocGeoNet()

        def forward(self, x):
            msk, _1, _2, _3, _4, _5, _6 = self.msk(x)
            msk = (msk > 0.5).float()
            x = msk * x
            _, _, bm = self.DocTr(x)
            bm = (2 * (bm / 255.0) - 1) * 0.99
            return bm

    def reload_seg(model, path):
        md = model.state_dict()
        pd = torch.load(str(path), map_location="cpu")
        pd = {k[6:]: v for k, v in pd.items() if k[6:] in md}
        md.update(pd)
        model.load_state_dict(md)
        return model

    def reload_rec(model, path):
        md = model.state_dict()
        pd = torch.load(str(path), map_location="cpu")
        pd = {k[7:]: v for k, v in pd.items() if k[7:] in md}
        md.update(pd)
        model.load_state_dict(md)
        return model

    seg_p, rec_p = _paths()
    net = Net()
    reload_rec(net.DocTr, rec_p)
    reload_seg(net.msk, seg_p)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    _STATE = {"net": net, "device": device, "torch": torch}
    return _STATE


def dewarp(gray: np.ndarray) -> np.ndarray | None:
    """单页灰度 → 去弯曲灰度。失败/不可用返回 None。"""
    if not available():
        return None
    try:
        st = _load()
        torch = st["torch"]
        import cv2
        import torch.nn.functional as F
        h, w = gray.shape
        rgb = np.stack([gray, gray, gray], axis=2).astype(np.float32) / 255.0
        im = cv2.resize(rgb, (256, 256)).transpose(2, 0, 1)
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
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr[:, :, 0]
    except Exception:  # noqa: BLE001
        return None
