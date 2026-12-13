"""DocRes 深度页去弯曲（CVPR 2024）——外挂预训练权重适配层。

权重（已解压）：
  data/models/docres/mbd.pkl     # MBD 文档掩码（DeepLab）
  data/models/docres/docres.pkl  # Restormer 主矫正网

源码：tools/vendor/docres/（ZZZHANG-jx/DocRes，master）。
本适配层把 MBD 掩码 + Restormer 前向内联，去掉原仓库的 .cuda() 硬编码，
CPU 也可跑（慢）。缺权重/缺 torch 时 available()=False。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_VENDOR = _ROOT / "tools" / "vendor" / "docres"
_DIR = _ROOT / "data" / "models" / "docres"
_STATE: dict | None = None
_INPUT_SIZE = 256


def model_dir() -> Path:
    return Path(os.environ.get("BIYIAN_DOCRES_DIR") or _DIR)


def _paths() -> tuple[Path, Path]:
    d = model_dir()
    return d / "mbd.pkl", d / "docres.pkl"


def available() -> bool:
    mbd, doc = _paths()
    if not (mbd.is_file() and doc.is_file()):
        return False
    if mbd.stat().st_size < 100_000_000 or doc.stat().st_size < 50_000_000:
        return False
    try:
        import torch  # noqa: F401
        import cv2  # noqa: F401
    except ImportError:
        return False
    return (_VENDOR / "models" / "restormer_arch.py").is_file() and \
        (_VENDOR / "MBD" / "model" / "deep_lab_model" / "deeplab.py").is_file()


def _get_basecoord(h: int, w: int) -> np.ndarray:
    """与 DocRes utils.getBasecoord 一致：通道 0=x(0..w-1)，通道 1=y(0..h-1)。"""
    ys = np.tile(np.arange(h, dtype=np.float32).reshape(h, 1), (1, w))
    xs = np.tile(np.arange(w, dtype=np.float32).reshape(1, w), (h, 1))
    return np.stack([xs, ys], axis=-1)


def _load() -> dict:
    global _STATE
    if _STATE is not None:
        return _STATE
    import torch
    import torch.nn.functional as F

    # vendor 根在 path：`from models.restormer_arch`；MBD 根在 path：`from model...`
    for p in (str(_VENDOR), str(_VENDOR / "MBD")):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    from models.restormer_arch import Restormer  # type: ignore
    from model.deep_lab_model.deeplab import DeepLab  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Restormer 主网
    model = Restormer(
        inp_channels=6, out_channels=3, dim=48,
        num_blocks=[2, 3, 3, 4], num_refinement_blocks=4,
        heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
        bias=False, LayerNorm_type="WithBias", dual_pixel_task=True,
    )
    mbd_p, doc_p = _paths()
    state = torch.load(str(doc_p), map_location="cpu")
    sd = state.get("model_state", state)
    # convert_state_dict：去掉可能的 module. 前缀
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    # ---- MBD 掩码网
    seg = DeepLab(num_classes=1, backbone="resnet", output_stride=16,
                  sync_bn=None, freeze_bn=False)
    ck = torch.load(str(mbd_p), map_location="cpu")
    sd2 = ck.get("model_state", ck)
    sd2 = {(k[7:] if k.startswith("module.") else k): v for k, v in sd2.items()}
    seg.load_state_dict(sd2, strict=False)
    seg = seg.to(device).eval()

    _STATE = {"model": model, "seg": seg, "device": device,
              "torch": torch, "F": F}
    return _STATE


def _mbd_mask(st: dict, bgr: np.ndarray) -> np.ndarray:
    """DeepLab 文档掩码（255=前景）。"""
    torch, F = st["torch"], st["F"]
    import cv2
    h, w = bgr.shape[:2]
    img = cv2.resize(bgr, (448, 448))
    img = cv2.GaussianBlur(img, (15, 15), 0, 0)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(st["device"])
    with torch.no_grad():
        pred = st["seg"](x)[:, 0, :, :].unsqueeze(1)
        pred = F.interpolate(pred, (h, w))
    m = pred.squeeze().cpu().numpy()
    m = (m * 255).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.dilate(m, k, iterations=3)
    m = cv2.erode(m, k, iterations=3)
    m = np.where(m > 100, 255, 0).astype(np.uint8)
    return m


def dewarp(gray: np.ndarray) -> np.ndarray | None:
    """单页灰度 → 去弯曲灰度。失败/不可用返回 None。"""
    if not available():
        return None
    try:
        st = _load()
        torch = st["torch"]
        import cv2
        h, w = gray.shape
        bgr = np.stack([gray, gray, gray], axis=2)
        mask = _mbd_mask(st, bgr)

        masked = bgr.copy()
        masked[mask == 0] = 0
        # prompt：归一化 base_coord + 掩码（与 DocRes dewarp_prompt 一致）
        base_norm = _get_basecoord(_INPUT_SIZE, _INPUT_SIZE) / _INPUT_SIZE
        mask_s = cv2.resize(mask, (_INPUT_SIZE, _INPUT_SIZE)).astype(np.float32) / 255.0
        prompt = np.concatenate([base_norm, mask_s[:, :, None]], axis=-1)

        im_s = cv2.resize(masked, (_INPUT_SIZE, _INPUT_SIZE)).astype(np.float32) / 255.0
        in_im = np.concatenate([im_s, prompt], axis=-1)  # 6 通道
        x = torch.from_numpy(in_im.transpose(2, 0, 1)).unsqueeze(0).float()
        x = x.to(st["device"])

        with torch.no_grad():
            pred = st["model"](x)
            pred = pred[0][:2].permute(1, 2, 0).cpu().numpy()
        pred = pred + base_norm  # 归一化位移
        for _ in range(15):
            pred = cv2.blur(pred, (3, 3), borderType=cv2.BORDER_REPLICATE)
        pred = cv2.resize(pred, (w, h)) * np.array([w, h], dtype=np.float32)
        out = cv2.remap(bgr, pred[:, :, 0], pred[:, :, 1], cv2.INTER_LINEAR)
        return out[:, :, 0]
    except Exception:  # noqa: BLE001
        return None
