"""UVDoc 深度页去弯曲（SIGGRAPH Asia 2023）——外挂预训练权重。

权重：data/models/uvdoc_best_model.pkl（tanguymagne/UVDoc 仓库 model/best_model.pkl，
MIT 许可；tools/vendor/uvdoc/ 为推理侧最小依赖源码）。

依赖：torch（可选）。缺 torch 或缺权重时 available() 为 False，
app.rectify 自动退回 dewarp_rows / page-dewarp。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_VENDOR = _ROOT / "tools" / "vendor" / "uvdoc"
_DEFAULT_CKPT = _ROOT / "data" / "models" / "uvdoc_best_model.pkl"
_STATE: dict | None = None

# UVDoc 论文默认输入尺寸 (H, W)
IMG_SIZE = (488, 712)


def model_path() -> Path:
    return Path(os.environ.get("BIYIAN_UVDOC_MODEL") or _DEFAULT_CKPT)


def available() -> bool:
    if not model_path().is_file():
        return False
    if model_path().stat().st_size < 30_000_000:
        return False  # 不完整下载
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
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    from model import UVDocnet  # type: ignore
    from utils import bilinear_unwarping  # type: ignore

    model = UVDocnet(num_filter=32, kernel_size=5)
    ckpt = torch.load(str(model_path()), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    _STATE = {"model": model, "device": device, "torch": torch,
              "unwarp": bilinear_unwarping}
    return _STATE


def dewarp(gray: np.ndarray) -> np.ndarray | None:
    """单页灰度图 → 去弯曲灰度图。失败/不可用返回 None。"""
    if not available():
        return None
    try:
        st = _load()
        torch = st["torch"]
        h, w = gray.shape
        rgb = np.stack([gray, gray, gray], axis=2).astype(np.float32) / 255.0
        # UVDoc 期望 (H, W) = (488, 712)
        import cv2
        resized = cv2.resize(rgb, (IMG_SIZE[1], IMG_SIZE[0]),
                             interpolation=cv2.INTER_AREA)
        inp = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0)
        inp = inp.to(st["device"])
        with torch.no_grad():
            point_positions2D, _ = st["model"](inp)
        unwarped = st["unwarp"](
            warped_img=torch.from_numpy(rgb.transpose(2, 0, 1))
            .unsqueeze(0).to(st["device"]),
            point_positions=torch.unsqueeze(point_positions2D[0], dim=0),
            img_size=(w, h),
        )
        out = (unwarped[0].detach().cpu().numpy().transpose(1, 2, 0) * 255.0)
        out = np.clip(out, 0, 255).astype(np.uint8)
        return out[:, :, 0]  # 取 R 通道（三通道同值）
    except Exception:  # noqa: BLE001
        return None
