"""可选深度风格嵌入分项：本地训练的 ResNet18 度量学习模型（tools/train_embed.py）。

- 模型文件默认 data/models/embed_v1.pt（gitignore，本地训练产出），可用
  环境变量 BIYIAN_EMBED_MODEL 指定；
- torch 与模型都可用时 available() 为 True，评分融合中多一项「深度风格嵌入」；
  任一缺失时静默退回手工六项，运行时依赖不强制 torch；
- 嵌入向量缓存在 prepared dict 中，批量比对每图只前向一次。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "data" / "models" / "embed_v1.pt"
_STATE: dict | None = None


def model_path() -> Path:
    return Path(os.environ.get("BIYIAN_EMBED_MODEL") or _DEFAULT_MODEL)


def available() -> bool:
    if not model_path().exists():
        return False
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return False
    return True


def _load() -> dict:
    global _STATE
    if _STATE is not None:
        return _STATE
    import torch
    from torchvision import transforms
    from tools.train_embed import StyleEmbed  # 复用训练侧模型定义

    ckpt = torch.load(model_path(), map_location="cpu", weights_only=False)
    model = StyleEmbed(dim=int(ckpt.get("dim", 128)), pretrained=False,
                       arch=str(ckpt.get("arch", "resnet18")))
    model.load_state_dict(ckpt["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    tf = transforms.Compose([
        transforms.Grayscale(3),
        transforms.Resize((int(ckpt.get("img_size", 224)), int(ckpt.get("img_size", 224)))),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    _STATE = {"model": model, "device": device, "tf": tf, "torch": torch}
    return _STATE


def embed(pa: dict) -> np.ndarray:
    """prepared dict 的灰度图 → L2 归一化嵌入（缓存到 pa['_emb']）。"""
    if "_emb" in pa:
        return pa["_emb"]
    st = _load()
    torch = st["torch"]
    from PIL import Image
    im = Image.fromarray(pa["gray"]).convert("RGB")
    x = st["tf"](im).unsqueeze(0).to(st["device"])
    with torch.no_grad():
        v = st["model"](x)[0].cpu().numpy()
    pa["_emb"] = v
    return v


def similarity(pa: dict, pb: dict) -> float:
    """余弦相似度映射到 [0,1]：(cos+1)/2。"""
    va, vb = embed(pa), embed(pb)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9
    cos = float(np.dot(va, vb) / denom)
    return (cos + 1.0) / 2.0
