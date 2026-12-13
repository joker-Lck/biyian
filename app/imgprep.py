"""图片预处理：校验、归一化、编码。"""
from __future__ import annotations

import base64
import io

from PIL import Image

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 2048


class ImageError(ValueError):
    pass


def prepare_image(filename: str, data: bytes) -> tuple[str, dict]:
    """校验并归一化图片，返回 (png_base64, meta)。"""
    ext = ""
    if "." in filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower()
    if ext and ext not in ALLOWED_EXT:
        raise ImageError(f"不支持的图片格式 {ext}，请使用 jpg/png/bmp/webp")
    if len(data) > MAX_BYTES:
        raise ImageError("图片超过 8MB 限制，请压缩后上传")
    if not data:
        raise ImageError("图片内容为空")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as err:  # noqa: BLE001
        raise ImageError(f"无法解析图片：{err}") from err

    fmt = (img.format or "").lower()
    w, h = img.size
    if w < 32 or h < 32:
        raise ImageError("图片分辨率过小（小于 32×32），无法分析")

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        ratio = MAX_SIDE / max(img.size)
        img = img.resize((int(img.width * ratio), int(img.height * ratio)),
                         Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, "PNG")
    png = buf.getvalue()
    if len(png) > MAX_BYTES:
        raise ImageError("归一化后图片过大，请裁剪到笔迹主体区域后重试")
    # 机型/焦距元数据（供报告与径向粗校正粗分档；PNG 归一化后原 EXIF 丢失）
    exif = {}
    try:
        from app.rectify import read_exif_model, device_bucket
        exif = read_exif_model(data)
        if exif:
            exif["device_bucket"] = device_bucket(exif)
    except Exception:  # noqa: BLE001
        pass
    return base64.b64encode(png).decode(), {
        "filename": filename,
        "original_format": fmt or ext.lstrip(".") or "unknown",
        "width": img.width,
        "height": img.height,
        "size_bytes": len(data),
        "device_model": exif.get("device_model", ""),
        "device_bucket": exif.get("device_bucket", "unknown"),
        "focal_mm": exif.get("focal_mm"),
    }
