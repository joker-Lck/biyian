"""拍摄畸变矫正：把相机拍的手写件变回「扫描件」形态。

四级流水线（便宜检查先行，重型矫正只在需要时启用）：
0. 镜头径向畸变粗校正 —— 按 EXIF 机型/焦距粗分档（主摄/广角/微距/扫描），
   套统一 k1/k2 先验做 undistort；未知设备跳过。不做逐机型棋盘格标定；
1. 去阴影/光照拉平 —— 算法改编自 jiangnanboy/Doc-Image-Tool（MIT）的
   DocShadowRemoval：最大值滤波取局部背景 + Otsu 全局背景 + 比值重光照；
2. 页面透视矫正 —— 检测纸面四边形（纸边可见的拍歪场景）→ 透视变换回矩形；
   检测不到可信四边形时跳过；
3. 页面去弯曲（检测到行质心呈弧时启用），按可用性降级：
   a) UVDoc 深度去弯曲（app.uvdoc_dewarp，预训练权重 data/models/uvdoc_best_model.pkl）
   b) page-dewarp（mzucker/page_dewarp 的 Py3 库化版，MIT，pip 包名 page-dewarp）
   c) dewarp_rows 行质心曲线水平展开（零权重兜底）
"""
from __future__ import annotations

import contextlib
import io
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- 镜头径向畸变（粗档先验）

# 粗档径向先验 (k1, k2)：来自常见手机主摄/广角/微距的经验量级，非精标定。
# 扫描仪/平板正交投影 → 跳过。同档设备共用一套，避免机型碎片化。
_DEVICE_RADIAL = {
    "scan": None,
    "phone_main": (-0.08, 0.01),
    "phone_wide": (-0.18, 0.05),
    "phone_macro": (-0.12, 0.03),
    "unknown": None,
}

_WIDE_FOCAL_MM = 2.6   # 等效焦距低于此（35mm 约 20mm 以下）判广角
_MACRO_HINT = re.compile(r"macro|微距|ultra\s*wide|超广角|wide", re.I)


def read_exif_model(data: bytes) -> dict:
    """从 JPEG/HEIC 等原始字节读 EXIF 机型与焦距（读不到返回空 dict）。"""
    out: dict = {}
    try:
        from PIL import Image, ExifTags
        im = Image.open(io.BytesIO(data))
        raw = getattr(im, "getexif", lambda: None)()
        if not raw:
            return out
        tags = {v: k for k, v in ExifTags.TAGS.items()}
        model = raw.get(tags.get("Model", 272)) or ""
        make = raw.get(tags.get("Make", 271)) or ""
        focal = raw.get(tags.get("FocalLength", 37355))
        if model:
            out["device_model"] = str(model)
        if make:
            out["device_make"] = str(make)
        try:
            if focal is not None:
                if isinstance(focal, (tuple, list)) and len(focal) == 2:
                    out["focal_mm"] = float(focal[0]) / max(1.0, float(focal[1]))
                else:
                    out["focal_mm"] = float(focal)
        except (TypeError, ValueError):
            pass
    except Exception:  # noqa: BLE001
        pass
    return out


def device_bucket(exif: dict) -> str:
    """EXIF → 粗档：scan / phone_main / phone_wide / phone_macro / unknown。"""
    model = (exif.get("device_model") or "") + " " + (exif.get("device_make") or "")
    focal = exif.get("focal_mm")
    if not model.strip() and focal is None:
        return "unknown"
    if re.search(r"scan|flatbed|复印|扫描", model, re.I):
        return "scan"
    if _MACRO_HINT.search(model):
        return "phone_macro"
    if focal is not None and float(focal) < _WIDE_FOCAL_MM:
        return "phone_wide"
    if model.strip():
        return "phone_main"
    return "unknown"


def undistort_radial(gray: np.ndarray, bucket: str) -> np.ndarray:
    """按粗档 k1/k2 先验做径向 undistort；无先验或失败时原样返回。"""
    prior = _DEVICE_RADIAL.get(bucket)
    if not prior:
        return gray
    k1, k2 = prior
    h, w = gray.shape
    fx = fy = 0.9 * max(h, w)
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    dist = np.array([k1, k2, 0.0, 0.0, 0.0], dtype=np.float64)
    try:
        out = cv2.undistort(gray, K, dist, None, K)
        return out if out is not None else gray
    except Exception:  # noqa: BLE001
        return gray


# ---------------------------------------------------------------- 去阴影

def remove_shadow(gray: np.ndarray) -> np.ndarray:
    """光照拉平（暗角/阴影/渐变）。改编自 Doc-Image-Tool/DocShadowRemoval（MIT）。
    对干净扫描件近似恒等。"""
    g = gray.astype(np.float32)
    k = max(13, (min(g.shape) // 40) | 1)
    L = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))  # 局部背景=max滤波
    L[L == 0] = 1e-6
    # 全局背景：Otsu 取亮部均值（未被阴影污染的区域）
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    unshadow = L[gray > thr]
    G = float(unshadow.mean()) if unshadow.size else float(L.mean())
    out = (G / L) * g
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 页面四边形

def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def detect_page_quad(gray: np.ndarray) -> tuple[np.ndarray | None, float]:
    """找页面四边形（纸边）。返回 (4×2 点, 置信度 0~1)；不可信时 (None, 0)。"""
    h, w = gray.shape
    img_area = float(h * w)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(c)
        if area < 0.20 * img_area or area > 0.985 * img_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        score = area / img_area
        if score > best_score:
            best, best_score = approx.reshape(4, 2), score
    if best is None:
        return None, 0.0
    return _order_quad(best), min(1.0, best_score / 0.9)


def _warp_to_rect(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    (tl, tr, br, bl) = quad
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if width < 32 or height < 32:
        return gray
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(gray, M, (width, height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- 弯曲检测与去弯曲

def _is_curved_page(gray: np.ndarray) -> bool:
    """廉价弯曲检测：逐行墨迹质心若呈明显弧线 → 页面弯曲（书脊/卷曲）。"""
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    ys, xs = np.where(bw > 0)
    if len(xs) < 500:
        return False
    rows = np.linspace(ys.min(), ys.max(), 24).astype(int)
    cents = []
    for r in rows:
        rx = xs[ys == r]
        if rx.size > 20:
            cents.append((r, rx.mean()))
    if len(cents) < 8:
        return False
    y = np.array([c[0] for c in cents], dtype=np.float64)
    x = np.array([c[1] for c in cents], dtype=np.float64)
    resid_lin = np.abs(x - np.polyval(np.polyfit(y, x, 1), y)).mean()
    resid_quad = np.abs(x - np.polyval(np.polyfit(y, x, 2), y)).mean()
    # 二次拟合显著优于一次 → 行质心呈弧线（直线页二者残差同小同降）
    return (resid_lin - resid_quad) > 2.5 and resid_lin > 3.0


def dewarp_page(gray: np.ndarray) -> np.ndarray | None:
    """page-dewarp（MIT, PyPI: page-dewarp）三次曲面页面去弯曲。失败返回 None。

    该包的轮廓过滤参数按印刷小字调（字高≤10px），手写件必须放宽——
    否则所有笔画都被「太厚/太方」过滤掉、0 个文本行可拟合。
    """
    try:
        from page_dewarp.image import WarpedImage
        from page_dewarp.options import Config, cfg
    except ImportError:
        return None
    cfg.TEXT_MAX_THICKNESS = 60   # 手写笔画粗
    cfg.TEXT_MIN_ASPECT = 1.0     # 汉字/单字近方形
    cfg.TEXT_MIN_WIDTH = 8        # 单字宽度
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "in.png"
        cv2.imwrite(str(src), gray)
        cfg_local = Config(DEBUG_LEVEL=0, NO_BINARY=1, OUTPUT_DIR=str(td),
                           OUTPUT_FORMAT="png", OPT_MAX_ITER=2000)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                wi = WarpedImage(str(src), config=cfg_local)
                if not wi.written:
                    return None
                out_path = Path(wi.outfile)
                if not out_path.is_absolute():
                    out_path = td / out_path.name
                out = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
        except Exception:  # noqa: BLE001
            return None
    return out if out is not None else None


def dewarp_rows(gray: np.ndarray) -> np.ndarray | None:
    """无权重页弯曲降级：按文本行质心拟合平滑曲线，做水平位移展开。

    只处理「书脊卷曲/页面中缝」这类**行整体水平漂移**型弯曲（行质心连线呈弧）；
    不能替代 page-dewarp 的三维曲面，但零依赖、确定性、毫秒级，
    在 page_dewarp 不可用或失败时兜底。检测不到足够行曲线时返回 None。
    """
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    ys, xs = np.where(bw > 0)
    if len(xs) < 500:
        return None
    h, w = gray.shape
    # 按行投影找文本行带
    row_proj = (bw > 0).sum(axis=1).astype(np.float64)
    if row_proj.max() <= 0:
        return None
    thr = 0.12 * float(row_proj.max())
    bands = []
    in_band = False
    y0 = 0
    for y in range(h):
        if row_proj[y] > thr and not in_band:
            in_band, y0 = True, y
        elif row_proj[y] <= thr and in_band:
            in_band = False
            if y - y0 >= 6:
                bands.append((y0, y))
    if in_band and h - y0 >= 6:
        bands.append((y0, h))
    if len(bands) < 3:
        return None
    # 每行质心 x
    yc, xc = [], []
    for y0, y1 in bands:
        seg = bw[y0:y1]
        yy, xx = np.where(seg > 0)
        if len(xx) < 40:
            continue
        yc.append(0.5 * (y0 + y1))
        xc.append(float(xx.mean()))
    if len(yc) < 3:
        return None
    y_arr = np.asarray(yc, dtype=np.float64)
    x_arr = np.asarray(xc, dtype=np.float64)
    # 一次 vs 二次拟合残差：二次显著更好才说明有弯曲
    c1 = np.polyfit(y_arr, x_arr, 1)
    c2 = np.polyfit(y_arr, x_arr, 2)
    r1 = float(np.abs(x_arr - np.polyval(c1, y_arr)).mean())
    r2 = float(np.abs(x_arr - np.polyval(c2, y_arr)).mean())
    if not (r1 - r2 > 2.0 and r1 > 2.5):
        return None
    # 以中位行曲线为参考，逐行水平补偿
    ref = float(np.polyval(c2, y_arr.mean()))
    map_x = np.zeros((h, w), dtype=np.float32)
    map_y = np.zeros((h, w), dtype=np.float32)
    ys_grid = np.arange(h, dtype=np.float32)
    shift = np.polyval(c2, ys_grid) - ref  # (h,)
    for y in range(h):
        map_x[y, :] = np.arange(w, dtype=np.float32) + float(shift[y])
        map_y[y, :] = float(y)
    out = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out


# ---------------------------------------------------------------- 总入口

def rectify(gray: np.ndarray, min_quad_conf: float = 0.35,
            exif: dict | None = None) -> np.ndarray:
    """拍摄矫正总入口：径向粗校正 → 去阴影 → 透视矫正（纸边）或去弯曲（卷曲页）。

    exif 提供机型/焦距时按粗档做径向 undistort；省略则跳过（扫描件/无元数据）。
    弯曲页：优先 page-dewarp（三维曲面，需 pip install page-dewarp），
    不可用/失败时退到 dewarp_rows（行质心曲线水平展开，零权重）。
    """
    if exif:
        gray = undistort_radial(gray, device_bucket(exif))
    out = remove_shadow(gray)
    quad, conf = detect_page_quad(out)
    if quad is not None and conf >= min_quad_conf:
        return _warp_to_rect(out, quad)
    if _is_curved_page(out):
        # 1) 深度去弯曲（预训练权重，按可用性择优）
        for mod_name in ("uvdoc_dewarp", "docgeonet_dewarp", "doctr_dewarp",
                         "docres_dewarp"):
            try:
                mod = __import__(f"app.{mod_name}", fromlist=["*"])
                if mod.available():
                    dewarped = mod.dewarp(out)
                    if dewarped is not None:
                        return dewarped
            except Exception:  # noqa: BLE001
                continue
        # 2) page-dewarp（三次曲面，pip 可选）
        dewarped = dewarp_page(out)
        if dewarped is not None:
            return dewarped
        # 3) 行质心曲线水平展开（零权重兜底）
        rows = dewarp_rows(out)
        if rows is not None:
            return rows
    return out
