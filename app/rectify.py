"""拍摄畸变矫正：把相机拍的手写件变回「扫描件」形态。

三级流水线（便宜检查先行，重型矫正只在需要时启用）：
1. 去阴影/光照拉平 —— 算法改编自 jiangnanboy/Doc-Image-Tool（MIT）的
   DocShadowRemoval：最大值滤波取局部背景 + Otsu 全局背景 + 比值重光照；
2. 页面透视矫正 —— 检测纸面四边形（纸边可见的拍歪场景）→ 透视变换回矩形；
   检测不到可信四边形时跳过；
3. 页面去弯曲 —— 仅当行质心检测到纸面弯曲时，走 page-dewarp
   （mzucker/page_dewarp 的 Py3 库化版，MIT，pip 包名 page-dewarp）；
   该路径较慢（scipy 曲面拟合），默认只对弯曲页启用。

镜头径向畸变（桶形/枕形）需要相机标定参数，不在本模块范围。
"""
from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path

import cv2
import numpy as np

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


# ---------------------------------------------------------------- 总入口

def rectify(gray: np.ndarray, min_quad_conf: float = 0.35) -> np.ndarray:
    """拍摄矫正总入口：去阴影 → 透视矫正（纸边）或去弯曲（卷曲页）。"""
    out = remove_shadow(gray)
    quad, conf = detect_page_quad(out)
    if quad is not None and conf >= min_quad_conf:
        return _warp_to_rect(out, quad)
    if _is_curved_page(out):
        dewarped = dewarp_page(out)
        if dewarped is not None:
            return dewarped
    return out
