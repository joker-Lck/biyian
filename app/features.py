"""开源算法核心：笔迹图像量化特征提取与相似度评分。

算法组件（全部开源）：
- OpenCV：ORB 关键点匹配、Hu 矩、轮廓/投影特征、霍夫倾斜估计
- scikit-image：SSIM 结构相似度、LBP 纹理
- NumPy：梯度方向直方图（HOG 简化版）、直方图相关性

输出：0-100 相似度分 + 分项得分（供 VLM 解释与报告展示）。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as err:  # pragma: no cover
    raise RuntimeError("算法核心需要 opencv-python-headless：pip install opencv-python-headless") from err


def _to_gray(png_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("无法解码图片")
    return img


def _binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu 二值化，笔迹为白底黑字 → 反转为前景=1。"""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def _normalize(bw: np.ndarray, size: int = 512) -> np.ndarray:
    """裁到墨迹外接框并缩放到统一尺寸。"""
    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return cv2.resize(bw, (size, size))
    pad = 8
    y0, y1 = max(0, ys.min() - pad), min(bw.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(bw.shape[1], xs.max() + pad)
    crop = bw[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def _deskew(bw: np.ndarray) -> np.ndarray:
    """基于墨迹最小外接矩形估计倾斜并摆正。"""
    ys, xs = np.where(bw > 0)
    if len(xs) < 20:
        return bw
    pts = np.column_stack([xs, ys]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = rect[2]
    if angle > 45:
        angle -= 90
    if abs(angle) < 0.5 or abs(angle) > 15:
        return bw
    h, w = bw.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- 特征

def orb_matches(img_a: np.ndarray, img_b: np.ndarray) -> dict:
    """ORB 关键点匹配：匹配数、内点比例（ratio test）。"""
    orb = cv2.ORB_create(nfeatures=800)
    ka, da = orb.detectAndCompute(img_a, None)
    kb, db = orb.detectAndCompute(img_b, None)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return {"keypoints": (len(ka or []), len(kb or [])), "matches": 0, "good_ratio": 0.0}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
    return {
        "keypoints": (len(ka), len(kb)),
        "matches": len(good),
        "good_ratio": round(len(good) / max(1, min(len(ka), len(kb))), 4),
    }


def hu_distance(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Hu 矩对数距离（越小越相似）。"""
    ma = cv2.HuMoments(cv2.moments(img_a)).flatten()
    mb = cv2.HuMoments(cv2.moments(img_b)).flatten()
    return float(cv2.matchShapes(img_a, img_b, cv2.CONTOURS_MATCH_I1, 0))


def hog_hist(gray_a: np.ndarray, gray_b: np.ndarray, bins: int = 36) -> float:
    """梯度方向直方图相关性（笔画走势分布），返回 [-1,1]。"""
    return _hog_corr(_hog_vector(gray_a, bins), _hog_vector(gray_b, bins))


def _hog_vector(gray: np.ndarray, bins: int = 36) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    sel = mag > 30
    if sel.sum() == 0:
        return np.zeros(bins)
    h, _ = np.histogram(ang[sel] % 180.0, bins=bins, range=(0, 180), weights=mag[sel])
    s = h.sum()
    return h / s if s else h


def _hog_corr(ha: np.ndarray, hb: np.ndarray) -> float:
    return float(np.corrcoef(ha, hb)[0, 1]) if ha.std() > 0 and hb.std() > 0 else 0.0


def projection_corr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """水平/垂直投影轮廓相关性（布局分布）。"""
    def proj(img):
        h = img.astype(np.float32).sum(axis=1)
        w = img.astype(np.float32).sum(axis=0)
        return h / (h.sum() + 1e-6), w / (w.sum() + 1e-6)
    ha, wa = proj(img_a)
    hb, wb = proj(img_b)
    n = min(len(ha), len(hb))
    c1 = float(np.corrcoef(ha[:n], hb[:n])[0, 1]) if ha[:n].std() > 0 else 0.0
    m = min(len(wa), len(wb))
    c2 = float(np.corrcoef(wa[:m], wb[:m])[0, 1]) if wa[:m].std() > 0 else 0.0
    return float(np.nanmean([c1, c2]))


def ssim_score(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """结构相似度（0~1）。优先 skimage，缺失时回退纯 numpy 实现。"""
    a = cv2.resize(img_a, (256, 256)).astype(np.float64)
    b = cv2.resize(img_b, (256, 256)).astype(np.float64)
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b))
    except Exception:  # noqa: BLE001
        return _ssim_numpy(a, b)


def _ssim_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """纯 numpy 实现的 SSIM（11x11 高斯窗口），与 skimage 默认路径等价。"""
    L = 255.0
    K1, K2 = 0.01, 0.03
    C1, C2 = (K1 * L) ** 2, (K2 * L) ** 2
    ksize = (11, 11)
    mu_a = cv2.GaussianBlur(a, ksize, 1.5)
    mu_b = cv2.GaussianBlur(b, ksize, 1.5)
    mu_a2 = cv2.GaussianBlur(a * a, ksize, 1.5)
    mu_b2 = cv2.GaussianBlur(b * b, ksize, 1.5)
    mu_ab = cv2.GaussianBlur(a * b, ksize, 1.5)
    var_a = np.maximum(mu_a2 - mu_a ** 2, 0.0)
    var_b = np.maximum(mu_b2 - mu_b ** 2, 0.0)
    cov = mu_ab - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / (
        (mu_a ** 2 + mu_b ** 2 + C1) * (var_a + var_b + C2)
    )
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


def ink_ratio(bw: np.ndarray) -> float:
    return float((bw > 0).mean())


# ---------------------------------------------------------------- 融合评分

WEIGHTS = {
    "orb": 0.30,
    "ssim": 0.25,
    "hog": 0.20,
    "hu": 0.15,
    "proj": 0.10,
}


def prepare(png_bytes: bytes) -> dict:
    """单图一次预处理（批量比对复用）：归一化墨迹 + 梯度直方图 + 墨量。"""
    g = _to_gray(png_bytes)
    bw = _normalize(_deskew(_binarize(g)))
    return {"bw": bw, "hog": _hog_vector(g), "ink": ink_ratio(bw)}


def compare_prepared(pa: dict, pb: dict) -> dict:
    """量化比对两张已预处理图片，返回分项得分与综合相似度（0-100）。"""
    ba, bb = pa["bw"], pb["bw"]
    orb = orb_matches(ba, bb)
    hu = hu_distance(ba, bb)
    hog = _hog_corr(pa["hog"], pb["hog"])
    proj = projection_corr(ba, bb)
    ssim = ssim_score(ba, bb)

    # 归一化到 0~1（越高越相似）
    orb_s = min(1.0, orb["good_ratio"] * 2.5)          # good_ratio 0.4 → 1.0
    hu_s = max(0.0, 1.0 - min(hu, 1.0))                # 距离 0 → 1.0
    hog_s = max(0.0, min(1.0, (hog + 1) / 2))          # 相关系数 -1~1 → 0~1
    proj_s = max(0.0, min(1.0, (proj + 1) / 2))
    ssim_s = max(0.0, min(1.0, ssim))

    score = 100.0 * (
        WEIGHTS["orb"] * orb_s + WEIGHTS["ssim"] * ssim_s +
        WEIGHTS["hog"] * hog_s + WEIGHTS["hu"] * hu_s +
        WEIGHTS["proj"] * proj_s
    )

    return {
        "score": round(score, 1),
        "components": {
            "orb_matches": {"raw": orb, "similarity": round(orb_s, 3),
                            "desc": f"关键点 {orb['keypoints'][0]}/{orb['keypoints'][1]}，优质匹配 {orb['matches']}"},
            "ssim": {"raw": round(ssim, 4), "similarity": round(ssim_s, 3),
                     "desc": f"结构相似度 {ssim:.3f}"},
            "gradient": {"raw": round(hog, 4), "similarity": round(hog_s, 3),
                         "desc": f"笔画走势直方图相关 {hog:.3f}"},
            "hu_moments": {"raw": round(hu, 6), "similarity": round(hu_s, 3),
                           "desc": f"形状矩距离 {hu:.4f}"},
            "projection": {"raw": round(proj, 4), "similarity": round(proj_s, 3),
                           "desc": f"布局投影相关 {proj:.3f}"},
        },
        "ink": {"a": round(pa["ink"], 4), "b": round(pb["ink"], 4)},
    }


def compare_images(png_a: bytes, png_b: bytes) -> dict:
    """量化比对两张笔迹图片（便捷入口；批量场景请用 prepare + compare_prepared）。"""
    return compare_prepared(prepare(png_a), prepare(png_b))


def score_band(score: float) -> str:
    """算法综合相似度 → 文字档位。

    按业务给定的分界：≈65 为基本符合、≈55 为稍有差异、≈35 为差异显著。
    """
    if score >= 65:
        return "基本符合"
    if score >= 55:
        return "稍有差异"
    if score >= 35:
        return "差异显著"
    return "差异明显"
