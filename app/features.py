"""算法核心 v2：配准 + 单字级结构比对 + 背景分布归一化（全部开源、可复算）。

相对 v1 的变化（2026-12 改造）：
- 预处理：墨迹 PCA 主轴摆正 + letterbox 保纵横比（替代拉伸 512×512，消除形变失真）；
- 比对：双向 ECC 配准后逐字对齐比对；全局 Hu 矩与投影长期饱和（0.97~1.00 / 0.87~0.95），
  移出主评分，由字级形体/结构与笔画宽度分布替代；
- 分项对「背景配对分布」做经验 CDF 归一化（app.calib），替代魔法缩放系数，天然去饱和；
- 对称性：raw 双向取均值后再归一化，交换检材/样本得分严格一致。

输出接口与 v1 兼容：prepare / compare_prepared / compare_images / score_band，
components 各分项含 similarity 与 desc（report/compare/rating 只依赖这两个字段）。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as err:  # pragma: no cover
    raise RuntimeError("算法核心需要 opencv-python-headless：pip install opencv-python-headless") from err

SIZE = 512
CHAR_PX = 64

# 分项权重（背景 CDF 归一化后的加权融合；deep_embed 为可选项，
# 缺模型/缺 torch 时融合权重按其余可用项自动归一化）
WEIGHTS = {
    "char_struct": 0.35,   # 单字形体/结构对齐度（替代饱和的 Hu/投影）
    "stroke": 0.15,        # 笔画宽度分布（笔痕/提按）
    "block_hog": 0.15,     # 分块运笔方向
    "texture_lbp": 0.10,   # 灰度纹理（二值化会丢掉的书写质感）
    "ssim": 0.15,          # 配准后全局结构
    "orb_matches": 0.10,   # 局部关键点（双向 ratio 取均值）
    "deep_embed": 0.15,    # 本地训练的深度风格嵌入（tools/train_embed.py，可选）
}

COMPONENT_LABELS = {
    "char_struct": "单字形体/结构",
    "stroke": "笔画宽度分布",
    "block_hog": "分块运笔方向",
    "texture_lbp": "灰度纹理",
    "ssim": "全局结构 SSIM",
    "orb_matches": "ORB 关键点匹配",
    "deep_embed": "深度风格嵌入",
}


def _to_gray(png_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("无法解码图片")
    return img


def _binarize(gray: np.ndarray) -> np.ndarray:
    """自适应二值化（Sauvola 优先，退化时 Otsu），前景=255。

    Sauvola 按局部均值/方差定阈值，阴影、淡墨、光照渐变下比全局 Otsu 稳；
    两图必须走同一参数，保证笔画宽度分布可比。
    """
    bw = _sauvola(gray)
    if bw is not None:
        return bw
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def _sauvola(gray: np.ndarray, k: float = 0.2, r: float = 128.0,
             window: int | None = None) -> np.ndarray | None:
    """Sauvola 局部自适应二值化（笔迹=前景 255）。失败返回 None。"""
    g = gray.astype(np.float32)
    h, w = g.shape
    win = window or max(15, (min(h, w) // 20) | 1)
    if win % 2 == 0:
        win += 1
    if win < 7:
        return None
    try:
        mean = cv2.boxFilter(g, ddepth=-1, ksize=(win, win), normalize=True,
                             borderType=cv2.BORDER_REFLECT)
        sqmean = cv2.boxFilter(g * g, ddepth=-1, ksize=(win, win), normalize=True,
                               borderType=cv2.BORDER_REFLECT)
        std = np.sqrt(np.maximum(sqmean - mean * mean, 0.0))
        thresh = mean * (1.0 + k * (std / r - 1.0))
        # 白底黑字：灰度低于阈值为墨迹 → 反转为前景
        bw = np.where(g < thresh, 255, 0).astype(np.uint8)
        if (bw > 0).mean() < 1e-4 or (bw > 0).mean() > 0.6:
            return None  # 参数失配，回退 Otsu
        return bw
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- 归一化

def _pca_angle(bw: np.ndarray) -> float:
    """墨迹点云主轴相对水平线的夹角（(-90, 90]，逐图确定性）。"""
    ys, xs = np.where(bw > 0)
    if len(xs) < 20:
        return 0.0
    pts = np.column_stack([xs, ys]).astype(np.float64)
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, int(np.argmax(eigvals))]
    angle = float(np.degrees(np.arctan2(v[1], v[0])))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return angle


def _rotate(img: np.ndarray, angle: float, binary: bool) -> np.ndarray:
    if abs(angle) < 0.3:
        return img
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    flags = cv2.INTER_NEAREST if binary else cv2.INTER_LINEAR
    border = cv2.BORDER_CONSTANT
    return cv2.warpAffine(img, M, (w, h), flags=flags, borderMode=border, borderValue=0 if binary else 255)


def _ink_bbox(bw: np.ndarray, pad: int = 6) -> tuple[int, int, int, int]:
    ys, xs = np.where(bw > 0)
    h, w = bw.shape
    if len(xs) == 0:
        return 0, 0, w, h
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1))


def _letterbox(img: np.ndarray, bbox: tuple[int, int, int, int], bg: int, size: int = SIZE) -> np.ndarray:
    """按墨迹外接框裁剪后等比缩放，居中贴到 size×size（不拉伸）。"""
    x0, y0, x1, y1 = bbox
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return np.full((size, size), bg, img.dtype)
    h, w = crop.shape
    scale = (size - 16) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size), bg, img.dtype)
    y_off, x_off = (size - nh) // 2, (size - nw) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
    return canvas


# ---------------------------------------------------------------- 字级切分

def _char_masks(bw: np.ndarray) -> list[np.ndarray]:
    """连通域按空间邻近聚成「字」，按 x 从左到右返回掩膜列表。"""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    h, w = bw.shape
    min_area = max(40, int(0.0003 * h * w))
    for i in range(1, n):
        x, y, w_, h_, area = stats[i]
        if area < min_area or w_ < 4 or h_ < 4:
            continue
        comps.append({"i": i, "bbox": (int(x), int(y), int(x + w_), int(y + h_)),
                      "cx": float(cents[i][0])})
    if not comps:
        return []
    ws = sorted(max(1, c["bbox"][2] - c["bbox"][0]) for c in comps)
    gap = max(10.0, 0.8 * float(ws[len(ws) // 2]))
    parent = list(range(len(comps)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(comps)):
        for b in range(a + 1, len(comps)):
            ax0, ay0, ax1, ay1 = comps[a]["bbox"]
            bx0, by0, bx1, by1 = comps[b]["bbox"]
            if (ax0 - gap < bx1 and bx0 - gap < ax1
                    and ay0 - gap < by1 and by0 - gap < ay1):
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(comps):
        groups.setdefault(find(i), []).append(c["i"])
    out = []
    for idxs in groups.values():
        m = np.isin(labels, idxs)
        if int(m.sum()) >= 50:
            ys, xs = np.where(m)
            out.append((float(xs.mean()), m))
    out.sort(key=lambda t: t[0])
    return [m for _, m in out]


def _char_boxes(masks: list[np.ndarray]) -> list[dict]:
    """每个字块的质心/尺寸/主轴角。"""
    boxes = []
    for m in masks:
        ys, xs = np.where(m)
        if len(xs) < 10:
            boxes.append({"cx": 0.0, "cy": 0.0, "w": 1.0, "h": 1.0, "axis": 0.0})
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        w = float(xs.max() - xs.min() + 1)
        h = float(ys.max() - ys.min() + 1)
        pts = np.column_stack([xs, ys]).astype(np.float64)
        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        v = eigvecs[:, int(np.argmax(eigvals))]
        axis = float(np.degrees(np.arctan2(v[1], v[0])))
        if axis > 90:
            axis -= 180
        elif axis <= -90:
            axis += 180
        boxes.append({"cx": cx, "cy": cy, "w": w, "h": h, "axis": axis})
    return boxes


def _align_chars(ba: list[dict], bb: list[dict]) -> list[tuple[int, int]]:
    """字序列对齐：等长按序 zip；不等长用 DTW（局部代价=位置+字径差）。"""
    na, nb = len(ba), len(bb)
    if na == 0 or nb == 0:
        return []
    if na == nb:
        return [(i, i) for i in range(na)]
    cost = np.zeros((na, nb))
    for i in range(na):
        for j in range(nb):
            dpos = abs(ba[i]["cx"] - bb[j]["cx"]) / 512.0 + abs(ba[i]["cy"] - bb[j]["cy"]) / 512.0
            dsize = abs(np.log((ba[i]["w"] + 1) / (bb[j]["w"] + 1)))
            cost[i, j] = dpos + dsize
    INF = float("inf")
    dp = np.full((na + 1, nb + 1), INF)
    bk = np.zeros((na + 1, nb + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            cands = (dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
            k = int(np.argmin(cands))
            dp[i, j] = cands[k] + cost[i - 1, j - 1]
            bk[i, j] = k
    pairs = []
    i, j = na, nb
    while i > 0 and j > 0:
        pairs.append((i - 1, j - 1))
        k = int(bk[i, j])
        if k == 0:
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


# ---------------------------------------------------------------- 分项 raw 值

def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b))
    except Exception:  # noqa: BLE001
        L, K1, K2 = 255.0, 0.01, 0.03
        C1, C2 = (K1 * L) ** 2, (K2 * L) ** 2
        ksize = (11, 11)
        mu_a = cv2.GaussianBlur(a, ksize, 1.5)
        mu_b = cv2.GaussianBlur(b, ksize, 1.5)
        var_a = np.maximum(cv2.GaussianBlur(a * a, ksize, 1.5) - mu_a ** 2, 0.0)
        var_b = np.maximum(cv2.GaussianBlur(b * b, ksize, 1.5) - mu_b ** 2, 0.0)
        cov = cv2.GaussianBlur(a * b, ksize, 1.5) - mu_a * mu_b
        m = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (var_a + var_b + C2))
        return float(np.clip(m.mean(), -1.0, 1.0))


def _hog_vector(gray: np.ndarray, bins: int = 36) -> np.ndarray:
    """梯度方向直方图（光照不变：相对阈值 + 幅值归一化）。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    if mag.max() <= 1e-6:
        return np.zeros(bins)
    sel = mag > 0.15 * float(mag.max())  # 相对阈值：阴影下整体幅值变低仍可选中笔画
    if sel.sum() == 0:
        return np.zeros(bins)
    w = mag[sel] / (float(mag[sel].mean()) + 1e-6)  # 幅值归一化：消除对比度差异
    h, _ = np.histogram(ang[sel] % 180.0, bins=bins, range=(0, 180), weights=w)
    s = h.sum()
    return h / s if s else h


def _hist_corr(ha: np.ndarray, hb: np.ndarray) -> float:
    if ha.std() == 0 or hb.std() == 0:
        return 0.0
    return float(np.corrcoef(ha, hb)[0, 1])


def _hog_grid(gray: np.ndarray, grid: int = 3) -> list[np.ndarray]:
    h, w = gray.shape
    out = []
    for gy in range(grid):
        for gx in range(grid):
            blk = gray[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid]
            out.append(_hog_vector(blk))
    return out


def _lbp_hist(gray: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """墨迹邻域的 8 邻域 LBP → 256 bin 直方图（排除空白背景主导）。"""
    g = gray.astype(np.int16)
    codes = np.zeros(g.shape, dtype=np.uint8)
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for k, (dy, dx) in enumerate(shifts):
        nb = np.roll(np.roll(g, dy, 0), dx, 1)
        codes |= ((g >= nb).astype(np.uint8) << k)
    mask = cv2.dilate(bw, np.ones((5, 5), np.uint8)) > 0
    sel = codes[mask]
    if sel.size == 0:
        return np.zeros(256)
    hist, _ = np.histogram(sel, bins=256, range=(0, 256))
    s = hist.sum()
    return hist.astype(np.float64) / s if s else hist.astype(np.float64)


def _pixel_widths(bw: np.ndarray) -> np.ndarray:
    core = cv2.erode(bw, np.ones((3, 3), np.uint8)) > 0
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
    v = dt[core]
    return (v * 2) if v.size else np.array([])


def _stroke_hist_sim(bw_a: np.ndarray, bw_b: np.ndarray) -> float:
    """笔画宽度直方图交集（0~1，越高越相似）。"""
    wa, wb = _pixel_widths(bw_a), _pixel_widths(bw_b)
    if wa.size < 20 or wb.size < 20:
        return 0.0
    bins = np.linspace(0, 24, 25)
    ha, _ = np.histogram(wa, bins=bins)
    hb, _ = np.histogram(wb, bins=bins)
    ha = ha / ha.sum()
    hb = hb / hb.sum()
    return float(np.minimum(ha, hb).sum())


def _orb_raw(bw_a: np.ndarray, bw_b: np.ndarray) -> float:
    """单向 ORB ratio test 优质匹配占比（双向在上层取均值）。"""
    orb = cv2.ORB_create(nfeatures=800)
    ka, da = orb.detectAndCompute(bw_a, None)
    kb, db = orb.detectAndCompute(bw_b, None)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < 0.75 * n.distance]
    return len(good) / max(1, min(len(ka), len(kb)))


def _crop_resize(mask: np.ndarray, size: int) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    m = (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).astype(np.uint8) * 255
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)


def _char_width_hist(mask: np.ndarray) -> np.ndarray:
    """单字笔画宽度直方图（笔痕/提按风格）。"""
    m = (mask.astype(np.uint8)) * 255
    core = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    v = (dt[core] * 2)
    if v.size < 10:
        return np.zeros(12)
    h, _ = np.histogram(v, bins=12, range=(0, 12))
    s = h.sum()
    return h.astype(np.float64) / s if s else h.astype(np.float64)


def _char_struct(ba_boxes: list[dict], ba_masks: list[np.ndarray],
                 bb_boxes: list[dict], bb_masks: list[np.ndarray]) -> float:
    """逐字形体（字径/字轴）+ 字内结构 SSIM + 笔画宽度风格，聚合 = 0.7 均值 + 0.3 最差 30%。

    SSIM 反映字形相似（同字天然高），笔画宽度分布反映运笔/笔痕风格——
    「同字异人」的判别主要靠后者。
    """
    pairs = _align_chars(ba_boxes, bb_boxes)
    if not pairs:
        return 0.0
    scores = []
    for i, j in pairs:
        ra, rb = ba_boxes[i], bb_boxes[j]
        ratio_w = min(ra["w"], rb["w"]) / max(ra["w"], rb["w"], 1.0)
        ratio_h = min(ra["h"], rb["h"]) / max(ra["h"], rb["h"], 1.0)
        d_axis = abs(ra["axis"] - rb["axis"])
        if d_axis > 90:
            d_axis = 180 - d_axis
        axis_s = 1.0 - min(d_axis, 45.0) / 45.0
        ca = _crop_resize(ba_masks[i], CHAR_PX)
        cb = _crop_resize(bb_masks[j], CHAR_PX)
        ssim_s = max(0.0, _ssim_gray(ca, cb))
        wh = _hist_corr(_char_width_hist(ba_masks[i]), _char_width_hist(bb_masks[j]))
        width_s = max(0.0, min(1.0, (wh + 1) / 2))
        scores.append(0.25 * float(np.sqrt(ratio_w * ratio_h)) + 0.25 * axis_s
                     + 0.35 * ssim_s + 0.15 * width_s)
    if not scores:
        return 0.0
    arr = np.array(scores)
    mean = float(arr.mean())
    k = max(1, int(np.ceil(len(arr) * 0.3)))
    worst = float(np.sort(arr)[:k].mean())
    return 0.7 * mean + 0.3 * worst


def _ecc_align(ref_gray: np.ndarray, mov: dict) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """把 mov 的灰度/二值/字块对齐到 ref 坐标系。ECC 失败时原样返回。"""
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    warp = np.eye(3, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            ref_gray.astype(np.float32) / 255.0, mov["gray"].astype(np.float32) / 255.0,
            warp, cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
    except Exception:  # noqa: BLE001
        return mov["gray"], mov["bw"], mov["char_masks"]
    h, w = ref_gray.shape
    gray_a = cv2.warpPerspective(mov["gray"], warp, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    bw_a = cv2.warpPerspective(mov["bw"], warp, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    masks = [cv2.warpPerspective(m.astype(np.uint8), warp, (w, h), flags=cv2.INTER_NEAREST) > 0
             for m in mov["char_masks"]]
    return gray_a, bw_a, masks


def _one_way(pa: dict, pb: dict) -> dict:
    """单向分项 raw（越高越相似）。配准 B→A 后在 A 的坐标系里比对。"""
    gray_b, bw_b, masks_b = _ecc_align(pa["gray"], pb)
    boxes_b = _char_boxes(masks_b)

    char_struct = _char_struct(pa["char_boxes"], pa["char_masks"], boxes_b, masks_b)
    stroke = _stroke_hist_sim(pa["bw"], bw_b)
    ga = _hog_grid(pa["gray"])
    gb = _hog_grid(gray_b)
    block_hog = float(np.mean([_hist_corr(x, y) for x, y in zip(ga, gb)]))
    texture = _hist_corr(_lbp_hist(pa["gray"], pa["bw"]), _lbp_hist(gray_b, bw_b))
    ssim = max(0.0, _ssim_gray(pa["bw"].astype(np.float64), bw_b.astype(np.float64)))
    orb = _orb_raw(pa["bw"], bw_b)
    return {"char_struct": char_struct, "stroke": stroke, "block_hog": block_hog,
            "texture_lbp": texture, "ssim": ssim, "orb_matches": orb}


def raw_pair(pa: dict, pb: dict) -> dict:
    """对称 raw：双向单向值取均值（交换输入结果严格一致）。"""
    ab = _one_way(pa, pb)
    ba = _one_way(pb, pa)
    out = {k: 0.5 * (ab[k] + ba[k]) for k in ab}
    try:
        from app import deep_embed
        if deep_embed.available():
            out["deep_embed"] = deep_embed.similarity(pa, pb)  # 余弦相似度天然对称
    except Exception:  # noqa: BLE001
        pass
    return out


# ---------------------------------------------------------------- 对外接口

def prepare_gray(png_bytes: bytes) -> np.ndarray:
    """轻量预处理：拍摄矫正 + 摆正 + letterbox 灰度（不含字块/纹理，供嵌入训练用）。"""
    from app.rectify import rectify
    g = rectify(_to_gray(png_bytes))
    bw = _binarize(g)
    angle = _pca_angle(bw)
    g = _rotate(g, angle, binary=False)
    bw = _rotate(bw, angle, binary=True)
    return _letterbox(g, _ink_bbox(bw), bg=255)


def prepare(png_bytes: bytes) -> dict:
    """单图一次预处理（批量比对复用）：拍摄矫正 + 摆正 + letterbox + 字块 + 质量指标。

    若输入字节带 EXIF（JPEG 直传），按机型粗档做镜头径向粗校正；
    经 imgprep 归一化的 PNG 无 EXIF 时跳过（上游已在元数据中记录机型）。
    """
    from app.rectify import rectify, read_exif_model
    raw = _to_gray(png_bytes)
    exif = read_exif_model(png_bytes)
    g = rectify(raw, exif=exif or None)
    bw = _binarize(g)
    angle = _pca_angle(bw)
    g = _rotate(g, angle, binary=False)
    bw = _rotate(bw, angle, binary=True)
    bbox = _ink_bbox(bw)
    gray = _letterbox(g, bbox, bg=255)
    bw_l = _letterbox(bw, bbox, bg=0)
    masks = _char_masks(bw_l)
    return {"gray": gray, "bw": bw_l,
            "char_masks": masks, "char_boxes": _char_boxes(masks),
            "ink": ink_ratio(bw_l),
            "quality": assess_quality(raw, gray, bw_l),
            "angle": round(float(angle), 2),
            "device": exif.get("device_model") or ""}


def assess_quality(raw: np.ndarray, gray: np.ndarray, bw: np.ndarray) -> dict:
    """采集质量门控指标：清晰度、墨迹占比、有效字块数。

    清晰度 = 墨迹邻域梯度能量（对平滑字体渲染/淡墨更公平，不用全局 Laplacian
    ——后者会把干净的抗锯齿字误判为模糊）。低质图不直接否决，由评级层降置信。
    """
    # 墨迹膨胀带上的梯度幅值均值（笔画边缘能量）
    mask = cv2.dilate((bw > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    edge_energy = float(mag[mask].mean()) if mask.any() else 0.0
    ink = ink_ratio(bw)
    n_chars = len(_char_masks(bw)) if bw is not None else 0
    # 经验阈值（512 letterbox、墨迹边缘梯度）：真实拍照约 15–60，模糊 <6
    if edge_energy >= 12.0:
        sharp = "清晰"
    elif edge_energy >= 5.0:
        sharp = "一般"
    else:
        sharp = "模糊"
    usable = sharp != "模糊" and ink >= 0.002
    return {
        "sharpness": round(edge_energy, 1),
        "sharp_level": sharp,
        "ink_ratio": round(ink, 4),
        "n_chars": n_chars,
        "usable": usable,
        "note": "" if usable else "图像模糊或墨迹过少，比对结果可靠性下降",
    }


def compare_prepared(pa: dict, pb: dict) -> dict:
    """量化比对两张已预处理图片，返回分项与综合相似度（0-100）。

    融合优先走 app.fusion（学习化权重 + Platt 概率）；无 fusion 模型时
    退回本模块 WEIGHTS 加权。score 始终为 0-100，decision 供评级层拒识。
    """
    from app.calib import to_similarity
    from app.fusion import fuse
    raw = raw_pair(pa, pb)
    sim = {k: to_similarity(k, v) for k, v in raw.items()}
    comps = {}
    for k in raw:
        label = COMPONENT_LABELS.get(k, k)
        comps[k] = {
            "raw": round(raw[k], 4),
            "similarity": round(sim[k], 3),
            "desc": f"{label} 原始 {raw[k]:.3f}（背景分位 {sim[k] * 100:.0f}%）",
        }
    fused = fuse(comps, WEIGHTS)
    w = {k: WEIGHTS[k] for k in raw}
    wsum = sum(w.values()) or 1.0
    return {
        "score": float(fused["score"]),
        "components": comps,
        "weights": {k: round(w[k] / wsum, 3) for k in raw},
        "ink": {"a": round(pa["ink"], 4), "b": round(pb["ink"], 4)},
        "fusion": fused,
        "decision": fused.get("decision", "uncertain"),
        "probability": fused.get("probability"),
        "quality": {
            "a": pa.get("quality") or {},
            "b": pb.get("quality") or {},
        },
    }


def compare_images(png_a: bytes, png_b: bytes) -> dict:
    """量化比对两张笔迹图片（便捷入口；批量场景请用 prepare + compare_prepared）。"""
    return compare_prepared(prepare(png_a), prepare(png_b))


def ink_ratio(bw: np.ndarray) -> float:
    return float((bw > 0).mean())


def score_band(score: float) -> str:
    """算法综合相似度 → 文字档位（阈值见 app.thresholds，可由校准脚本覆盖）。"""
    from app.thresholds import band_of
    return band_of(score)


def score_decision(score: float) -> dict:
    """综合相似度 → 档位 + 双阈值决策 + 是否边界存疑（供评级/报告）。"""
    from app.thresholds import band_of, decision_of, is_uncertain, bands
    t0, t1, t2 = bands()
    return {
        "score": round(float(score), 1),
        "band": band_of(score),
        "decision": decision_of(score),
        "uncertain": is_uncertain(score),
        "bands": {"basic": t0, "slight": t1, "significant": t2},
    }
