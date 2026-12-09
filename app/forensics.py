"""检材载体与形成方式分析：原件 / 复印件 / 翻拍件 / 电子合成或粘贴 甄别（开源 CV 指标）。

指标（全部开源、可复算）：
- halftone：FFT 周期峰 → 复印/印刷网纹
- edge_width：笔画边缘灰度过渡带宽度 → 原件墨迹渐变 vs 复印/打印硬边
- midtone：边缘过渡带中间调占比 → 复印二值化丢失灰阶
- texture：背景高频残差 → 纸张纤维纹理是否保留
- illum：背景亮度平面梯度 → 扫描仪均匀光 vs 翻拍不均匀光
- block_inconsistency：分块噪声/边缘密度离群簇 → 电子粘贴/合成区域
- ink_clusters：墨迹颜色聚类分离 → 不同来源墨色拼合

输出为「特征提示」而非结论：图像质量不足时明确输出「证据不足」。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as err:  # pragma: no cover
    raise RuntimeError("需要 opencv-python-headless：pip install opencv-python-headless") from err

VERDICTS = ("原件特征为主", "复印件特征为主", "翻拍件特征为主", "电子合成或粘贴迹象", "证据不足")

FORMATION_PROMPT = """请仔细观察图片中笔迹/签名的**载体与形成方式**特征（不是比对笔迹异同）。

观察要点：
1. 载体：纸张纹理/纤维是否可见、有无格线/印刷底纹、背景光照是否均匀
2. 墨迹：是笔墨（有浓淡/洇染/笔压粗细变化）还是碳粉/打印（均匀、颗粒、边缘生硬）
3. 笔画边缘：自然墨迹的边缘渐变 vs 复印/扫描的硬边、光晕、网点
4. 复制痕迹：半色调网点/扫描网纹、翻拍畸变/阴影/摩尔纹
5. 合成痕迹：局部区域清晰度/噪声/颜色与整体不一致（如粘贴的签名）

只输出 JSON（不要输出任何其他文字）：
{
  "carrier": "载体观察（纸张/光照/底纹）",
  "ink": "墨迹或碳粉/打印特征观察",
  "edge": "笔画边缘形态观察",
  "replication": "复制/翻拍痕迹观察，无则写未见",
  "composite": "合成/粘贴痕迹观察，无则写未见",
  "conclusion": "原件特征为主/复印件特征为主/翻拍件特征为主/电子合成或粘贴迹象/证据不足 之一",
  "reason": "判断依据（具体到可见特征）",
  "confidence": "高/中/低"
}"""


def _decode(png_bytes: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("无法解码图片")
    if img.ndim == 2:
        return img, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return gray, rgb


def _binarize(gray: np.ndarray) -> np.ndarray:
    """自适应二值化 + 开运算去噪：照片光照不均（暗角/渐变）下也能正确提取墨迹。"""
    k = max(15, (min(gray.shape) // 8) | 1)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, k, 10)
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _indicator(value: float | str, level: str, note: str, toward: str = "") -> dict:
    return {"value": value, "level": level, "note": note, "toward": toward}


def _level_high_mid(v: float, hi: float, mid: float, inverse: bool = False) -> str:
    if inverse:
        v = -v
        hi, mid = -hi, -mid
    if v >= hi:
        return "明显"
    if v >= mid:
        return "轻微"
    return "未见"


# ---------------------------------------------------------------- 指标

def halftone_score(gray: np.ndarray) -> dict:
    """FFT 周期峰检测：复印/印刷半色调网纹在频域呈离散峰。

    用径向谱剖面归一化的峰值超出度，避免稀疏谱上「中位数≈0」导致比值爆炸。
    """
    h, w = gray.shape
    side = min(h, w, 512)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = gray[y0:y0 + side, x0:x0 + side].astype(np.float32)
    win = np.hanning(side)[:, None] * np.hanning(side)[None, :]
    spec = np.abs(np.fft.fftshift(np.fft.fft2(crop * win)))
    cy, cx = side // 2, side // 2
    yy, xx = np.mgrid[0:side, 0:side]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int32)
    max_r = side // 2
    prof = np.bincount(r.ravel(), spec.ravel(), minlength=max_r + 1)
    cnt = np.bincount(r.ravel(), minlength=max_r + 1)
    prof = prof / np.maximum(cnt, 1)
    lo, hi = side / 40.0, side / 2.5   # 周期 2.5~40 px
    band = (r >= lo) & (r <= hi)
    if band.sum() < 50 or prof[r[band]].max() <= 0:
        return _indicator(0.0, "证据不足", "图像过小，无法做频域网纹检测", "复制/印刷网纹")
    excess = spec[band] / (prof[r[band]] + 1e-9)
    ratio = float(np.percentile(excess, 99.7))
    # 独立谱峰聚类：规律网纹呈 ≥3 个点阵峰；笔画方向性只产生单向脊峰
    emap = spec / (prof[r] + 1e-9)
    peaks = (spec >= cv2.dilate(spec, np.ones((7, 7), np.uint8))) & band & (emap > 4)
    pys, pxs = np.where(peaks)
    clusters: list[tuple[float, float]] = []
    order = np.argsort(emap[pys, pxs])[::-1]
    for k in order:
        ang = float(np.degrees(np.arctan2(pys[k] - cy, pxs[k] - cx)) % 180)
        rad = float(r[pys[k], pxs[k]])
        if all(min(abs(ang - a), 180 - abs(ang - a)) > 22
               or abs(rad - rr) / (rr + 1e-6) > 0.18 for a, rr in clusters):
            clusters.append((ang, rad))
    n_peak = len(clusters)
    # JPEG 8×8 网格/传感器噪声也会产生谱峰：要求峰强（超出度）与点阵数同时达标
    if n_peak >= 4 and ratio >= 6:
        level = "明显"
    elif n_peak >= 3 and ratio >= 4:
        level = "轻微"
    else:
        level = "未见"
    return _indicator(round(ratio, 2), level,
                      f"频域峰值超出度 {ratio:.1f}、独立谱峰 {n_peak} 个"
                      "（强峰且≥4 个点阵峰→规律网纹，提示复印/印刷；"
                      "弱峰或单向峰可能来自 JPEG 网格/笔画方向性）",
                      "复制/印刷网纹")


def edge_width(gray: np.ndarray, bw: np.ndarray) -> dict:
    """笔画边缘灰度过渡带宽度（像素）：自然墨迹渐变宽，复印/打印硬边窄。"""
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    near = cv2.dilate(bw, np.ones((5, 5), np.uint8)) > 0
    far = cv2.erode(bw, np.ones((9, 9), np.uint8)) == 0
    band = near & far
    thr = float(np.percentile(mag[band], 96)) if band.any() else 1e9
    ys, xs = np.where(band & (mag >= max(thr, 8)))
    if len(xs) < 30:
        return _indicator(0.0, "证据不足", "边缘采样点不足", "复印件/打印硬边")
    step = 3
    widths = []
    for y, x in zip(ys[::max(1, len(ys) // 400)], xs[::max(1, len(xs) // 400)]):
        dy, dx = gy[y, x], gx[y, x]
        n = (dy ** 2 + dx ** 2) ** 0.5 + 1e-6
        dy, dx = dy / n, dx / n
        prof = [float(gray[int(np.clip(y + dy * t, 0, gray.shape[0] - 1)),
                           int(np.clip(x + dx * t, 0, gray.shape[1] - 1))])
                for t in range(-step * 2, step * 2 + 1)]
        lo, hi2 = min(prof), max(prof)
        if hi2 - lo < 25:
            continue
        a, b = lo + 0.1 * (hi2 - lo), lo + 0.9 * (hi2 - lo)
        inside = [i for i, v in enumerate(prof) if a <= v <= b]
        if inside:
            widths.append((max(inside) - min(inside) + 1) / 2.0)
    if len(widths) < 15:
        return _indicator(0.0, "证据不足", "有效边缘剖面不足", "复印件/打印硬边")
    mw = float(np.median(widths))
    level = "明显" if mw <= 1.6 else ("轻微" if mw <= 2.6 else "未见")
    return _indicator(round(mw, 2), level,
                      f"边缘过渡带中位宽 {mw:.1f}px（窄而齐→硬边，提示复印/打印；"
                      f"较宽且有变化→墨迹渐变，提示直接书写）", "复印件/打印硬边")


def midtone_ratio(gray: np.ndarray, bw: np.ndarray) -> dict:
    """边缘过渡带中间调占比：复印件二值化后中间调稀少。"""
    ring = cv2.dilate(bw, np.ones((5, 5), np.uint8)) > 0
    ring = ring & (cv2.erode(bw, np.ones((3, 3), np.uint8)) == 0)
    n = int(ring.sum())
    if n < 100:
        return _indicator(0.0, "证据不足", "笔画边缘像素不足", "墨迹浓淡渐变（原件）")
    vals = gray[ring]
    ratio = float(((vals > 60) & (vals < 190)).mean())
    level = "明显" if ratio >= 0.45 else ("轻微" if ratio >= 0.25 else "未见")
    return _indicator(round(ratio, 3), level,
                      f"边缘中间调占比 {ratio:.0%}（较高→墨迹浓淡渐变，提示直接书写；"
                      f"极低→阶调被压平，提示复制）", "墨迹浓淡渐变（原件）")


def texture_energy(gray: np.ndarray, bw: np.ndarray) -> dict:
    """背景高频残差：纸张纤维纹理能量（翻拍/原件可见，重度复制或纯数字生成弱）。"""
    bg = cv2.erode(bw, np.ones((11, 11), np.uint8)) == 0
    if bg.sum() < 2000:
        return _indicator(0.0, "证据不足", "背景区域不足", "纸张纹理（原件/翻拍可见）")
    hf = gray.astype(np.float32) - cv2.medianBlur(gray, 5).astype(np.float32)
    e = float(hf[bg].std())
    level = "明显" if e >= 3.0 else ("轻微" if e >= 1.5 else "未见")
    return _indicator(round(e, 2), level,
                      f"背景纹理能量 {e:.1f}（≥3 提示纸张纹理保留；<1.5 提示纹理被抹平）",
                      "纸张纹理（原件/翻拍可见）")


def illum_gradient(gray: np.ndarray, bw: np.ndarray) -> dict:
    """背景亮度平面梯度：翻拍光照不均，扫描仪/数字生成光照均匀。"""
    bg = cv2.erode(bw, np.ones((15, 15), np.uint8)) == 0
    ys, xs = np.where(bg)
    if len(xs) < 2000:
        return _indicator(0.0, "证据不足", "背景区域不足", "光照不均（翻拍）")
    idx = np.linspace(0, len(xs) - 1, min(4000, len(xs))).astype(int)
    ys, xs = ys[idx], xs[idx]
    A = np.column_stack([xs, ys, np.ones(len(xs))]).astype(np.float32)
    coef, *_ = np.linalg.lstsq(A, gray[ys, xs].astype(np.float32), rcond=None)
    g = float(np.hypot(coef[0], coef[1]))
    level = "明显" if g >= 0.10 else ("轻微" if g >= 0.04 else "未见")
    return _indicator(round(g, 4), level,
                      f"背景亮度梯度 {g:.3f} 灰阶/px（明显→光照不均，提示翻拍；"
                      f"极平→均匀光，提示扫描或数字生成）", "光照不均（翻拍）")


def block_inconsistency(gray: np.ndarray, bw: np.ndarray) -> dict:
    """分块离群检测：含墨块之间的噪声水平/边缘锐度不一致 → 粘贴/合成区域。

    只在含墨块之间比对；特征取噪声与锐度（与内容疏密无关），
    避免单字/单行内部笔画疏密差异被误判为拼合。
    """
    h, w = gray.shape
    bs = max(32, min(h, w) // 8)
    feats = []
    locs = []
    hf = gray.astype(np.float32) - cv2.medianBlur(gray, 5).astype(np.float32)
    ink = bw > 0
    ink_core = cv2.erode(bw, np.ones((3, 3), np.uint8)) > 0
    paper = cv2.erode(bw, np.ones((7, 7), np.uint8)) == 0
    for y in range(0, h - bs + 1, bs):
        for x in range(0, w - bs + 1, bs):
            sl = (slice(y, y + bs), slice(x, x + bs))
            if float(ink[sl].mean()) < 0.02:
                continue
            # 只比噪声底（纸面/墨迹各自的高频标准差）：与笔画疏密、粗细无关
            p_m = paper[sl]
            i_m = ink_core[sl]
            f_bg = float(hf[sl][p_m].std()) if p_m.sum() > 50 else float(hf[sl].std())
            f_ink = float(hf[sl][i_m].std()) if i_m.sum() > 50 else f_bg
            feats.append([f_bg, f_ink])
            locs.append((y, x))
    if len(feats) < 6:
        return _indicator({}, "证据不足", "含墨块不足，无法分块比对", "电子粘贴/合成")
    F = np.array(feats, dtype=np.float32)
    med = np.median(F, axis=0)
    mad = np.median(np.abs(F - med), axis=0) * 1.4826 + 1e-6
    z = np.abs(F - med) / mad
    out = (z > 3.0).sum(axis=1) >= 2
    ratio = float(out.mean())
    detail = {"outlier_blocks": int(out.sum()), "total_blocks": len(feats),
              "ratio": round(ratio, 3)}
    # 离群块需空间成簇：粘贴补丁是连续区域，笔画疏密差异呈散点
    cells = {(locs[i][0] // bs, locs[i][1] // bs) for i in np.where(out)[0]}
    seen: set = set()
    best: list = []
    for c0 in cells:
        if c0 in seen:
            continue
        stack, comp = [c0], []
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            comp.append(c)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (c[0] + dy, c[1] + dx)
                if nb in cells and nb not in seen:
                    stack.append(nb)
        if len(comp) > len(best):
            best = comp
    cluster_n = len(best)
    detail["largest_cluster"] = cluster_n
    if best:
        ys = [c[0] * bs for c in best]
        xs = [c[1] * bs for c in best]
        detail["bbox"] = [int(min(xs)), int(min(ys)),
                          int(max(xs) + bs), int(max(ys) + bs)]
    if ratio > 0.4:
        return _indicator(detail, "证据不足",
                          f"含墨块离群占比 {ratio:.0%} 过高，整体质量不均（可能为翻拍/低质），"
                          "合成判定证据不足", "电子粘贴/合成")
    if cluster_n >= 3 and ratio >= 0.12:
        level = "明显"
    elif cluster_n == 2 and ratio >= 0.06:
        level = "轻微"
    else:
        level = "未见"
    note = f"含墨块离群 {detail['outlier_blocks']}/{detail['total_blocks']}（噪声底维度），"
    if level != "未见":
        note += (f"最大连续簇 {cluster_n} 块，聚集区域 {detail.get('bbox')}"
                 "（局部连续离群→提示粘贴/合成可能）")
    else:
        note += (f"最大连续簇仅 {cluster_n} 块（散点分布→符合笔画疏密自然差异，"
                 "不判为拼合）")
    return _indicator(detail, level, note, "电子粘贴/合成")


def ink_clusters(rgb: np.ndarray | None, bw: np.ndarray) -> dict:
    """墨迹颜色聚类：两种分离墨色且空间上各自聚集 → 不同来源拼合提示。

    同一字内深浅不一（抗锯齿/光影）的两色在空间上交错，不判为拼合。
    """
    if rgb is None:
        return _indicator({}, "证据不足", "灰度图，无法做墨色分析", "不同来源墨色拼合")
    core = cv2.erode(bw, np.ones((3, 3), np.uint8)) > 0
    ys, xs = np.where(core)
    if len(xs) < 300:
        return _indicator({}, "证据不足", "墨迹像素不足", "不同来源墨色拼合")
    idx = np.linspace(0, len(xs) - 1, min(3000, len(xs))).astype(int)
    px = rgb[ys[idx], xs[idx]].astype(np.float32)
    pos = np.column_stack([ys[idx], xs[idx]]).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(px, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    sizes = np.bincount(labels, minlength=2) / len(labels)
    dist = float(np.linalg.norm(centers[0] - centers[1]))
    # 空间分离度：两簇质心距离 / 图像对角线
    c0 = pos[labels == 0].mean(axis=0) if (labels == 0).any() else pos.mean(axis=0)
    c1 = pos[labels == 1].mean(axis=0) if (labels == 1).any() else pos.mean(axis=0)
    diag = float(np.hypot(*bw.shape)) + 1e-6
    sep_ratio = float(np.linalg.norm(c0 - c1)) / diag
    detail = {"color_distance": round(dist, 1),
              "cluster_ratio": [round(float(s), 3) for s in sizes],
              "spatial_sep": round(sep_ratio, 3)}
    sep = dist >= 90 and sizes.min() >= 0.12 and sep_ratio >= 0.15
    near = dist >= 90 and sep_ratio < 0.15
    if sep:
        note = (f"墨迹呈两色（色距 {dist:.0f}，占比 {sizes[0]:.0%}/{sizes[1]:.0%}）"
                f"且空间上各自聚集（分离度 {sep_ratio:.2f}），"
                "提示可能为不同来源墨色拼合（如打印正文+另贴签名）")
        level = "明显"
    elif near:
        note = (f"墨色深浅有差异（色距 {dist:.0f}）但空间上交错分布，"
                "符合光影/抗锯齿/出墨不匀特征，不判为拼合")
        level = "未见"
    else:
        note = f"墨色基本单一（色距 {dist:.0f}），未见明显拼合"
        level = "未见"
    return _indicator(detail, level, note, "不同来源墨色拼合")


# ---------------------------------------------------------------- 汇总

def analyze(png_bytes: bytes) -> dict:
    """载体形成方式指标全量计算 → 指标表 + 判定提示 + 置信度。"""
    gray, rgb = _decode(png_bytes)
    bw = _binarize(gray)
    ink = float((bw > 0).mean())
    ind = {
        "halftone": halftone_score(gray),
        "edge_width": edge_width(gray, bw),
        "midtone": midtone_ratio(gray, bw),
        "texture": texture_energy(gray, bw),
        "illum": illum_gradient(gray, bw),
        "block": block_inconsistency(gray, bw),
        "ink_color": ink_clusters(rgb, bw),
    }
    if ink < 0.001:
        return {"indicators": ind, "verdict": "证据不足", "confidence": "低",
                "notes": ["未检出墨迹前景，无法分析载体形成方式"]}

    def s(name: str, key: str = "value") -> float:
        v = ind[name][key]
        return float(v) if isinstance(v, (int, float)) else 0.0

    halftone = min(1.0, s("halftone") / 8.0)
    if ind["halftone"]["level"] == "明显":
        halftone = 1.0
    elif ind["halftone"]["level"] == "轻微":
        halftone = max(halftone, 0.5)
    else:
        halftone = 0.0
    edge_hard = max(0.0, min(1.0, (2.8 - s("edge_width")) / 2.0))
    midtone_loss = max(0.0, min(1.0, (0.42 - s("midtone")) / 0.42))
    texture_loss = max(0.0, min(1.0, (2.2 - s("texture")) / 2.2))
    texture_keep = min(1.0, s("texture") / 3.5)
    midtone_keep = min(1.0, s("midtone") / 0.4)
    illum = min(1.0, s("illum") / 0.12)
    block_v = ind["block"]["value"]
    block_out = min(1.0, float(block_v.get("ratio", 0)) / 0.12) if isinstance(block_v, dict) else 0.0
    ink_sep = 1.0 if ind["ink_color"]["level"] == "明显" else 0.0

    copy_core = max(midtone_loss, edge_hard, texture_loss)
    copy_score = 0.3 * halftone + 0.28 * midtone_loss + 0.22 * edge_hard + 0.2 * texture_loss
    photo_score = 0.7 * illum + 0.3 * min(1.0, s("texture") / 8.0)  # 翻拍看光照不均+传感器噪声
    composite_score = 0.5 * block_out + 0.3 * ink_sep + 0.2 * edge_hard * ink_sep
    original_score = 0.35 * midtone_keep + 0.35 * texture_keep + 0.3 * (1 - halftone)
    scores = {"原件": original_score, "复印件": copy_score,
              "翻拍件": photo_score, "合成粘贴": composite_score}

    notes: list[str] = []
    top = max(scores, key=scores.get)
    margin = scores[top] - sorted(scores.values())[-2]
    block_v = ind["block"]["value"]
    cluster_n = int(block_v.get("largest_cluster", 0)) if isinstance(block_v, dict) else 0
    composite_strong = (ind["block"]["level"] == "明显"
                        and (ink_sep or cluster_n >= 4))
    if composite_strong and composite_score >= 0.45:
        verdict = "电子合成或粘贴迹象"
    elif copy_score >= 0.5 and copy_core >= 0.45:
        verdict = "复印件特征为主"
        if photo_score >= 0.5:
            notes.append("同时存在光照不均信号，不排除为复印件的翻拍")
    elif halftone >= 0.5 and copy_core < 0.45:
        verdict = "原件特征为主" if original_score >= 0.5 else "证据不足"
        notes.append("检出疑似网纹信号，但阶调/边缘/纹理不支持复制判定，"
                     "可能来自笔画方向性或图像自身频域特性")
    elif photo_score >= 0.5:
        verdict = "翻拍件特征为主"
    elif original_score >= 0.5:
        verdict = "原件特征为主"
    else:
        verdict = "证据不足"

    # 指标不足时降级
    weak = [k for k, v in ind.items() if v["level"] == "证据不足"]
    if len(weak) >= 4:
        verdict = "证据不足"
        notes.append("多数指标因图像质量/分辨率不足无法测量")
    confidence = "高" if margin >= 0.25 and len(weak) <= 1 else (
        "中" if margin >= 0.1 and len(weak) <= 2 else "低")
    if verdict == "证据不足":
        confidence = "低"
        notes.append("建议提供 300dpi 以上扫描件或微距原图（含空白纸面）后重新分析")

    return {"indicators": ind, "verdict": verdict, "confidence": confidence,
            "scores": {k: round(v, 3) for k, v in scores.items()}, "notes": notes}
