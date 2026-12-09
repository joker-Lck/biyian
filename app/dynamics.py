"""书写状态与书写环境参考分析（笔迹动力学开源指标）——推测性提示，不是检测结论。

状态指标：颤抖迹象（轮廓高频抖动）、迟疑停顿（墨点/顿笔）、运笔流畅度、
笔压变化、伪装/慢写倾向（方向突变、字径不一、修饰碎片）。
环境指标：基线稳定度（支撑面）、书写工具类型提示、格线/布局、空间宽裕度、
字轴倾斜一致性（姿态提示）。

边界（贯穿输出）：
- 只描述笔迹动力学与画面条件的**客观特征**，不推断书写人生理/心理状态
- 图像质量不足时明确输出「证据不足」，不强行给提示
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as err:  # pragma: no cover
    raise RuntimeError("需要 opencv-python-headless：pip install opencv-python-headless") from err

STATE_PROMPT = """请观察图片中笔迹/签名的**书写状态特征**（笔迹动力学表现，不比对异同、不推断生理/心理状态）。

观察要点：
1. 颤抖迹象：笔画边缘是否见规律性细微抖动（注意与纸纹/图像噪声区分）
2. 迟疑停顿：起收笔墨点、顿笔、笔画中断与续笔错位
3. 运笔流畅度与速度感：笔画是否连贯挺拔，有无描摹、修饰、复写痕迹
4. 笔压与粗细变化：提按是否自然
5. 伪装/慢写倾向：字形是否僵硬、大小不一、倾斜不稳、笔顺异常

只输出 JSON（不要输出任何其他文字）：
{
  "tremor": "颤抖迹象观察，无则写未见",
  "hesitation": "迟疑停顿观察，无则写未见",
  "fluency": "流畅度/速度感观察",
  "pressure": "笔压/粗细变化观察",
  "disguise": "伪装或慢写迹象观察，无则写未见",
  "summary": "书写状态特征提示小结（只描述特征，不得推断书写人生理、心理或行为状态）",
  "confidence": "高/中/低"
}"""

ENV_PROMPT = """请观察图片中笔迹/签名的**书写环境与条件**提示（由画面客观线索推断，不是检测结论）。

观察要点：
1. 书写工具：圆珠笔/中性笔（细而匀）/钢笔（提按粗细变化）/铅笔（色浅质糙）/记号笔（粗而匀）
2. 书写支撑面：纸面是否平整、有无格线/栏格、基线是否平稳（不稳→可能手持或移动中书写）
3. 布局与空间：字距/行距是否局促或宽松（局促→可用空间受限）
4. 姿态提示：字轴倾斜是否一致（大幅不稳→姿势/支撑不稳定提示）

只输出 JSON（不要输出任何其他文字）：
{
  "tool": "书写工具类型提示及依据",
  "surface": "支撑面/格线观察",
  "layout": "空间与布局观察",
  "posture": "姿态提示",
  "summary": "书写环境与条件提示小结（须用'提示/疑似'措辞）",
  "confidence": "高/中/低"
}"""


def _decode(png_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("无法解码图片")
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray, img


def _binarize(gray: np.ndarray) -> np.ndarray:
    """自适应二值化 + 开运算去噪：照片光照不均下正确提取墨迹，滤除噪点碎斑。"""
    k = max(15, (min(gray.shape) // 8) | 1)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, k, 10)
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _indicator(value, level: str, note: str, toward: str = "") -> dict:
    return {"value": value, "level": level, "note": note, "toward": toward}


def _state_judgment(ind: dict) -> dict:
    """书写状态判定：就书写状态本身（正常/疑似非正常笔迹）给出结论。

    判定对象是笔迹表现出的书写状态（GB/T 37239—2018 第 7 章非正常笔迹排查口径），
    不推断书写人生理、心理或行为状态。
    """
    axes = (("disguise", "伪装/慢写"), ("tremor", "颤抖"), ("hesitation", "迟疑停顿/修饰"))
    strong = [(name, k) for k, name in axes if ind.get(k, {}).get("level") == "明显"]
    mild = [(name, k) for k, name in axes if ind.get(k, {}).get("level") == "轻微"]
    unsure = [(name, k) for k, name in axes if ind.get(k, {}).get("level") == "证据不足"]

    def _basis(keys):
        return "；".join(ind[k]["note"] for k in keys if ind.get(k, {}).get("note"))

    if len(unsure) == len(axes):
        return {"verdict": "证据不足，无法判定书写状态",
                "basis": "颤抖、迟疑停顿、伪装/慢写三项核心指标均证据不足（有效笔画或字组过少）"}
    if strong:
        marks = "、".join(n for n, _ in strong)
        verdict = (f"疑似非正常书写状态（{marks}等多项异常迹象并存）" if len(strong) >= 2
                   else f"疑似非正常书写状态（{marks}迹象）")
        return {"verdict": verdict, "basis": _basis([k for _, k in strong])}
    if mild:
        marks = "、".join(n for n, _ in mild)
        return {"verdict": f"书写状态基本正常，伴轻微{marks}迹象",
                "basis": _basis([k for _, k in mild])}
    if unsure:
        marks = "、".join(n for n, _ in unsure)
        return {"verdict": f"证据不足，难以判定书写状态（{marks}指标证据不足）",
                "basis": _basis([k for _, k in unsure])}
    extra = []
    if ind.get("fluency", {}).get("level") == "明显":
        extra.append("运笔流畅、速度感强")
    if ind.get("pressure", {}).get("level") == "明显":
        extra.append("笔压/粗细变化较明显")
    return {"verdict": "书写状态正常，未见伪装、慢写、颤抖、迟疑等非正常书写迹象",
            "basis": "；".join(extra) or "颤抖、迟疑停顿、伪装/慢写指标均未见异常"}


# ---------------------------------------------------------------- 样本可用性筛查

_SPEED_LEVEL = {"未见": 0, "轻微": 1, "明显": 2}


def _speed_of(state: dict | None) -> tuple[float | None, str | None]:
    """速度感：(平滑度, 程度)。平滑度越高→运笔越流畅、速度感越强。"""
    flu = ((state or {}).get("indicators") or {}).get("fluency") or {}
    val = flu.get("value")
    sm = val.get("smoothness") if isinstance(val, dict) else None
    return (float(sm) if sm is not None else None), flu.get("level")


def screen_sample(q_state: dict | None, s_state: dict | None) -> dict:
    """样本可用性筛查（对照检材）：该样本能否用于与检材比对。

    口径参照 GB/T 37239—2018 5.4.2.2（样本应与检材的书写模式、书写条件
    相同或相近）：
    - 无效：笔速过快/过慢（速度感明显强于/弱于检材）、样本伪装慢写迹象明显、
      样本颤抖/迟疑停顿迹象明显而检材未见（状态条件不相当）
    - 参考价值降低：速度或状态仅轻微差异
    - 可用：书写状态与检材相当
    判定对象是样本的比对可用性，不推断书写人生理、心理或行为状态。
    """
    reasons_bad: list[str] = []
    reasons_warn: list[str] = []

    q_sm, q_lv = _speed_of(q_state)
    s_sm, s_lv = _speed_of(s_state)

    def _fmt(sm):
        return f"{sm:.2f}" if sm is not None else "—"

    if (q_lv in _SPEED_LEVEL and s_lv in _SPEED_LEVEL
            and q_sm is not None and s_sm is not None):
        gap = s_sm - q_sm          # >0 → 样本速度感更强（更快）
        lv_gap = _SPEED_LEVEL[s_lv] - _SPEED_LEVEL[q_lv]
        if (lv_gap >= 2) or (lv_gap >= 1 and gap > 0.06) or (gap > 0.10):
            reasons_bad.append(
                f"笔速过快：样本速度感明显强于检材"
                f"（平滑度 样本 {_fmt(s_sm)} / 检材 {_fmt(q_sm)}）")
        elif (lv_gap <= -2) or (lv_gap <= -1 and gap < -0.06) or (gap < -0.10):
            reasons_bad.append(
                f"笔速过慢：样本速度感明显弱于检材"
                f"（平滑度 样本 {_fmt(s_sm)} / 检材 {_fmt(q_sm)}）")
        elif gap > 0.05:
            reasons_warn.append(
                f"样本笔速略快于检材（平滑度 样本 {_fmt(s_sm)} / 检材 {_fmt(q_sm)}）")
        elif gap < -0.05:
            reasons_warn.append(
                f"样本笔速略慢于检材（平滑度 样本 {_fmt(s_sm)} / 检材 {_fmt(q_sm)}）")
    else:
        reasons_warn.append("书写状态证据不足（速度感无法测量），可用性筛查受限")

    s_ind = (s_state or {}).get("indicators") or {}
    q_ind = (q_state or {}).get("indicators") or {}
    d = s_ind.get("disguise") or {}
    if d.get("level") == "明显":
        reasons_bad.append(f"样本书写状态异常：伪装/慢写迹象明显（{d.get('note', '')}）")
    elif d.get("level") == "轻微":
        reasons_warn.append("样本有轻微伪装/慢写迹象")
    for key, name in (("tremor", "颤抖"), ("hesitation", "迟疑停顿")):
        s_lv2 = (s_ind.get(key) or {}).get("level")
        q_lv2 = (q_ind.get(key) or {}).get("level")
        if s_lv2 == "明显" and q_lv2 != "明显":
            reasons_bad.append(f"样本{name}迹象明显而检材未见，书写条件不相当")
        elif s_lv2 == "轻微" and q_lv2 == "未见":
            reasons_warn.append(f"样本有轻微{name}迹象而检材未见")

    if reasons_bad:
        verdict = "无效"
    elif reasons_warn:
        verdict = "参考价值降低"
    else:
        verdict = "可用"
    return {"verdict": verdict, "reasons": reasons_bad + reasons_warn}


def _remove_ruled(gray: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """从墨迹掩膜中剔除近水平格线（格线属环境线索，不是笔画）。"""
    edges = cv2.Canny(gray, 50, 150)
    h, w = gray.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40,
                            minLineLength=int(w * 0.35), maxLineGap=30)
    if lines is None:
        return bw
    out = bw.copy()
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if abs(y2 - y1) <= max(6, 0.15 * abs(x2 - x1)):
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), 0, thickness=11)
    return out


def _components(bw: np.ndarray, min_area: int | None = None):
    h, w = bw.shape
    if min_area is None:
        min_area = max(60, int(0.0004 * h * w))  # 按图幅滤噪（照片噪点碎斑）
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    for i in range(1, n):
        x, y, w_, h_, area = stats[i]
        if area < min_area or w_ < 4 or h_ < 4:
            continue
        aspect = max(w_, h_) / max(1, min(w_, h_))
        if aspect >= 5 and min(w_, h_) <= 18 and w_ >= h_:
            continue  # 近水平细长条=格线残留片段
        comps.append({"i": i, "bbox": (int(x), int(y), int(w_), int(h_)),
                      "area": int(area), "centroid": (float(cents[i][0]), float(cents[i][1]))})
    return labels, comps


def _char_groups(labels: np.ndarray, comps: list) -> list[np.ndarray]:
    """按空间邻近把笔画组件聚成「字」，返回每字的像素掩膜（用于字轴/字径统计）。"""
    if not comps:
        return []
    ws = sorted(c["bbox"][2] for c in comps)
    gap = max(12.0, 0.8 * float(ws[len(ws) // 2]))
    parent = list(range(len(comps)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(comps)):
        for b in range(a + 1, len(comps)):
            ax, ay, aw, ah = comps[a]["bbox"]
            bx, by, bw_, bh = comps[b]["bbox"]
            if (ax - gap < bx + bw_ and bx - gap < ax + aw
                    and ay - gap < by + bh and by - gap < ay + ah):
                parent[find(a)] = find(b)
    groups: dict[int, list] = {}
    for i in range(len(comps)):
        groups.setdefault(find(i), []).append(comps[i]["i"])
    out = []
    for idxs in groups.values():
        m = np.isin(labels, idxs)
        if m.sum() >= 50:
            out.append(m)
    return out


def _contour_metrics(mask: np.ndarray) -> tuple[float, float, float]:
    """单轮廓：粗糙度、曲率高频比、直挺度。"""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0, 0.0, 1.0
    c = max(cnts, key=lambda x: cv2.arcLength(x, True)).squeeze().astype(np.float64)
    if c.ndim != 2 or len(c) < 24:
        return 0.0, 0.0, 1.0
    k = 9
    kernel = np.ones(k) / k
    sx = np.convolve(np.r_[c[-k:, 0], c[:, 0], c[:k, 0]], kernel, "same")[k:-k]
    sy = np.convolve(np.r_[c[-k:, 1], c[:, 1], c[:k, 1]], kernel, "same")[k:-k]
    resid = np.hypot(c[:, 0] - sx, c[:, 1] - sy)
    rough = float(resid.mean())
    ang = np.unwrap(np.arctan2(np.gradient(sy), np.gradient(sx)))
    curv = np.gradient(ang)
    curv = curv - curv.mean()
    spec = np.abs(np.fft.rfft(curv * np.hanning(len(curv))))
    if spec[1:].sum() < 1e-9:
        hf = 0.0
    else:
        cut = max(2, len(spec) // 6)
        hf = float(spec[cut:].sum() / (spec[1:].sum() + 1e-9))
    path = float(cv2.arcLength(c.reshape(-1, 1, 2).astype(np.float32), False))
    chord = float(np.hypot(*(c[-1] - c[0]))) + 1e-6
    if chord < 1e-3:
        chord = path
    return rough, hf, float(min(3.0, path / chord))


def _stroke_widths(bw: np.ndarray, labels: np.ndarray, comps: list) -> list[float]:
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
    widths = []
    for c in comps:
        m = labels == c["i"]
        v = dt[m]
        if v.size:
            widths.append(float(v.max() * 2))
    return widths


def _pixel_widths(bw: np.ndarray) -> np.ndarray:
    """全部墨迹像素的局部笔画宽度（2×距离变换），反映提按粗细分布。"""
    core = cv2.erode(bw, np.ones((3, 3), np.uint8)) > 0
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
    v = dt[core]
    return (v * 2) if v.size else np.array([])


# ---------------------------------------------------------------- 书写状态

def analyze_state(png_bytes: bytes) -> dict:
    gray, _ = _decode(png_bytes)
    bw = _binarize(gray)
    labels, comps = _components(_remove_ruled(gray, bw))
    if len(comps) < 2:
        return {"indicators": {}, "summary": "有效笔画过少，书写状态提示证据不足",
                "confidence": "低",
                "judgment": {"verdict": "证据不足，无法判定书写状态",
                             "basis": "有效笔画过少（不足 2 个连通域）"}}
    ind: dict[str, dict] = {}

    # 颤抖：长轮廓粗糙度 + 曲率高频比
    roughs, hfs = [], []
    for c in comps:
        if c["bbox"][2] < 12 or c["bbox"][3] < 12:
            continue
        m = (labels == c["i"]).astype(np.uint8)
        r, hf, _ = _contour_metrics(m)
        if r > 0:
            roughs.append(r)
            hfs.append(hf)
    if len(roughs) >= 3:
        rough, hf = float(np.mean(roughs)), float(np.mean(hfs))
        tremor = min(1.0, rough / 2.2) * min(1.0, hf / 0.55)
        lvl = "明显" if tremor >= 0.62 else ("轻微" if tremor >= 0.38 else "未见")
        ind["tremor"] = _indicator(round(tremor, 3), lvl,
                                  f"轮廓粗糙度 {rough:.2f}px、曲率高频比 {hf:.2f}"
                                  f"（{len(roughs)} 条笔画均值；两者同时偏高→颤抖迹象）",
                                  "颤抖迹象")
    else:
        ind["tremor"] = _indicator(0.0, "证据不足", "长笔画不足 3 条，无法评估颤抖迹象",
                                  "颤抖迹象")

    # 迟疑：墨点（粗端头）+ 碎片占比
    widths = _stroke_widths(bw, labels, comps)
    blobs = 0
    if widths:
        med_w = float(np.median(widths))
        dt = cv2.distanceTransform(bw, cv2.DIST_L2, 3)
        for c in comps:
            m = labels == c["i"]
            local = dt[m]
            if local.size and local.max() > 1.45 * med_w and c["area"] < 25 * med_w ** 2:
                blobs += 1
    tiny = sum(1 for c in comps if c["area"] < 60)
    frag = tiny / len(comps)
    hes = min(1.0, blobs / 4.0) * 0.6 + min(1.0, frag / 0.35) * 0.4
    lvl = "明显" if hes >= 0.6 else ("轻微" if hes >= 0.32 else "未见")
    ind["hesitation"] = _indicator({"ink_blobs": blobs, "fragment_ratio": round(frag, 3)}, lvl,
                                   f"顿笔墨点 {blobs} 处、碎片笔画占比 {frag:.0%}"
                                   f"（墨点/碎片偏多→停顿或修饰痕迹）", "迟疑停顿/修饰")

    # 流畅度/速度感：轮廓平滑度（汉字连通域非单笔画，不做直挺度统计）
    roughs2 = []
    for c in comps:
        if c["bbox"][2] < 12 and c["bbox"][3] < 12:
            continue
        m = (labels == c["i"]).astype(np.uint8)
        r, _, _ = _contour_metrics(m)
        if r > 0:
            roughs2.append(r)
    rough = float(np.mean(roughs2)) if roughs2 else 0.0
    flu = 1.0 / (1.0 + rough)
    lvl = "明显" if rough <= 0.9 else ("轻微" if rough <= 1.7 else "未见")
    ind["fluency"] = _indicator({"smoothness": round(flu, 3), "roughness": round(rough, 2)}, lvl,
                                f"轮廓粗糙度均值 {rough:.2f}px、平滑度 {flu:.2f}"
                                f"（平滑→运笔流畅、速度感强；粗糙→曲折或描摹倾向）",
                                "运笔流畅/速度感")

    # 笔压/粗细：全墨迹逐像素宽度分布（连笔单字也可测提按变化）
    pw = _pixel_widths(bw)
    if pw.size >= 50:
        mean_w = float(pw.mean())
        cv_w = float(pw.std() / (mean_w + 1e-6))
        lvl = "明显" if cv_w >= 0.42 else ("轻微" if cv_w >= 0.25 else "未见")
        ind["pressure"] = _indicator(
            {"mean_width": round(mean_w, 2), "cv": round(cv_w, 3)}, lvl,
            f"笔画宽度均值 {mean_w:.1f}px、变化系数 {cv_w:.2f}"
            f"（变化大→提按明显；均匀→笔压稳定）", "笔压/粗细不匀")
    else:
        ind["pressure"] = _indicator({}, "证据不足", "墨迹像素不足", "笔压/粗细不匀")

    # 伪装/慢写倾向（字径/字轴按"字组"统计；单字诚实降级）
    disguise = 0.0
    parts = []
    gms = _char_groups(labels, comps)
    if len(gms) >= 3:
        sizes = []
        ang_vars = []
        for m in gms:
            ys, xs = np.where(m)
            sizes.append(float(max(xs.max() - xs.min(), ys.max() - ys.min())))
            if len(xs) >= 20:
                _, vecs = cv2.PCACompute(np.column_stack([xs, ys]).astype(np.float32),
                                         mean=None, maxComponents=1)
                a = abs(float(np.degrees(np.arctan2(vecs[0][1], vecs[0][0]))))
                ang_vars.append(a if a <= 90 else 180 - a)
        size_cv = float(np.std(sizes) / (np.mean(sizes) + 1e-6))
        disguise += min(1.0, size_cv / 0.55) * 0.4
        parts.append(f"字径变化系数 {size_cv:.2f}")
        if len(ang_vars) >= 3:
            spread = float(np.std(ang_vars))
            disguise += min(1.0, spread / 22.0) * 0.35
            parts.append(f"字轴离散 {spread:.1f}°")
        disguise += min(1.0, frag / 0.4) * 0.25
        lvl = "明显" if disguise >= 0.62 else ("轻微" if disguise >= 0.38 else "未见")
        ind["disguise"] = _indicator(
            round(disguise, 3), lvl,
            ("；".join(parts) or "特征不足") +
            "（字径不一、字轴不稳、碎片修饰偏多→伪装或慢写迹象）", "伪装/慢写迹象")
    else:
        ind["disguise"] = _indicator(
            {}, "证据不足",
            f"字组不足（{len(gms)} 个），单字无法评估字径/字轴一致性；"
            f"碎片笔画占比 {frag:.0%} 仅供参考", "伪装/慢写迹象")

    flags = [k for k, v in ind.items() if v["level"] in ("明显", "轻微")]
    summary = ("、".join(ind[k].get("toward") or k for k in flags) + " 有迹象"
               if flags else "未见明显异常状态特征")
    summary += "。以上为书写状态**特征提示**，不构成对书写人生理、心理或行为状态的判断。"
    conf = "中" if len([v for v in ind.values() if v["level"] == "证据不足"]) <= 2 else "低"
    return {"indicators": ind, "summary": summary, "confidence": conf,
            "judgment": _state_judgment(ind)}


# ---------------------------------------------------------------- 书写环境

def analyze_env(png_bytes: bytes) -> dict:
    gray, _ = _decode(png_bytes)
    bw = _binarize(gray)
    labels, comps = _components(_remove_ruled(gray, bw))
    if len(comps) < 2:
        return {"indicators": {}, "summary": "有效笔画过少，书写环境提示证据不足",
                "confidence": "低"}
    ind: dict[str, dict] = {}
    h, w = gray.shape

    # 工具类型
    core = cv2.erode(bw, np.ones((3, 3), np.uint8)) > 0
    core_gray = float(gray[core].mean()) if core.any() else 255.0
    pw = _pixel_widths(bw)
    mean_w = float(pw.mean()) if pw.size else 0.0
    width_cv = float(pw.std() / (mean_w + 1e-6)) if pw.size else 0.0
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ring = (cv2.dilate(bw, np.ones((5, 5), np.uint8)) > 0) & ~core
    soft = float(mag[ring].mean()) if ring.any() else 0.0
    hf = gray.astype(np.float32) - cv2.medianBlur(gray, 5).astype(np.float32)
    grain = float(hf[core].std()) if core.any() else 0.0
    heights = [c["bbox"][3] for c in comps]
    char_h = float(np.median(heights)) if heights else 1.0
    rel_w = mean_w / (char_h + 1e-6)
    if core_gray > 150 and grain > 6:
        tool = "铅笔类（色浅、质地粗糙）"
    elif rel_w >= 0.16 and width_cv < 0.3:
        tool = "记号笔类（粗而均匀）"
    elif pw.size >= 50 and width_cv >= 0.38:
        tool = "钢笔类（提按粗细变化明显）"
    elif rel_w <= 0.10:
        tool = "圆珠笔/中性笔类（细而均匀）"
    else:
        tool = "硬笔类（具体类型无法判断）"
    ind["tool"] = _indicator(tool, "轻微" if "无法判断" not in tool else "证据不足",
                            f"墨色灰度均值 {core_gray:.0f}、笔画宽/字高 {rel_w:.2f}、"
                            f"边缘锐度 {soft:.0f}、笔画内颗粒度 {grain:.1f}（提示性判断）",
                            "书写工具类型提示")

    # 基线/支撑面（需多字横向排布；单字或横向跨度不足时诚实降级）
    cents = [c["centroid"] for c in comps if c["bbox"][2] >= 10]
    char_w = float(np.median([c["bbox"][2] for c in comps])) or 1.0
    span = (max(c[0] for c in cents) - min(c[0] for c in cents)
            if len(cents) >= 2 else 0.0)
    if len(cents) < 5 or span < 2.5 * char_w:
        ind["baseline"] = _indicator(
            {}, "证据不足",
            f"有效组件 {len(cents)} 个、横向跨度 {span:.0f}px（字宽 {char_w:.0f}px）；"
            "单字或单行短文本无法拟合基线，基线/支撑面提示证据不足",
            "支撑面不稳/基线漂移")
    else:
        xs = np.array([c[0] for c in cents])
        ys = np.array([c[1] for c in cents])
        k1 = np.polyfit(xs, ys, 1)
        r1 = float(np.std(ys - np.polyval(k1, xs)))
        k2 = np.polyfit(xs, ys, 2)
        r2 = float(np.std(ys - np.polyval(k2, xs)))
        norm = r1 / (char_h + 1e-6)
        curve_gain = (r1 - r2) / (r1 + 1e-6)
        lvl = "明显" if norm >= 0.16 else ("轻微" if norm >= 0.08 else "未见")
        note = f"基线残差 {r1:.1f}px（字高 {char_h:.0f}px 归一 {norm:.2f}）"
        if curve_gain > 0.25:
            note += f"、二次弯曲增益 {curve_gain:.0%}（基线呈弧形）"
        note += "（基线不稳/呈弧形→疑似支撑面不稳或移动中书写）"
        ind["baseline"] = _indicator({"residual": round(r1, 2), "norm": round(norm, 3)},
                                    lvl, note, "支撑面不稳/基线漂移")

    # 格线：水平边缘投影 + 横向覆盖率校验（笔画行覆盖窄，格线行覆盖宽）
    edges = cv2.Canny(gray, 50, 150)
    rows = edges.sum(axis=1).astype(np.float32) / max(1, w)
    thr = 0.22 * float(rows.max()) if rows.max() > 0 else 1e9
    ruled = 0
    run_start = None
    for i, above in enumerate(rows > thr):
        if above:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and 2 <= i - run_start <= max(6, 0.06 * h):
                span = float((edges[run_start:i] > 0).any(axis=0).mean())
                if span >= 0.4:
                    ruled += 1
            run_start = None
    if run_start is not None and 2 <= h - run_start <= max(6, 0.06 * h):
        span = float((edges[run_start:] > 0).any(axis=0).mean())
        if span >= 0.4:
            ruled += 1
    lvl = "明显" if ruled >= 2 else ("轻微" if ruled == 1 else "未见")
    ind["ruled"] = _indicator(ruled, lvl,
                             f"检出长横线 {ruled} 条（≥2→格线纸/稿纸提示；0→白纸或无格线）",
                             "格线书写")

    # 空间布局（同基线：需多字排布）
    row: dict[int, list] = {}
    for c in comps:
        key = int(c["centroid"][1] // max(8, char_h * 0.6))
        row.setdefault(key, []).append(c["centroid"][0])
    gaps = []
    for xs_ in row.values():
        xs_.sort()
        gaps += [b - a for a, b in zip(xs_, xs_[1:]) if b - a > 2]
    if len(gaps) >= 4 and span >= 2.5 * char_w:
        med_gap = float(np.median(gaps))
        rel_gap = med_gap / (char_w + 1e-6)
        lvl = "明显" if rel_gap < 0.28 else ("轻微" if rel_gap < 0.5 else "未见")
        ind["space"] = _indicator(round(rel_gap, 3), lvl,
                                 f"字距/字宽 {rel_gap:.2f}（偏小→空间局促提示；宽裕→正常）",
                                 "空间局促")
    else:
        ind["space"] = _indicator(
            {}, "证据不足",
            "单字或组件过少，字距/空间提示证据不足", "空间局促")

    # 姿态：字轴一致性（按字组统计；单字的笔画方向天然各异，不能当字轴）
    gms = _char_groups(labels, comps)
    angs = []
    for m in gms:
        ys2, xs2 = np.where(m)
        if len(xs2) >= 20:
            _, vecs = cv2.PCACompute(np.column_stack([xs2, ys2]).astype(np.float32),
                                     mean=None, maxComponents=1)
            a = float(np.degrees(np.arctan2(vecs[0][1], vecs[0][0])))
            angs.append(a if a <= 90 else 180 - a)
    if len(angs) >= 3:
        spread = float(np.std(angs))
        lvl = "明显" if spread >= 16 else ("轻微" if spread >= 9 else "未见")
        ind["posture"] = _indicator(round(spread, 1), lvl,
                                   f"字轴离散 {spread:.1f}°（离散大→疑似姿势或支撑不稳定）",
                                   "姿势/支撑不稳")
    else:
        ind["posture"] = _indicator({}, "证据不足",
                                   f"字组不足（{len(angs)} 个），单字无法评估字轴一致性",
                                   "姿势/支撑不稳")

    flags = [k for k, v in ind.items() if v["level"] in ("明显", "轻微")]
    summary = ("；".join(f"{ind[k].get('toward') or k}（{ind[k]['note']}）" for k in flags[:3])
               if flags else "未见明显环境异常线索")
    summary += "。以上为画面线索的**推测性提示**，不是对实际书写环境的检测结论。"
    conf = "中" if len([v for v in ind.values() if v["level"] == "证据不足"]) <= 2 else "低"
    return {"indicators": ind, "summary": summary, "confidence": conf}
