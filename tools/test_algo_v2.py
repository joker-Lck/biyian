"""算法 v2 回归测试：噪声底、对称性、去饱和、分离度。

用法：python tools/test_algo_v2.py（全部通过退出码 0）
"""
from __future__ import annotations

import io
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from app.features import compare_images, compare_prepared, prepare, score_band  # noqa: E402

BASE = Path(__file__).resolve().parent.parent / "demo" / "samples"


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load(name: str) -> bytes:
    return (BASE / name).read_bytes()


def _photo_distort(im: Image.Image, rng, perspective: bool = True,
                   shadow: bool = True) -> Image.Image:
    """模拟手机拍摄：透视（拍歪）+ 阴影/光照不均。"""
    import numpy as np
    arr = np.asarray(im.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]
    if perspective:
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dx, dy = w * 0.08, h * 0.06
        dst = np.float32([[rng.uniform(0, dx), rng.uniform(0, dy)],
                          [w - rng.uniform(0, dx), rng.uniform(0, dy * 0.5)],
                          [w - rng.uniform(0, dx * 0.5), h - rng.uniform(0, dy)],
                          [rng.uniform(0, dx * 0.5), h - rng.uniform(0, dy * 0.5)]])
        import cv2
        M = cv2.getPerspectiveTransform(pts, dst)
        arr = cv2.warpPerspective(arr, M, (w, h), borderValue=(255, 255, 255))
    if shadow:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = 1.0 - 0.45 * (xx / w) - 0.25 * (yy / h)  # 斜向渐变光
        blob = 1.0 - 0.35 * np.exp(-(((xx - w * 0.7) ** 2 + (yy - h * 0.3) ** 2)
                                     / (2 * (w * 0.25) ** 2)))  # 局部阴影
        arr = arr * (grad * blob)[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def test_noise_floor() -> None:
    """同一张图经常见采集扰动后自比对，新分数须 ≥ 95（v1 旋转 1° 仅 70.6）。"""
    src = _load("writer_a-检材.png")
    im = Image.open(io.BytesIO(src)).convert("RGB")
    base = prepare(src)
    rng = random.Random(3)
    cases = {
        "JPEG q=70": _png(Image.open(io.BytesIO(
            _jpeg_bytes(im, 70))).convert("RGB")),
        "旋转 1.0°": _png(im.rotate(1.0, resample=Image.Resampling.BICUBIC, fillcolor="white")),
        "旋转 -2.5°": _png(im.rotate(-2.5, resample=Image.Resampling.BICUBIC, fillcolor="white")),
        "缩放 0.85 往返": _png(im.resize(
            (max(32, int(im.width * 0.85)), max(32, int(im.height * 0.85))),
            Image.Resampling.LANCZOS).resize(im.size, Image.Resampling.BICUBIC)),
        "拍摄透视": _png(_photo_distort(im, rng, perspective=True, shadow=False)),
        "拍摄阴影": _png(_photo_distort(im, rng, perspective=False, shadow=True)),
        "拍摄综合": _png(_photo_distort(im, rng, perspective=True, shadow=True)),
    }
    for name, png in cases.items():
        score = compare_prepared(base, prepare(png))["score"]
        print(f"  噪声底 {name}: {score}")
        assert score >= 95.0, f"{name} 自比对 {score} < 95（噪声底未压住）"


def _jpeg_bytes(im: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def test_symmetry() -> None:
    """交换检材/样本得分差须 < 0.05（v1 差 0.8~1.8，可跨档）。"""
    qa, sa = _load("writer_a-检材.png"), _load("writer_a-样本1.png")
    qb, sb = _load("writer_a-检材.png"), _load("writer_b-样本1.png")
    for a, b, tag in [(qa, sa, "同人对"), (qb, sb, "异人对")]:
        d1 = compare_images(a, b)["score"]
        d2 = compare_images(b, a)["score"]
        print(f"  对称性 {tag}: {d1} vs {d2}（差 {abs(d1 - d2):.3f}）")
        assert abs(d1 - d2) < 0.05, f"{tag} 非对称：{d1} vs {d2}"


def test_desaturation() -> None:
    """同批不同配对之间，各分项 similarity 的 std 须 > 0.05（v1 Hu/投影近似常数）。"""
    names = ["writer_a-检材.png", "writer_a-样本1.png", "writer_a-样本2.png", "writer_b-样本1.png"]
    imgs = {n: prepare(_load(n)) for n in names}
    keys = None
    per_key: dict[str, list[float]] = {}
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            r = compare_prepared(imgs[na], imgs[nb])
            keys = list(r["components"].keys())
            for k in keys:
                per_key.setdefault(k, []).append(r["components"][k]["similarity"])
    for k, vals in per_key.items():
        std = float(np_std(vals))
        print(f"  去饱和 {k}: sim 值 {['%.2f' % v for v in vals]} std={std:.3f}")
        assert std > 0.05, f"{k} 饱和：std={std}"


def np_std(vals: list[float]) -> float:
    import statistics
    return statistics.pstdev(vals)


def test_separation() -> None:
    """同字同人均分 - 异人均分，不得低于 v1 的 3.3 分。"""
    q = _load("writer_a-检材.png")
    same = [compare_images(q, _load(n))["score"]
            for n in ["writer_a-样本1.png", "writer_a-样本2.png"]]
    cross = [compare_images(q, _load("writer_b-样本1.png"))["score"]]
    gap = sum(same) / len(same) - sum(cross) / len(cross)
    print(f"  分离度: 同人 {same} vs 异人 {cross}，差 {gap:.1f} 分（档位：{score_band(sum(same)/len(same))} / {score_band(sum(cross)/len(cross))}）")
    assert gap >= 3.3, f"分离度回退：{gap:.1f} < 3.3"


def main() -> None:
    for fn in (test_noise_floor, test_symmetry, test_desaturation, test_separation):
        print(f"[{fn.__name__}]")
        fn()
    print("全部通过")


if __name__ == "__main__":
    main()
