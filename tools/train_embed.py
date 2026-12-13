"""本地深度风格嵌入训练：ResNet18 + ArcFace 度量学习（RTX GPU 可跑）。

数据源（二选一）：
1. --data-dir data/train_raw/<writer_id>/*.png：真实笔迹数据（每位书写人一个目录）；
2. 未提供时用内置字体渲染合成包（字体≈书写风格代理，仅用于打通流程与回归，
   不能代表真实笔迹判别力——真实校准仍需同人/异人金标准集）。

训练技巧：
- 输入走 features.prepare_gray 同管线（消除域漂移，训练/推理一致）；
- prepare 结果按文件缓存（--cache-dir），大数据集只预处理一次；
- P×K 采样保证 batch 内每位书写人 K 张；
- ArcFace 分类损失（三元组 max-pos 在孤立汉字上会坍缩，见 2026-12 消融）。

产出：data/models/embed_v1.pt（backbone+嵌入头）与评估（留出书写人 EER、AUC）。

用法：python tools/train_embed.py [--data-dir DIR] [--epochs 8] [--out data/models/embed_v1.pt]
"""
from __future__ import annotations

import argparse
import io
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402
from torchvision import models, transforms  # noqa: E402

from app import features as feat  # noqa: E402

IMG = 224
TEXTS = ["张伟", "李娜", "刘洋", "陈静", "王芳", "赵磊", "孙敏", "周杰",
         "吴倩", "郑爽", "冯刚", "蒋雯", "韩雪", "杨帆", "朱琳", "秦岚"]
FONTS = [
    "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simkai.ttf",
    "C:/Windows/Fonts/simfang.ttf", "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/STXINGKA.TTF",
    "C:/Windows/Fonts/STKAITI.TTF", "C:/Windows/Fonts/STZHONGS.TTF",
    "C:/Windows/Fonts/DENG.TTF", "C:/Windows/Fonts/simli.ttf",
    "C:/Windows/Fonts/msyhl.ttc", "C:/Windows/Fonts/STLITI.TTF",
]
TF = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])


def pil_to_model_input(img: Image.Image, cache_key: str | None = None):
    """与推理同管线：features.prepare_gray（PCA 摆正 + letterbox 灰度）→ 224 张量。

    训练/推理输入管线必须一致，否则域漂移会压扁嵌入判别力（实测 std 掉到 0.04）。
    cache_key 给定时把 prepare_gray 结果落盘复用（大数据集只预处理一次）。
    """
    if cache_key and Path(cache_key).exists():
        return TF(Image.open(cache_key))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    gray = feat.prepare_gray(buf.getvalue())
    out = Image.fromarray(gray)
    if cache_key:
        p = Path(cache_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        out.save(p)
    return TF(out)


class PKSampler(Sampler):
    """P×K 采样：每个 batch 取 P 位书写人 × K 张，保证三元组有有效正/负样本。"""

    def __init__(self, labels: list[int], p: int, k: int, n_batches: int, seed: int = 0):
        self.by_label: dict[int, list[int]] = {}
        for i, y in enumerate(labels):
            self.by_label.setdefault(y, []).append(i)
        self.classes = [y for y, idxs in self.by_label.items() if len(idxs) >= k]
        if len(self.classes) < 2:
            raise SystemExit(f"可采样书写人不足（{len(self.classes)}，需 ≥2 且每人 ≥{k} 张）")
        self.p = min(p, len(self.classes))
        self.k = k
        self.n_batches = n_batches
        self.rng = random.Random(seed)

    def __iter__(self):
        for _ in range(self.n_batches):
            picked = self.rng.sample(self.classes, self.p)
            batch = []
            for y in picked:
                batch.extend(self.rng.sample(self.by_label[y], self.k))
            self.rng.shuffle(batch)
            yield from batch

    def __len__(self):
        return self.n_batches * self.p * self.k


# ---------------------------------------------------------------- 数据

def domain_randomize(img: Image.Image, rng: random.Random | None = None) -> Image.Image:
    """域随机化：模拟手机拍摄/复印翻拍条件（几何+光度+压缩）。

    与 features.eval 的强增强互补——这里模拟**采集域差**（透视/径向/阴影/JPEG），
    而不是"再写一次"的类内书写变异。用于训练侧隐式域适应，
    避免扫描库训练的嵌入在手机拍摄件上漂移。
    """
    rng = rng or random.Random(0)
    im = img.convert("RGB")
    w, h = im.size
    # 1) 轻透视/仿射（模拟拍歪）
    if rng.random() < 0.7:
        max_dx = 0.06 * w
        max_dy = 0.04 * h
        coeffs = (
            1.0, rng.uniform(-0.04, 0.04), rng.uniform(-max_dx, max_dx),
            rng.uniform(-0.04, 0.04), 1.0, rng.uniform(-max_dy, max_dy),
        )
        im = im.transform((w, h), Image.Transform.AFFINE, coeffs,
                          resample=Image.Resampling.BICUBIC, fillcolor="white")
    # 2) 径向畸变近似（枕形/桶形：用缩放+柱面切变近似，成本低）
    if rng.random() < 0.4:
        s = rng.uniform(0.96, 1.04)
        nw, nh = max(8, int(w * s)), max(8, int(h * s))
        im2 = im.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (w, h), "white")
        canvas.paste(im2, ((w - nw) // 2, (h - nh) // 2))
        im = canvas
    # 3) 阴影条带 / 光照渐变
    if rng.random() < 0.5:
        arr = np.asarray(im).astype(np.float32)
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        if rng.random() < 0.5:  # 渐变
            arr = arr * (0.75 + 0.35 * yy if rng.random() < 0.5 else 1.1 - 0.3 * yy)
        else:  # 阴影带
            c = rng.uniform(0.25, 0.75)
            band = np.exp(-0.5 * ((yy - c) / rng.uniform(0.06, 0.15)) ** 2)
            arr = arr * (1.0 - 0.35 * band)
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    # 4) JPEG 压缩伪影
    if rng.random() < 0.5:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.choice([55, 70, 85]))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    return im


def render_font(font_path: str, text: str, seed: int, size: int = 96) -> Image.Image:
    rng = np.random.default_rng(seed)
    font = ImageFont.truetype(font_path, size)
    img = Image.new("RGB", (640, 200), (255, 255, 255))
    d = ImageDraw.Draw(img)
    x = 40.0
    for ch in text:
        d.text((x, 50 + float(rng.integers(-8, 9))), ch, fill=(20, 20, 30), font=font)
        bbox = d.textbbox((0, 0), ch, font=font)
        x += (bbox[2] - bbox[0]) + 14 + float(rng.integers(-4, 5))
    img = img.rotate(float(rng.uniform(-5, 5)), resample=Image.Resampling.BICUBIC, fillcolor="white")
    if rng.random() < 0.5:
        img = img.resize((int(img.width * 0.92), int(img.height * 0.92)),
                         Image.Resampling.BICUBIC).resize(img.size, Image.Resampling.BICUBIC)
    return img


class SynthWriterSet(Dataset):
    """字体渲染合成包：每个字体=一位「书写人」。"""

    def __init__(self, fonts: list[str], per_writer: int, seed: int = 0):
        self.items: list[tuple[Image.Image, int]] = []
        rng = random.Random(seed)
        for wi, f in enumerate(fonts):
            for k in range(per_writer):
                self.items.append((render_font(f, rng.choice(TEXTS), seed=seed * 10000 + wi * 100 + k), wi))

    @property
    def labels(self) -> list[int]:
        return [y for _, y in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        img, label = self.items[i]
        return pil_to_model_input(img), label


class FolderWriterSet(Dataset):
    """真实数据：data_dir/<writer_id>/*.png|jpg。缓存键=书写人/文件名。

    domain_aug=True 时对原始图做采集域随机化（透视/阴影/JPEG），并跳过灰度缓存
    （每次增强不同，缓存会锁死增强）。
    """

    def __init__(self, items: list[tuple[Path, int]], cache_dir: Path | None = None,
                 domain_aug: bool = False, seed: int = 0):
        self.items = items
        self.cache_dir = cache_dir
        self.domain_aug = domain_aug
        self._rng = random.Random(seed)

    @classmethod
    def from_dir(cls, data_dir: Path, cache_dir: Path | None = None,
                 domain_aug: bool = False) -> "FolderWriterSet":
        items: list[tuple[Path, int]] = []
        writers = sorted(p for p in data_dir.iterdir() if p.is_dir())
        for wi, wd in enumerate(writers):
            for f in sorted(wd.iterdir()):
                if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
                    items.append((f, wi))
        if not items:
            raise SystemExit(f"{data_dir} 下没有 <writer_id>/*.png 结构的数据")
        return cls(items, cache_dir, domain_aug=domain_aug)

    @property
    def labels(self) -> list[int]:
        return [y for _, y in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        p, label = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.domain_aug:
            img = domain_randomize(img, self._rng)
            return pil_to_model_input(img), label
        key = None
        if self.cache_dir is not None:
            key = str(self.cache_dir / f"w{label:04d}" / p.name.replace(p.suffix, ".png"))
        return pil_to_model_input(img, key), label


# ---------------------------------------------------------------- 模型与损失

class StyleEmbed(nn.Module):
    def __init__(self, dim: int = 128, pretrained: bool = True, arch: str = "resnet18"):
        super().__init__()
        if arch == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.backbone = models.resnet50(weights=weights)
        else:
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, dim)
        for name, p in self.backbone.named_parameters():
            if name.startswith(("conv1", "bn1", "layer1", "layer2")):
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), dim=1)


class ArcFace(nn.Module):
    """角度间隔分类头（训练期用；推理只留嵌入）。

    三元组 max-pos 损失在孤立汉字上会把全体嵌入压成一点（同类不同字像素差异过大），
    ArcFace 的类间竞争结构天然抗坍缩：全同向量的 CE = log n，梯度会主动推开。
    """

    def __init__(self, dim: int, n_classes: int, s: float = 30.0, m: float = 0.15):
        super().__init__()
        self.s, self.m = s, m
        self.W = nn.Parameter(torch.empty(dim, n_classes))
        nn.init.xavier_uniform_(self.W)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.W, dim=0)
        cos = (emb @ w).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos)
        one_hot = F.one_hot(labels, cos.shape[1]).to(cos.dtype)
        logits = cos * (1 - one_hot) + torch.cos(theta + self.m) * one_hot
        return F.cross_entropy(self.s * logits, labels)


@torch.no_grad()
def evaluate(model: StyleEmbed, ds: Dataset, device: str, n_pairs: int = 4000) -> dict:
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    embs, labels = [], []
    model.eval()
    for x, y in loader:
        embs.append(model(x.to(device)).cpu())
        labels.append(y)
    emb = torch.cat(embs)
    lab = torch.cat(labels).numpy()
    rng = np.random.default_rng(0)
    same_s, diff_s = [], []
    n = len(emb)
    for _ in range(n_pairs):
        i, j = rng.integers(0, n, 2)
        if i == j:
            continue
        s = float(torch.dot(emb[i], emb[j]))
        (same_s if lab[i] == lab[j] else diff_s).append(s)
    if not same_s or not diff_s:
        raise SystemExit("评估配对不足（同/异类都要有样本）")
    same_s = np.array(same_s)
    diff_s = np.array(diff_s)
    ths = np.linspace(-1, 1, 401)
    far = np.array([(diff_s >= t).mean() for t in ths])
    frr = np.array([(same_s < t).mean() for t in ths])
    eer = float(np.min(np.maximum(far, frr)))
    best = float(ths[int(np.argmin(np.maximum(far, frr)))])
    ranks = np.concatenate([same_s, diff_s])
    order = np.argsort(ranks)
    pos_ranks = np.where(order < len(same_s))[0]
    auc = float(pos_ranks.sum() - len(same_s) * (len(same_s) - 1) / 2) / (len(same_s) * len(diff_s))
    return {"eer": round(eer, 4), "threshold": round(best, 3),
            "auc": round(auc, 4), "n_same": len(same_s), "n_diff": len(diff_s),
            "same_mean": round(float(same_s.mean()), 3),
            "diff_mean": round(float(diff_s.mean()), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=Path("data/train_cache"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--pk-p", type=int, default=16)
    ap.add_argument("--pk-k", type=int, default=4)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--per-writer", type=int, default=40)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--arch", choices=["resnet18", "resnet50"], default="resnet18")
    ap.add_argument("--out", type=Path, default=Path("data/models/embed_v1.pt"))
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--domain-aug", action="store_true",
                    help="训练侧采集域随机化（透视/阴影/JPEG），模拟手机拍摄域差")
    ap.add_argument("--pairwise-finetune", action="store_true",
                    help="ArcFace 预训练后做同/异对二分类精调（直接优化验证目标）")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  torch={torch.__version__}")
    if device == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")

    if args.data_dir:
        full = FolderWriterSet.from_dir(args.data_dir, domain_aug=args.domain_aug)
        writers = sorted(set(full.labels))
        random.Random(0).shuffle(writers)
        cut = max(2, int(len(writers) * 0.75))
        train_w = set(writers[:cut])
        train_items = [it for it in full.items if it[1] in train_w]
        test_items = [it for it in full.items if it[1] not in train_w]
        # 训练标签重映射为 0..n-1（原始编号稀疏，ArcFace 类矩阵按连续编号）
        remap = {w: i for i, w in enumerate(sorted(train_w))}
        train_items = [(p, remap[y]) for p, y in train_items]
        train_ds = FolderWriterSet(train_items, args.cache_dir / "train",
                                   domain_aug=args.domain_aug)
        test_ds = FolderWriterSet(test_items, args.cache_dir / "test")
        print(f"真实数据：{len(full)} 张 / {len(writers)} 位书写人 → "
              f"训练 {len(train_w)} 人 {len(train_items)} 张，留出 {len(writers) - cut} 人 {len(test_items)} 张")
        if args.domain_aug:
            print("域随机化已启用（透视/阴影/JPEG，跳过灰度缓存）")
    else:
        fonts = [f for f in FONTS if Path(f).exists()]
        if len(fonts) < 6:
            raise SystemExit(f"字体不足（{len(fonts)}）且未提供 --data-dir")
        random.Random(0).shuffle(fonts)
        n_test = max(2, len(fonts) // 4)
        train_fonts, test_fonts = fonts[:-n_test], fonts[-n_test:]
        print(f"合成包：训练字体 {len(train_fonts)} 种 × {args.per_writer} 张，"
              f"留出字体 {len(test_fonts)} 种（书写人无关评估）")
        train_ds = SynthWriterSet(train_fonts, args.per_writer, seed=1)
        test_ds = SynthWriterSet(test_fonts, max(12, args.per_writer // 2), seed=2)

    model = StyleEmbed(dim=args.dim, pretrained=not args.no_pretrained, arch=args.arch).to(device)
    n_classes = len(set(train_ds.labels))
    head = ArcFace(args.dim, n_classes).to(device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    # 训练期几何增强（归一化后的白底=1.0）；评估不加
    aug = transforms.RandomAffine(degrees=3, translate=(0.05, 0.05),
                                  scale=(0.95, 1.05), fill=1.0)
    sampler = PKSampler(train_ds.labels, args.pk_p, args.pk_k, args.batches)
    loader = DataLoader(train_ds, batch_size=args.pk_p * args.pk_k,
                        sampler=sampler, num_workers=2, persistent_workers=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        total, nb = 0.0, 0
        for x, y in loader:
            x, y = aug(x).to(device), y.to(device)
            loss = head(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        sched.step()
        print(f"epoch {ep:2d}/{args.epochs}  arcface loss {total / max(1, nb):.4f}"
              f"  lr {sched.get_last_lr()[0]:.2e}")

    # ---- Pairwise 精调（可选）：同/异对二分类，直接优化验证目标 ----
    if args.pairwise_finetune:
        print("pairwise 精调：同/异对 BCE（ArcFace 之后，验证目标对齐）")
        model.train()
        pw_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
        emb_list, lab_list = [], []
        model.eval()
        with torch.no_grad():
            for x, y in pw_loader:
                emb_list.append(model(x.to(device)).cpu())
                lab_list.append(y)
        emb_all = torch.cat(emb_list)
        lab_all = torch.cat(lab_list).numpy()
        rng_pw = np.random.default_rng(1)
        pairs_a, pairs_b, pairs_y = [], [], []
        n = len(emb_all)
        for _ in range(min(8000, n * 4)):
            i, j = rng_pw.integers(0, n, 2)
            if i == j:
                continue
            pairs_a.append(i)
            pairs_b.append(j)
            pairs_y.append(1.0 if lab_all[i] == lab_all[j] else 0.0)
        if pairs_y:
            # 小型温度缩放 + 偏置的精调头（只调标度，不动主干，防过拟合）
            temp = nn.Parameter(torch.tensor(8.0))
            bias = nn.Parameter(torch.tensor(-2.0))
            opt_pw = torch.optim.Adam([temp, bias], lr=0.05)
            A = emb_all[pairs_a].to(device)
            B = emb_all[pairs_b].to(device)
            Y = torch.tensor(pairs_y, dtype=torch.float32, device=device)
            cos = F.cosine_similarity(A, B)
            for _ in range(80):
                logits = temp.clamp(0.1, 50) * cos + bias
                loss = F.binary_cross_entropy_with_logits(logits, Y)
                opt_pw.zero_grad()
                loss.backward()
                opt_pw.step()
            print(f"pairwise 精调完成：loss={float(loss):.4f}  "
                  f"temp={float(temp.clamp(0.1, 50)):.2f}  bias={float(bias):.2f}")
            # 把温度/偏置存进 checkpoint，推理时可用于分数校准先验
            pair_scale = float(temp.clamp(0.1, 50))
            pair_bias = float(bias)
        else:
            pair_scale, pair_bias = None, None
    else:
        pair_scale, pair_bias = None, None

    ev = evaluate(model, test_ds, device)
    print(f"评估（留出书写人）: EER={ev['eer']:.2%}  AUC={ev['auc']}  "
          f"同类均分 {ev['same_mean']} / 异类均分 {ev['diff_mean']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "dim": args.dim,
        "img_size": IMG,
        "arch": args.arch,
        "eval": ev,
        "pair_scale": pair_scale,
        "pair_bias": pair_bias,
        "domain_aug": args.domain_aug,
        "data": str(args.data_dir) if args.data_dir else "synthetic-fonts",
    }, args.out)
    print(f"已保存 {args.out}")


if __name__ == "__main__":
    main()
