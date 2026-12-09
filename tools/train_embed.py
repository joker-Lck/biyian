"""本地深度风格嵌入训练：ResNet18 + batch-hard 三元组度量学习（RTX GPU 可跑）。

数据源（二选一）：
1. --data-dir data/train_raw/<writer_id>/*.png：真实笔迹数据（每位书写人一个目录）；
2. 未提供时用内置字体渲染合成包（字体≈书写风格代理，仅用于打通流程与回归，
   不能代表真实笔迹判别力——真实校准仍需同人/异人金标准集）。

产出：data/models/embed_v1.pt（backbone+嵌入头）与评估（同风格/异风格配对 EER、AUC）。
可选预训练权重从 download.pytorch.org 下载一次后缓存本地。

用法：python tools/train_embed.py [--data-dir DIR] [--epochs 10] [--out data/models/embed_v1.pt]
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
from torch.utils.data import DataLoader, Dataset  # noqa: E402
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


def pil_to_model_input(img: Image.Image):
    """与推理同管线：features.prepare（PCA 摆正 + letterbox 灰度）→ 224 张量。

    训练/推理输入管线必须一致，否则域漂移会压扁嵌入判别力（实测 std 掉到 0.04）。
    """
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    gray = feat.prepare(buf.getvalue())["gray"]
    return TF(Image.fromarray(gray))


# ---------------------------------------------------------------- 数据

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
    if rng.random() < 0.5:  # 笔画粗细扰动
        img = img.resize((int(img.width * 0.92), int(img.height * 0.92)),
                         Image.Resampling.BICUBIC).resize(img.size, Image.Resampling.BICUBIC)
    return img


class SynthWriterSet(Dataset):
    """字体渲染合成包：每个字体=一位「书写人」，同字不同种子/文本/扰动=其样本。"""

    def __init__(self, fonts: list[str], per_writer: int, seed: int = 0):
        self.items: list[tuple[Image.Image, int]] = []
        rng = random.Random(seed)
        for wi, f in enumerate(fonts):
            for k in range(per_writer):
                text = rng.choice(TEXTS)
                img = render_font(f, text, seed=seed * 10000 + wi * 100 + k)
                self.items.append((img, wi))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        img, label = self.items[i]
        return pil_to_model_input(img), label


class FolderWriterSet(Dataset):
    """真实数据：data_dir/<writer_id>/*.png|jpg，目录名=书写人。"""

    def __init__(self, data_dir: Path):
        self.items: list[tuple[Path, int]] = []
        writers = sorted(p for p in data_dir.iterdir() if p.is_dir())
        self.writers = [p.name for p in writers]
        for wi, wd in enumerate(writers):
            for f in sorted(wd.iterdir()):
                if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
                    self.items.append((f, wi))
        if not self.items:
            raise SystemExit(f"{data_dir} 下没有 <writer_id>/*.png 结构的数据")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        p, label = self.items[i]
        return pil_to_model_input(Image.open(p).convert("RGB")), label


# ---------------------------------------------------------------- 模型与损失

class StyleEmbed(nn.Module):
    def __init__(self, dim: int = 128, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, dim)
        for name, p in self.backbone.named_parameters():  # 冻结前两段
            if name.startswith(("conv1", "bn1", "layer1", "layer2")):
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), dim=1)


def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    d = torch.cdist(emb, emb, p=2)
    n = emb.shape[0]
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    not_self = ~torch.eye(n, dtype=torch.bool, device=emb.device)
    pos = d.masked_fill(~(same & not_self), float("-inf")).max(dim=1).values   # 最远正样本
    neg = d.masked_fill(same, float("inf")).min(dim=1).values                  # 最近负样本
    valid = torch.isfinite(pos) & torch.isfinite(neg)
    if not valid.any():
        return emb.sum() * 0.0
    return F.relu(pos[valid] - neg[valid] + margin).mean()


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
    # AUC（同类分数应更高）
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
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--per-writer", type=int, default=40)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--out", type=Path, default=Path("data/models/embed_v1.pt"))
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  torch={torch.__version__}")
    if device == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")

    if args.data_dir:
        full = FolderWriterSet(args.data_dir)
        print(f"真实数据：{len(full)} 张 / {len(full.writers)} 位书写人")
        n_w = len(full.writers)
        idx = list(range(len(full)))
        random.Random(0).shuffle(idx)
        cut = max(1, int(n_w * 0.75))
        train_ids = set(range(cut))
        train = [(full[i][0], full[i][1]) for i in idx if full[i][1] in train_ids]
        test = [(full[i][0], full[i][1]) for i in idx if full[i][1] not in train_ids]
        train_ds = _ListSet(train)
        test_ds = _ListSet(test)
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

    model = StyleEmbed(dim=args.dim, pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        total, nb = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = batch_hard_triplet(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        print(f"epoch {ep:2d}/{args.epochs}  triplet loss {total / max(1, nb):.4f}")

    ev = evaluate(model, test_ds, device)
    print(f"评估（留出书写人）: EER={ev['eer']:.2%}  AUC={ev['auc']}  "
          f"同类均分 {ev['same_mean']} / 异类均分 {ev['diff_mean']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "dim": args.dim,
        "img_size": IMG,
        "eval": ev,
        "data": str(args.data_dir) if args.data_dir else "synthetic-fonts",
    }, args.out)
    print(f"已保存 {args.out}")


class _ListSet(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, label = self.items[i]
        return pil_to_model_input(img), label


if __name__ == "__main__":
    main()
