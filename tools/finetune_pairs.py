"""配对微调：把嵌入直接拧到「同字验证」任务上。

- 正对 = 同一图像的两次独立强增强（tools/eval_verify.strong_aug，与评测同分布）；
- 负对 = 不同书写人写同一个字（硬负例，真实）；
- 损失 = 余弦三元组（锚, 正, 负）+ λ·ArcFace（保持书写人结构，防过拟合增强不变性）；
- 只用训练书写人（与 train_embed / eval_verify 相同的 75% 划分），评测书写人不进训练。

用法：python tools/finetune_pairs.py [--init data/models/embed_v1.pt] [--epochs 15]
"""
from __future__ import annotations

import argparse
import io
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from tools.eval_verify import strong_aug  # noqa: E402
from tools.train_embed import ArcFace, StyleEmbed, pil_to_model_input  # noqa: E402


def load_train_chars(data_dir: Path, parquet_dir: Path, n_common: int = 300):
    """训练书写人 × 共享字表（parquet 全量；train_raw 每人只有 100 字，双字负例凑不出）。"""
    import pyarrow.parquet as pq
    dirs = sorted(d for d in data_dir.iterdir() if d.is_dir())
    labels = list(range(len(dirs)))
    random.Random(0).shuffle(labels)
    cut = max(2, int(len(dirs) * 0.75))
    train_ids = set()
    for i, d in enumerate(dirs):
        if i < cut and d.name.startswith("w") and d.name[1:].isdigit():
            train_ids.add(int(d.name[1:]))
    by_writer: dict[int, dict[str, bytes]] = defaultdict(dict)
    for fp in sorted(parquet_dir.glob("*.parquet")):
        t = pq.read_table(str(fp), columns=["image", "character", "writer_id"])
        for img, ch, w in zip(t.column("image").to_pylist(),
                              t.column("character").to_pylist(),
                              t.column("writer_id").to_pylist()):
            w = int(w)
            if w in train_ids and img and img.get("bytes"):
                by_writer[w].setdefault(str(ch), img["bytes"])
    cnt: dict[str, int] = defaultdict(int)
    for wm in by_writer.values():
        for ch in wm:
            cnt[ch] += 1
    common = sorted((c for c, n in cnt.items() if n >= len(by_writer) // 2),
                    key=lambda c: -cnt[c])[:n_common]
    print(f"parquet 训练书写人 {len(by_writer)} 位 / 共享字 {len(common)} 个")
    return by_writer, common


class PairBatcher:
    """按批产出 (锚, 负例)：锚=同人 n 字行，负=同字串异人（硬负例）；n∈{1,2,3}。"""

    def __init__(self, by_writer, common, batch: int, n_batches: int, seed: int = 0):
        self.by_writer = by_writer
        self.common = common
        self.writers = list(by_writer)
        self.batch = batch
        self.n_batches = n_batches
        self.rng = random.Random(seed)

    def compose(self, need: list[str], writer: int) -> Image.Image | None:
        wm = self.by_writer.get(writer) or {}
        if any(c not in wm for c in need):
            return None
        imgs = [Image.open(io.BytesIO(wm[c])).convert("RGB") for c in need]
        gap = self.rng.randint(4, 18)
        w = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
        h = max(i.height for i in imgs)
        canvas = Image.new("RGB", (w, h + self.rng.randint(0, 8)), "white")
        x = 0
        for im in imgs:
            canvas.paste(im, (x, (h - im.height) // 2 + self.rng.randint(-3, 3)))
            x += im.width + gap
        return canvas

    def batches(self):
        for _ in range(self.n_batches):
            rows = []
            for _ in range(self.batch):
                n_c = self.rng.choice([1, 2, 3])
                need1 = self.rng.sample(self.common, n_c)
                need2 = self.rng.sample(self.common, n_c)
                if sorted(need1) == sorted(need2):
                    continue
                w = self.rng.choice(self.writers)
                ws2 = [x for x in self.writers if x != w
                       and all(c in self.by_writer[x] for c in need1)]
                if not ws2:
                    continue
                w2 = self.rng.choice(ws2)
                rows.append((need1, need2, w, w2))
            if rows:
                yield rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/train_raw"))
    ap.add_argument("--parquet-dir", type=Path, default=Path("data/datasets/ms-olhwdb/data"))
    ap.add_argument("--init", type=Path, default=Path("data/models/embed_v1.pt"))
    ap.add_argument("--out", type=Path, default=Path("data/models/embed_v1.pt"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lamb", type=float, default=0.5, help="ArcFace 权重")
    ap.add_argument("--arch", choices=["resnet18", "resnet50"], default="resnet18")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_writer, common = load_train_chars(args.data_dir, args.parquet_dir)
    if len(by_writer) < 2:
        raise SystemExit("训练书写人不足")
    # 书写人标签重映射为连续编号
    wids = sorted(by_writer)
    remap = {w: i for i, w in enumerate(wids)}

    model = StyleEmbed(dim=128, pretrained=False, arch=args.arch).to(device)
    ck = torch.load(args.init, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    head = ArcFace(128, len(wids)).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    aug_rng = random.Random(1)
    batcher = PairBatcher(by_writer, common, args.batch, args.batches)

    def to_tensor(img: Image.Image, aug: bool) -> torch.Tensor:
        if aug:
            img = strong_aug(img, aug_rng)
        return pil_to_model_input(img)

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_tri, tot_ce, nb = 0.0, 0.0, 0
        for rows in batcher.batches():
            a_list, p_list, n_list, y_list = [], [], [], []
            for need1, need2, w, w2 in rows:
                anc_img = batcher.compose(need1, w)
                pos_img = batcher.compose(need2, w)      # 同人不同字串：纯风格正例
                neg_img = batcher.compose(need1, w2)     # 同字串异人：硬负例
                if anc_img is None or pos_img is None or neg_img is None:
                    continue
                a_list.append(to_tensor(anc_img, aug=True))
                p_list.append(to_tensor(pos_img, aug=True))
                n_list.append(to_tensor(neg_img, aug=True))
                y_list.append(remap[w])
            if len(a_list) < 2:
                continue
            anc = torch.stack(a_list)
            pos = torch.stack(p_list)
            neg = torch.stack(n_list)
            y = torch.tensor(y_list, device=device)
            e_a = model(anc.to(device))
            e_p = model(pos.to(device))
            e_n = model(neg.to(device))
            d_ap = 1 - (e_a * e_p).sum(dim=1)
            d_an = 1 - (e_a * e_n).sum(dim=1)
            tri = F.relu(d_ap - d_an + 0.2).mean()
            ce = head(e_a, y)
            loss = tri + args.lamb * ce
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_tri += float(tri.detach())
            tot_ce += float(ce.detach())
            nb += 1
        sched.step()
        print(f"epoch {ep:2d}/{args.epochs}  triplet {tot_tri / max(1, nb):.4f}  "
              f"arcface {tot_ce / max(1, nb):.4f}  lr {sched.get_last_lr()[0]:.2e}")
        if ep % 5 == 0 or ep == args.epochs:
            torch.save({"state_dict": model.state_dict(), "dim": 128, "img_size": 224,
                        "arch": args.arch,
                        "data": "pair-finetuned-composed:" + str(args.parquet_dir)}, args.out)
            print(f"  [checkpoint] 已保存 {args.out}")


if __name__ == "__main__":
    main()
