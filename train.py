"""Train / cross-validate the Group 776556 Image2GPS model.

Cross-validation (location-grouped folds from dataset/metadata.csv):
    python train.py --folds 0,1,2,3,4 --tag convnext_anchor
Final model on all photos (writes submission/model.pth):
    python train.py --folds all --tag final --save submission/model.pth

Each run writes results/<tag>/summary.json and, for CV runs,
results/<tag>/oof.csv (out-of-fold predictions for every photo).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "submission"))
import model as M  # noqa: E402  (the exact submission architecture)
from preprocess import load_upright_rgb  # noqa: E402

CACHE_SIZE = 256


# ----------------------------------------------------------------- data
def load_cache(meta: pd.DataFrame, data_dir: Path) -> torch.Tensor:
    """All photos upright, squashed to 256x256 uint8 [N,3,H,W] (same aspect
    distortion as the 224x224 test-time resize), cached on disk."""
    cache = data_dir / f"cache_{CACHE_SIZE}.pt"
    if cache.exists():
        blob = torch.load(cache)
        if blob["names"] == meta.file_name.tolist():
            return blob["images"]
    imgs = []
    for i, name in enumerate(meta.file_name):
        im = load_upright_rgb(data_dir / name).resize((CACHE_SIZE, CACHE_SIZE), Image.BICUBIC)
        imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
    images = torch.stack(imgs)
    torch.save({"names": meta.file_name.tolist(), "images": images}, cache)
    return images


class LowLight(torch.nn.Module):
    """Simulate dusk / night / overcast: darken with gamma, cool tint, sensor noise."""

    def __init__(self, p: float = 0.25) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # float [3,H,W] in [0,1]
        if random.random() > self.p:
            return x
        gain = random.uniform(0.25, 0.7)
        gamma = random.uniform(1.0, 1.8)
        tint = torch.tensor([random.uniform(0.85, 1.0), random.uniform(0.9, 1.0), 1.0]).view(3, 1, 1)
        x = (x.clamp(0, 1) ** gamma) * gain * tint
        x = x + torch.randn_like(x) * random.uniform(0.0, 0.03)
        return x.clamp(0, 1)


def make_transforms(aug: str):
    norm = v2.Normalize(mean=M.IMAGE_MEAN, std=M.IMAGE_STD)
    to_float = v2.ToDtype(torch.float32, scale=True)
    test_tf = v2.Compose([v2.Resize(M.IMAGE_SIZE, antialias=True), to_float, norm])
    if aug == "none":
        return test_tf, test_tf
    if aug == "basic":
        train_tf = v2.Compose([
            v2.RandomResizedCrop(M.IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25), antialias=True),
            v2.ColorJitter(0.3, 0.3, 0.2, 0.03),
            to_float, norm,
        ])
        return train_tf, test_tf
    train_tf = v2.Compose([  # "strong": robustness to the test set's distribution shifts
        v2.RandomResizedCrop(M.IMAGE_SIZE, scale=(0.5, 1.0), ratio=(0.75, 1.33), antialias=True),
        v2.RandomApply([v2.RandomAffine(degrees=8, translate=(0.03, 0.03))], p=0.5),
        v2.RandomApply([v2.RandomPerspective(distortion_scale=0.15, p=1.0)], p=0.25),
        v2.ColorJitter(0.4, 0.4, 0.35, 0.05),
        v2.RandomGrayscale(p=0.05),
        to_float,
        LowLight(p=0.25),
        v2.RandomApply([v2.GaussianBlur(kernel_size=9, sigma=(0.3, 2.5))], p=0.2),
        norm,
        v2.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    return train_tf, test_tf


def _seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


class AugDataset(torch.utils.data.Dataset):
    """Applies the (CPU-heavy) training augmentation inside DataLoader workers."""

    def __init__(self, images: torch.Tensor, idx: np.ndarray, tf) -> None:
        self.images, self.idx, self.tf = images, idx, tf

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        return self.tf(self.images[j]), j


# ----------------------------------------------------------------- robustness suite
def _gamma_gain(x, gamma, gain, noise=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = (x.float() / 255.0) ** gamma * gain
    if noise:
        y = y + torch.randn(y.shape, generator=g) * noise
    return (y.clamp(0, 1) * 255).round().to(torch.uint8)


def _fog(x, amount=0.45):
    y = x.float() * (1 - amount) + 200 * amount
    return y.round().clamp(0, 255).to(torch.uint8)


def _occlude(x, frac=0.3):
    y = x.clone()
    h, w = y.shape[-2:]
    oh, ow = int(h * frac ** 0.5 * 1.2), int(w * frac ** 0.5 / 1.2)
    y[:, h - oh:, (w - ow) // 2:(w + ow) // 2] = 90  # a person/car-sized block, lower centre
    return y


# Deterministic shifts applied to the uint8 [3,H,W] image before the test transform.
PERTURBATIONS = {
    "clean": lambda x: x,
    "dusk": lambda x: _gamma_gain(x, 1.4, 0.45),
    "night": lambda x: _gamma_gain(x, 2.0, 0.22, noise=0.03),
    "blur": lambda x: v2.functional.gaussian_blur(x, kernel_size=13, sigma=3.0),
    "tilt_10deg": lambda x: v2.functional.rotate(x, 10.0),
    "fog": lambda x: _fog(x),
    "occlusion_30pct": lambda x: _occlude(x),
    "zoom_crop_70pct": lambda x: v2.functional.resize(
        v2.functional.center_crop(x, [int(x.shape[-2] * 0.7), int(x.shape[-1] * 0.7)]),
        list(x.shape[-2:]), antialias=True),
}


# ----------------------------------------------------------------- metrics
def haversine_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (a[:, 0], a[:, 1], b[:, 0], b[:, 1]))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000.0 * np.arcsin(np.sqrt(h))


# ----------------------------------------------------------------- training
def train_one(args, images, latlon, train_idx, val_idx, device):
    xy_all = M.latlon_to_xy(torch.tensor(latlon, dtype=torch.float64)).float()
    net = M.GeoNet(backbone=args.backbone, num_anchors=args.anchors, pretrained=True, head_type=args.head)
    if args.head == "anchors":
        km = KMeans(n_clusters=args.anchors, n_init=10, random_state=args.seed).fit(xy_all[train_idx].numpy())
        net.anchors.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32))
    else:
        net.xy_scale.copy_(xy_all[train_idx].abs().max(0).values.clamp(min=50))
    net.to(device)

    train_tf, test_tf = make_transforms(args.aug)
    head_params = list(net.head.parameters()) + [net.log_temp]
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in net.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=args.wd)
    steps_per_epoch = len(train_idx) // args.bs
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    xy_t = xy_all.to(device)
    loader = torch.utils.data.DataLoader(
        AugDataset(images, train_idx, train_tf), batch_size=args.bs, shuffle=True, drop_last=True,
        num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=True,
        worker_init_fn=_seed_worker)
    for epoch in range(args.epochs):
        net.train()
        for x, b in loader:
            x = x.to(device, non_blocking=True)
            y = xy_t[b.to(device)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred, logits = net.forward_xy(x)
            pred = pred.float()
            dist = (pred - y).norm(dim=-1)  # metres (local tangent plane ~ haversine)
            loss = args.dist_w * F.smooth_l1_loss(dist, torch.zeros_like(dist), beta=5.0)
            if logits is not None:
                d2 = torch.cdist(y, net.anchors) ** 2
                target = torch.softmax(-d2 / (2 * args.sigma ** 2), dim=-1)
                loss = loss + torch.sum(-target * F.log_softmax(logits.float(), dim=-1), dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        if val_idx is not None and len(val_idx) and ((epoch + 1) % 5 == 0 or epoch + 1 == args.epochs):
            p = predict(net, images, val_idx, test_tf, device)
            d = haversine_np(p, latlon[val_idx])
            print(f"    epoch {epoch + 1:3d}  val mean {d.mean():6.1f} m  median {np.median(d):6.1f} m", flush=True)
    return net, test_tf


@torch.no_grad()
def predict(net, images, idx, tf, device, bs: int = 64) -> np.ndarray:
    net.eval()
    out = []
    for s in range(0, len(idx), bs):
        x = torch.stack([tf(images[i]) for i in idx[s:s + bs]]).to(device)
        out.append(net(x).double().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--folds", default="0,1,2,3,4", help="comma list of held-out folds, or 'all'")
    ap.add_argument("--backbone", default=M.BACKBONE)
    ap.add_argument("--head", default="anchors", choices=["anchors", "regress"])
    ap.add_argument("--anchors", type=int, default=M.NUM_ANCHORS)
    ap.add_argument("--sigma", type=float, default=20.0, help="soft-label width in metres")
    ap.add_argument("--dist-w", type=float, default=0.02)
    ap.add_argument("--aug", default="strong", choices=["none", "basic", "strong"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--save", default=None, help="where to write the state dict (final run)")
    ap.add_argument("--robust", action="store_true", help="also evaluate held-out folds under PERTURBATIONS")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--half", action="store_true", help="save the final state dict in float16")
    ap.add_argument("--split", default="grouped", choices=["grouped", "random"],
                    help="grouped = metadata folds (default); random = photo-level split, for the leakage study")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="learning curve: keep this random fraction of each fold's training photos "
                         "(epochs are scaled by 1/frac so every run takes the same number of steps)")
    args = ap.parse_args()
    if args.train_frac < 1.0:
        args.epochs = int(round(args.epochs / args.train_frac))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT / args.data
    meta = pd.read_csv(data_dir / "metadata.csv")
    images = load_cache(meta, data_dir)
    if args.split == "random":  # leakage study: ignore location groups
        meta["fold"] = np.random.default_rng(5190).permutation(np.arange(len(meta)) % 5)
    latlon = meta[["Latitude", "Longitude"]].to_numpy(np.float64)
    out_dir = ROOT / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    summary = {"args": vars(args)}
    if args.folds == "all":
        idx = np.arange(len(meta))
        net, _ = train_one(args, images, latlon, idx, None, device)
        if args.save:
            dt = torch.float16 if args.half else torch.float32  # fp16 halves the file; loads into fp32 params
            sd = {k: v.detach().cpu().to(dt) if v.is_floating_point() else v.cpu()
                  for k, v in net.state_dict().items()}
            torch.save(sd, ROOT / args.save)
            print(f"saved {args.save}")
    else:
        oof = np.full((len(meta), 2), np.nan)
        per_fold = {}
        robust_err: dict[str, list] = {}
        for f in [int(x) for x in args.folds.split(",")]:
            val_idx = np.where(meta.fold.to_numpy() == f)[0]
            train_idx = np.where(meta.fold.to_numpy() != f)[0]
            if args.train_frac < 1.0:
                rng = np.random.default_rng(args.seed + f)
                train_idx = np.sort(rng.choice(train_idx, int(round(args.train_frac * len(train_idx))), replace=False))
            print(f"fold {f}: train {len(train_idx)}  val {len(val_idx)}", flush=True)
            net, test_tf = train_one(args, images, latlon, train_idx, val_idx, device)
            oof[val_idx] = predict(net, images, val_idx, test_tf, device)
            d = haversine_np(oof[val_idx], latlon[val_idx])
            per_fold[f] = {"mean_m": float(d.mean()), "median_m": float(np.median(d))}
            if args.robust:
                for pname, fn in PERTURBATIONS.items():
                    ptf = v2.Compose([fn, test_tf])
                    pd_ = haversine_np(predict(net, images, val_idx, ptf, device), latlon[val_idx])
                    robust_err.setdefault(pname, []).append(pd_)
            del net
            torch.cuda.empty_cache()
        done = ~np.isnan(oof[:, 0])
        d = haversine_np(oof[done], latlon[done])
        summary.update(per_fold=per_fold, mean_m=float(d.mean()), median_m=float(np.median(d)),
                       p90_m=float(np.percentile(d, 90)), n=int(done.sum()))
        if robust_err:
            summary["robustness_mean_m"] = {k: float(np.concatenate(v).mean()) for k, v in robust_err.items()}
            print("robustness (mean m):", {k: round(v, 1) for k, v in summary["robustness_mean_m"].items()})
        pd.DataFrame({"file_name": meta.file_name, "lat": latlon[:, 0], "lon": latlon[:, 1],
                      "pred_lat": oof[:, 0], "pred_lon": oof[:, 1], "fold": meta.fold}) \
            .to_csv(out_dir / "oof.csv", index=False)
        print(f"[{args.tag}] CV mean {d.mean():.1f} m | median {np.median(d):.1f} m | "
              f"p90 {np.percentile(d, 90):.1f} m | n={done.sum()}")
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
