"""Report / video figures from dataset/metadata.csv and results/*/.

    python analysis/make_figures.py --main E2_convnext_anchor_strong --noaug C_convnext_anchor_noaug

Writes figures/coverage_map.png, error_map.png, ablation.png, robustness.png,
examples.jpg and results/ablation_table.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import haversine_np  # noqa: E402
sys.path.insert(0, str(ROOT / "submission"))
import model as M  # noqa: E402
import torch  # noqa: E402

FIG = ROOT / "figures"
LABELS = {
    "A_resnet18_regress_noaug": "ResNet-18 regression, no aug\n(baseline backbone, upright, 30 epochs)",
    "B_convnext_regress_strong": "ConvNeXt-T regression, strong aug",
    "C_convnext_anchor_noaug": "ConvNeXt-T anchors, no aug",
    "D_convnext_anchor_basic": "ConvNeXt-T anchors, basic aug",
    "E2_convnext_anchor_strong": "ConvNeXt-T anchors, strong aug",
    "F_effnetv2s_anchor_strong": "EfficientNet-V2-S anchors, strong aug",
    "G_resnet50_anchor_strong": "ResNet-50 anchors, strong aug",
}


def xy(lat, lon):
    t = M.latlon_to_xy(torch.tensor(np.stack([lat, lon], -1), dtype=torch.float64)).numpy()
    return t[..., 0], t[..., 1]


def draw_streets(ax):
    """Metric frame shared by all maps. No street overlay: the photo positions
    themselves trace the walkways (34th St on the left, Walnut at the top)."""
    ax.set_aspect("equal")
    ax.set_xlabel(f"east (m) from {M.LAT0:.4f}, {M.LON0:.4f}")
    ax.set_ylabel("north (m)")
    ax.grid(color="0.92", lw=0.6)
    ax.set_axisbelow(True)


def coverage_map(meta):
    fig, ax = plt.subplots(figsize=(6.4, 5))
    draw_streets(ax)
    x, y = xy(meta.Latitude.to_numpy(), meta.Longitude.to_numpy())
    for f in sorted(meta.fold.unique()):
        m = meta.fold.to_numpy() == f
        ax.scatter(x[m], y[m], s=10, label=f"fold {f} (n={m.sum()})", alpha=0.8)
    est = meta.gps_source.isin(["interpolated", "estimated"]).to_numpy()
    ax.scatter(x[est], y[est], s=40, facecolors="none", edgecolors="k", lw=0.8, label="GPS estimated (18)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set_title(f"{len(meta)} photos, {meta.group.nunique()} location groups in 5 folds")
    fig.tight_layout()
    fig.savefig(FIG / "coverage_map.png", dpi=200)
    plt.close(fig)


def error_map(oof, tag):
    fig, ax = plt.subplots(figsize=(6, 5))
    draw_streets(ax)
    d = haversine_np(oof[["pred_lat", "pred_lon"]].to_numpy(), oof[["lat", "lon"]].to_numpy())
    x, y = xy(oof.lat.to_numpy(), oof.lon.to_numpy())
    sc = ax.scatter(x, y, c=np.clip(d, 0, 120), cmap="viridis_r", s=14)
    fig.colorbar(sc, ax=ax, label="held-out error (m, clipped at 120)")
    ax.set_title(f"Where the model is wrong (CV mean {d.mean():.1f} m)")
    fig.tight_layout()
    fig.savefig(FIG / "error_map.png", dpi=200)
    plt.close(fig)


def ablation(ref):
    rows = []
    for tag, label in LABELS.items():
        p = ROOT / "results" / tag / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            rows.append((tag, label.replace("\n", " "), s["mean_m"], s["median_m"], s["p90_m"]))
    lines = ["| Model | CV mean (m) | CV median (m) | CV p90 (m) |", "| --- | --- | --- | --- |",
             f"| Predict mean location | {ref['mean_predictor']['mean_m']:.1f} | {ref['mean_predictor']['median_m']:.1f} | |",
             f"| Course baseline checkpoint (sideways, as leaderboard) | {ref['course_baseline_as_leaderboard_sideways']['mean_m']:.1f} | {ref['course_baseline_as_leaderboard_sideways']['median_m']:.1f} | |"]
    lines += [f"| {r[1]} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:.1f} |" for r in rows]
    h = ROOT / "results" / "H_convnext_anchor_strong_RANDOMSPLIT" / "summary.json"
    if h.exists():
        s = json.loads(h.read_text())
        lines.append(f"| Same as main model, but random photo-level split (leaks location) | "
                     f"{s['mean_m']:.1f} | {s['median_m']:.1f} | {s['p90_m']:.1f} |")
    (ROOT / "results" / "ablation_table.md").write_text("\n".join(lines) + "\n")
    names = ["Predict mean", "Course baseline\ncheckpoint"] + [LABELS[r[0]] for r in rows]
    vals = [ref["mean_predictor"]["mean_m"], ref["course_baseline_as_leaderboard_sideways"]["mean_m"]] + [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(vals) + 1))
    colors = ["0.7", "0.7"] + ["C0"] * len(rows)
    ax.barh(range(len(vals)), vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.1f}", va="center", fontsize=8)
    ax.set_yticks(range(len(vals)), names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("mean error on held-out locations (m), lower is better")
    ax.set_title("5-fold location-grouped cross-validation, 703 photos")
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png", dpi=200)
    plt.close(fig)
    print("\n".join(lines))


def robustness(main_tag, noaug_tag):
    a = json.loads((ROOT / "results" / noaug_tag / "summary.json").read_text()).get("robustness_mean_m")
    b = json.loads((ROOT / "results" / main_tag / "summary.json").read_text()).get("robustness_mean_m")
    if not a or not b:
        return
    keys = list(a)
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(x - 0.2, [a[k] for k in keys], 0.4, label="no augmentation", color="0.65")
    ax.bar(x + 0.2, [b[k] for k in keys], 0.4, label="strong augmentation (ours)", color="C0")
    ax.set_xticks(x, [k.replace("_", "\n") for k in keys], fontsize=7)
    ax.set_ylabel("held-out mean error (m)")
    ax.set_title("Robustness to simulated distribution shift")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "robustness.png", dpi=200)
    plt.close(fig)
    print("robustness:", {k: (round(a[k], 1), round(b[k], 1)) for k in keys})


def examples(oof, n=6, seed=3):
    """Photos with their held-out prediction error, for the report and video."""
    rng = np.random.default_rng(seed)
    d = haversine_np(oof[["pred_lat", "pred_lon"]].to_numpy(), oof[["lat", "lon"]].to_numpy())
    order = np.argsort(d)
    pick = list(order[rng.choice(len(order) // 2, n // 2, replace=False)]) + \
        list(order[len(order) // 2 + rng.choice(len(order) // 2, n - n // 2, replace=False)])
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 3.4))
    for ax, i in zip(axes, sorted(pick, key=lambda i: d[i])):
        ax.imshow(Image.open(ROOT / "dataset" / oof.file_name[i]).resize((240, 320)))
        ax.set_title(f"error {d[i]:.0f} m", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "examples.jpg", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="E2_convnext_anchor_strong")
    ap.add_argument("--noaug", default="C_convnext_anchor_noaug")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    meta = pd.read_csv(ROOT / "dataset" / "metadata.csv")
    ref = json.loads((ROOT / "results" / "reference_baselines.json").read_text())
    coverage_map(meta)
    oof = pd.read_csv(ROOT / "results" / args.main / "oof.csv")
    error_map(oof, args.main)
    examples(oof)
    ablation(ref)
    robustness(args.main, args.noaug)


if __name__ == "__main__":
    main()
