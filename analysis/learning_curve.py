"""Data-scaling figure for the exploratory component.

Left: held-out (grouped 5-fold CV) mean error vs. fraction of training photos,
from results/LC_frac*/summary.json and the full-data run E2.
Right: out-of-fold error of the final configuration binned by the distance from
each photo to its nearest photo in the training folds (spatial coverage).

    python analysis/learning_curve.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R_EARTH = 6371000.0


def haversine(a, b):
    a, b = np.radians(a), np.radians(b)
    d = b - a
    h = np.sin(d[..., 0] / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin(d[..., 1] / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))


def main():
    runs = {0.25: "LC_frac0.25", 0.5: "LC_frac0.5", 1.0: "E2_convnext_anchor_strong"}
    fr, mean, med, lo, hi = [], [], [], [], []
    for f, tag in runs.items():
        s = json.loads((ROOT / "results" / tag / "summary.json").read_text())
        folds = [v["mean_m"] for v in s["per_fold"].values()]
        fr.append(f); mean.append(s["mean_m"]); med.append(s["median_m"])
        lo.append(min(folds)); hi.append(max(folds))

    o = pd.read_csv(ROOT / "results/E2_convnext_anchor_strong/oof.csv")
    t = o[["lat", "lon"]].to_numpy(); p = o[["pred_lat", "pred_lon"]].to_numpy()
    err = haversine(t, p)
    fold = o.fold.to_numpy()
    nn = np.array([haversine(t[i][None], t[fold != fold[i]]).min() for i in range(len(o))])
    bins = [0, 10, 20, 40]
    labels = ["0-10 m", "10-20 m", "20-40 m"]
    cat = pd.cut(nn, bins, labels=labels)
    g = pd.DataFrame({"cat": cat, "err": err}).groupby("cat", observed=False).err
    bm, bmed, bn = g.mean(), g.median(), g.count()

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    n_full = 562  # ~4/5 of 703 photos per training fold
    x = np.array(fr) * n_full
    ax[0].plot(x, mean, "o-", color="#1f6fb4", label="mean")
    ax[0].plot(x, med, "s--", color="#7aa6d1", label="median")
    ax[0].fill_between(x, lo, hi, color="#1f6fb4", alpha=0.12, label="fold range (mean)")
    for xi, yi in zip(x, mean):
        ax[0].annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax[0].set_xlabel("training photos per fold (25%, 50%, 100%)")
    ax[0].set_ylabel("held-out error (m)")
    ax[0].set_title("Error vs. amount of data")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{int(v)}" for v in x])
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    xb = np.arange(len(labels))
    ax[1].bar(xb, bm.values, color="#1f6fb4", label="mean")
    ax[1].plot(xb, bmed.values, "D", color="#f28e2b", label="median")
    for i, (m_, n_) in enumerate(zip(bm.values, bn.values)):
        ax[1].text(i, m_ + 1, f"{m_:.1f} m\n(n={n_})", ha="center", fontsize=9)
    ax[1].set_xticks(xb); ax[1].set_xticklabels(labels)
    ax[1].set_xlabel("distance to nearest training photo")
    ax[1].set_ylabel("held-out error (m)")
    ax[1].set_title("Error vs. spatial coverage")
    ax[1].set_ylim(0, max(bm.values) * 1.3); ax[1].legend(fontsize=8, loc="upper left"); ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/learning_curve.png", dpi=200)
    out = {"fractions": fr, "mean_m": mean, "median_m": med, "fold_min": lo, "fold_max": hi,
           "coverage_bins": {l: {"mean_m": float(bm[l]), "median_m": float(bmed[l]), "n": int(bn[l])} for l in labels}}
    (ROOT / "results/learning_curve.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
