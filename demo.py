"""Live demo for the video: predict where photos were taken and plot the
guess against the true GPS (read from the photo's EXIF, when present).

    python demo.py photo1.jpg photo2.jpeg ...      (defaults to 4 held-out-style examples)

Uses exactly the leaderboard files: submission/model.py, preprocess.py, model.pth.
Writes figures/demo.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "analysis"))
import model as M  # noqa: E402
from preprocess import get_inference_transform, load_upright_rgb  # noqa: E402
from build_dataset import read_exif, haversine_m  # noqa: E402
from make_figures import draw_streets, xy  # noqa: E402


def main(paths):
    model = M.Model(weights_path=ROOT / "submission" / "model.pth")
    tf = get_inference_transform()
    images = [load_upright_rgb(Path(p)) for p in paths]
    preds = model.predict([tf(im) for im in images])

    n = len(paths)
    fig = plt.figure(figsize=(3.2 * n, 7))
    ax_map = fig.add_subplot(2, 1, 2)
    draw_streets(ax_map)
    for i, (p, im, (plat, plon)) in enumerate(zip(paths, images, preds)):
        truth = read_exif(p)
        ax = fig.add_subplot(2, n, i + 1)
        ax.imshow(im.resize((240, 320)))
        ax.axis("off")
        px, py = xy(np.array([plat]), np.array([plon]))
        ax_map.scatter(px, py, marker="x", s=60, color=f"C{i}")
        ax_map.text(px[0] + 3, py[0] + 3, str(i + 1), color=f"C{i}", fontsize=9)
        if truth["lat"] is not None:
            err = haversine_m(truth["lat"], truth["lon"], plat, plon)
            tx, ty = xy(np.array([truth["lat"]]), np.array([truth["lon"]]))
            ax_map.scatter(tx, ty, marker="o", s=40, facecolors="none", edgecolors=f"C{i}")
            ax_map.plot([tx[0], px[0]], [ty[0], py[0]], color=f"C{i}", lw=0.8, ls="--")
            ax.set_title(f"{i + 1}: off by {err:.0f} m", fontsize=10)
        else:
            ax.set_title(f"{i + 1}: no GPS in file", fontsize=10)
        print(f"{Path(p).name}: predicted ({plat:.6f}, {plon:.6f})"
              + (f", true ({truth['lat']:.6f}, {truth['lon']:.6f}), error {err:.1f} m" if truth["lat"] else ""))
    ax_map.set_title("x = model's guess, o = true location")
    fig.tight_layout()
    out = ROOT / "figures" / "demo.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    args = sys.argv[1:] or [str(ROOT / "train" / n) for n in ("IMG_6664.jpg", "IMG_7088.jpg", "IMG_7182.jpg")]
    main(args)
