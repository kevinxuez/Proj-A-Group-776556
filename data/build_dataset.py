"""Build the Group 776556 Image2GPS dataset from raw iPhone photos.

Steps
1. Read every JPEG under the given raw folders and parse EXIF: GPS lat/lon,
   GPS horizontal accuracy, compass heading, capture time.
2. Rotate each photo upright (EXIF orientation) and save a resized copy
   (long side 1024 px, orientation tag removed) to <out>/images/.
3. Fix labels:
   - photos with no GPS tag: interpolate lat/lon linearly in capture time
     between the nearest tagged photos before and after (gps_source=interpolated)
   - photos whose GPS falls outside the test region: replace with the
     location of the nearest-in-time in-region photo (gps_source=estimated)
   - optional manual overrides CSV (file_name,Latitude,Longitude) wins over
     both (gps_source=manual)
4. Group photos into location groups (complete-linkage within ~25 m) and
   assign whole groups to folds 0-4 for location-grouped cross-validation.
5. Write <out>/metadata.csv (columns understood by the course evaluator:
   file_name, Latitude, Longitude, plus our extra columns).

Usage:
    python data/build_dataset.py --raw DIR [DIR ...] --out dataset [--overrides fixes.csv]
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import random
from datetime import datetime

from PIL import Image, ImageOps

# Test region (33rd & Walnut to 34th & Spruce) with a small margin.
LAT_MIN, LAT_MAX = 39.9498, 39.9532
LON_MIN, LON_MAX = -75.1935, -75.1895
LONG_SIDE = 1024
GROUP_RADIUS_M = 25.0
N_FOLDS = 5


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def _dms(v, ref):
    d, m, s = (float(x) for x in v)
    x = d + m / 60 + s / 3600
    return -x if ref in ("S", "W") else x


def read_exif(path):
    im = Image.open(path)
    ex = im.getexif()
    gps = ex.get_ifd(0x8825)
    sub = ex.get_ifd(0x8769)
    t = sub.get(36867) or ex.get(306)
    rec = {
        "time": datetime.strptime(t, "%Y:%m:%d %H:%M:%S") if t else None,
        "lat": None, "lon": None, "acc": None, "heading": None,
        "device": f"{ex.get(271, '')} {ex.get(272, '')}".strip(),
    }
    if gps and 2 in gps and 4 in gps:
        rec["lat"] = _dms(gps[2], gps.get(1, "N"))
        rec["lon"] = _dms(gps[4], gps.get(3, "E"))
        rec["acc"] = float(gps[31]) if 31 in gps else None
        rec["heading"] = float(gps[17]) if 17 in gps else None
    return rec


def in_region(lat, lon):
    return LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX


def fix_labels(recs, overrides):
    recs.sort(key=lambda r: (r["time"] or datetime.min, r["file_name"]))
    for r in recs:
        if r["lat"] is None:
            r["gps_source"] = "missing"
        elif not in_region(r["lat"], r["lon"]):
            r["gps_source"] = "out_of_region"
        else:
            r["gps_source"] = "exif"
    good = [r for r in recs if r["gps_source"] == "exif" and r["time"]]
    for r in recs:
        if r["gps_source"] == "missing" and r["time"]:
            before = [g for g in good if g["time"] <= r["time"]]
            after = [g for g in good if g["time"] >= r["time"]]
            if before and after:
                a, b = before[-1], after[0]
                span = (b["time"] - a["time"]).total_seconds()
                w = 0.0 if span == 0 else (r["time"] - a["time"]).total_seconds() / span
                r["lat"] = a["lat"] + w * (b["lat"] - a["lat"])
                r["lon"] = a["lon"] + w * (b["lon"] - a["lon"])
                r["gps_source"] = "interpolated"
        if r["gps_source"] == "out_of_region" and r["time"]:
            near = min(good, key=lambda g: abs((g["time"] - r["time"]).total_seconds()))
            r["lat"], r["lon"] = near["lat"], near["lon"]
            r["gps_source"] = "estimated"
    for r in recs:
        if r["file_name"] in overrides:
            r["lat"], r["lon"] = overrides[r["file_name"]]
            r["gps_source"] = "manual"
    bad = [r["file_name"] for r in recs if r["lat"] is None]
    if bad:
        raise SystemExit(f"Could not label {len(bad)} photos: {bad[:10]}")


def assign_groups(recs):
    """Greedy complete-linkage: a photo joins a group only if it is within
    GROUP_RADIUS_M of every member, so a group spans at most ~25 m."""
    groups: list[list[dict]] = []
    for r in sorted(recs, key=lambda r: (r["lat"], r["lon"])):
        for g in groups:
            if all(haversine_m(r["lat"], r["lon"], m["lat"], m["lon"]) <= GROUP_RADIUS_M for m in g):
                g.append(r)
                break
        else:
            groups.append([r])
    rng = random.Random(5190)
    rng.shuffle(groups)
    # Balance folds by photo count: largest groups first, into the smallest fold.
    folds = [0] * N_FOLDS
    for gi, g in sorted(enumerate(groups), key=lambda x: -len(x[1])):
        f = folds.index(min(folds))
        folds[f] += len(g)
        for r in g:
            r["group"] = gi
            r["fold"] = f
    return len(groups), folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--overrides", default=None)
    args = ap.parse_args()

    overrides = {}
    if args.overrides and os.path.exists(args.overrides):
        for row in csv.DictReader(open(args.overrides)):
            overrides[row["file_name"]] = (float(row["Latitude"]), float(row["Longitude"]))

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    recs, seen = [], set()
    for root in args.raw:
        for path in sorted(glob.glob(os.path.join(root, "**", "*.jp*g"), recursive=True)):
            name = os.path.splitext(os.path.basename(path))[0] + ".jpg"
            if name in seen:
                continue
            seen.add(name)
            rec = read_exif(path)
            rec["file_name"] = name
            rec["src"] = path
            recs.append(rec)
    print(f"read {len(recs)} photos")

    fix_labels(recs, overrides)
    n_groups, fold_sizes = assign_groups(recs)
    print(f"{n_groups} location groups; fold sizes {fold_sizes}")

    for i, r in enumerate(recs):
        dst = os.path.join(args.out, "images", r["file_name"])
        if not os.path.exists(dst):
            im = ImageOps.exif_transpose(Image.open(r["src"])).convert("RGB")
            im.thumbnail((LONG_SIDE, LONG_SIDE), Image.LANCZOS)
            im.save(dst, quality=92)
        if (i + 1) % 100 == 0:
            print(f"  saved {i + 1}/{len(recs)}")

    cols = ["file_name", "Latitude", "Longitude", "gps_source", "gps_accuracy_m",
            "heading_deg", "timestamp", "device", "group", "fold"]
    recs.sort(key=lambda r: r["file_name"])
    with open(os.path.join(args.out, "metadata.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in recs:
            w.writerow([
                f"images/{r['file_name']}", f"{r['lat']:.7f}", f"{r['lon']:.7f}", r["gps_source"],
                "" if r["acc"] is None else f"{r['acc']:.1f}",
                "" if r["heading"] is None else f"{r['heading']:.1f}",
                r["time"].isoformat() if r["time"] else "", r["device"], r["group"], r["fold"],
            ])
    from collections import Counter
    print("gps_source:", dict(Counter(r["gps_source"] for r in recs)))


if __name__ == "__main__":
    main()
