"""
Scanpath: the order in which the person looked at things in one trial.

  - Each circle is one fixation (the eye holding still).
  - The number is the order: 1 = first fixation, 2 = second, ...
  - Bigger circle = longer fixation.
  - Lines join the fixations in order.
  - Red ring = fixation on the target object.
  - Circle color goes from dark (early) to bright yellow (late).

How fixations are found:
  From the raw gaze data (Time + GazeDirection X/Y/Z) with fixations.py:
  I-VT at 30 deg/s with noise smoothing, merging of close fixations, and
  fixations shorter than --min-duration (default 0.06 s) dropped.
  The IsFixation column is not used.
  The position is the average of the fixation's points, drawn on the
  screenshot with the same camera as gaze_heatmap.py.

Note: objects are placed at random in every trial, so the screenshot shows
only one layout. The path shows WHERE the person looked, not which object.

Usage (from the project folder):
  Analysis/.venv/bin/python Analysis/scanpath.py "EyeTracking_*.csv"
      -> one image per trial in Analysis/output/scanpath_<csv name>/

  Analysis/.venv/bin/python Analysis/scanpath.py "EyeTracking_*.csv" --block 1 --trial 9
      -> only block 1, trial 9

Options:
  --block N            only this block (0 = practice)
  --trial N            only this trial number
  --include-practice   also draw the 5 practice trials
  --min-duration S     shortest fixation to keep, seconds (default 0.06)
  --velocity-threshold fixation speed limit in deg/s (default 30)
  --image PATH         screenshot to draw on (default: VR-Table_Screen-Shot.png)
  --out DIR            output folder
  --label WORD         word used in titles instead of "Trial" (e.g. Person)
  --grid               also save all_trials_grid.png with every trial side by side
"""

import argparse
import csv
import glob
import os
import sys
from collections import OrderedDict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from fixations import DEFAULTS as FIX_DEFAULTS, detect_fixations  # noqa: E402
from gaze_heatmap import PROJECT_DIR, gaze_point, project_to_image  # noqa: E402


def read_samples(path, include_practice, block=None, trial=None):
    """Return OrderedDict: (block, trial) -> list of sample dicts."""
    trials = OrderedDict()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            practice = row["Practice"] == "True"
            if practice and not include_practice and block != 0:
                continue
            b, t = int(row["Block"]), int(row["Trial"])
            if block is not None and b != block:
                continue
            if trial is not None and t != trial:
                continue
            f = lambda k: float(row[k])  # noqa: E731
            aoi = row["AOI"].strip() or "NONE"
            direction = (f("GazeDirectionX"), f("GazeDirectionY"), f("GazeDirectionZ"))
            trials.setdefault((b, t), []).append({
                "time": f("Time"),
                "trial_time": f("TrialTime"),
                "direction": direction,
                "target_hit": row["IsTarget"] == "True",
                "aoi": aoi,
                "target": row["Target"],
                "point": gaze_point(
                    (f("GazeOriginX"), f("GazeOriginY"), f("GazeOriginZ")),
                    direction,
                    (f("HitX"), f("HitY"), f("HitZ")),
                    aoi,
                ),
            })
    return trials


def find_fixations(samples, width, height, fix_params):
    """Fixations from Time + GazeDirection (not the IsFixation column)."""
    found = detect_fixations(
        [s["time"] for s in samples], [s["direction"] for s in samples], **fix_params
    )
    fixations = []
    for fx in found:
        run = samples[fx["start_idx"]:fx["end_idx"] + 1]
        px = project_to_image(np.array([s["point"] for s in run]), width, height)
        px = px[np.isfinite(px).all(axis=1)]
        if len(px) == 0:
            continue
        aois = [s["aoi"] for s in run if s["aoi"] != "NONE"]
        fixations.append({
            "x": px[:, 0].mean(),
            "y": px[:, 1].mean(),
            "start": run[0]["trial_time"],
            "duration": fx["duration"],
            "on_target": sum(s["target_hit"] for s in run) > len(run) / 2,
            "aoi": max(set(aois), key=aois.count) if aois else "NONE",
        })
    return fixations


def draw_scanpath(image, fixations, title, out_path):
    h, w = image.shape[:2]
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi + 0.7), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, h / (h + 70)])
    ax.imshow(image, alpha=0.75)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_axis_off()
    fig.text(0.01, 1 - 0.35 / (h / dpi + 0.7), title, fontsize=14, va="center")

    if fixations:
        xs = np.array([f["x"] for f in fixations])
        ys = np.array([f["y"] for f in fixations])
        dur = np.array([f["duration"] for f in fixations])
        order = np.linspace(0, 1, len(fixations))
        colors = plt.cm.plasma(0.15 + 0.8 * order)

        ax.plot(xs, ys, "-", color="white", lw=3.5, alpha=0.9, zorder=2)
        ax.plot(xs, ys, "-", color="black", lw=1.5, alpha=0.8, zorder=3)

        sizes = 150 + 2500 * dur  # area in points^2
        ax.scatter(xs, ys, s=sizes, c=colors, alpha=0.8,
                   edgecolors="white", linewidths=1.5, zorder=4)
        target = np.array([f["on_target"] for f in fixations])
        if target.any():
            ax.scatter(xs[target], ys[target], s=sizes[target] * 1.6, facecolors="none",
                       edgecolors="red", linewidths=3, zorder=5)

        for i, (x, y) in enumerate(zip(xs, ys), start=1):
            ax.text(x, y, str(i), ha="center", va="center", fontsize=10,
                    fontweight="bold", color="white", zorder=6)
    else:
        ax.text(w / 2, h / 2, "No fixations in this trial", ha="center",
                fontsize=20, color="white", zorder=6)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def save_grid(image_paths, out_path, columns=5):
    tiles = [Image.open(p).convert("RGB") for p in image_paths]
    tw, th = tiles[0].size
    scale = 0.35
    tw, th = int(tw * scale), int(th * scale)
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tw, rows * th), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile.resize((tw, th), Image.LANCZOS), ((i % columns) * tw, (i // columns) * th))
    sheet.save(out_path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", help="EyeTracking CSV file(s); wildcards allowed")
    p.add_argument("--block", type=int, default=None)
    p.add_argument("--trial", type=int, default=None)
    p.add_argument("--include-practice", action="store_true")
    p.add_argument("--min-duration", type=float, default=FIX_DEFAULTS["min_duration"])
    p.add_argument("--velocity-threshold", type=float, default=FIX_DEFAULTS["velocity_threshold"])
    p.add_argument("--image", default=os.path.join(PROJECT_DIR, "VR-Table_Screen-Shot.png"))
    p.add_argument("--out", default=None)
    p.add_argument("--label", default="Trial")
    p.add_argument("--grid", action="store_true")
    args = p.parse_args()

    paths = []
    for pattern in args.csv:
        found = sorted(glob.glob(pattern))
        paths += found if found else [pattern]
    paths = [x for x in paths if os.path.isfile(x)]
    if not paths:
        sys.exit("No CSV files found.")

    image = np.asarray(Image.open(args.image).convert("RGB"))
    height, width = image.shape[:2]

    total = 0
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_dir = args.out or os.path.join(PROJECT_DIR, "Analysis", "output", f"scanpath_{stem}")
        trials = read_samples(path, args.include_practice, args.block, args.trial)
        saved = []
        fix_params = {"velocity_threshold": args.velocity_threshold, "min_duration": args.min_duration}
        for (block, trial), samples in trials.items():
            fix = find_fixations(samples, width, height, fix_params)
            found = any(f["on_target"] for f in fix)
            length = samples[-1]["trial_time"]
            label = "Practice" if block == 0 else f"Block {block}"
            title = (f"Scanpath - {label}, {args.label} {trial} | target: {samples[0]['target']} | "
                     f"{len(fix)} fixations | {length:.1f} s | "
                     f"looked at target: {'yes' if found else 'no'}")
            name = f"{'P' if block == 0 else 'B' + str(block)}_T{trial:02d}.png"
            draw_scanpath(image, fix, title, os.path.join(out_dir, name))
            saved.append(os.path.join(out_dir, name))
            total += 1
        if args.grid and saved:
            save_grid(saved, os.path.join(out_dir, "all_trials_grid.png"))
        print(f"{os.path.basename(path)}: {len(trials)} trial image(s) -> {out_dir}")

    if total == 0:
        sys.exit("No trials matched the filters.")


if __name__ == "__main__":
    main()
