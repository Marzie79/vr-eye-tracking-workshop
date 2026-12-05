"""
Gaze heatmap on top of the VR table screenshot.

Each trial is treated like a separate person: every trial gets its own
heatmap, scaled so it adds up to 1, and then all trials are averaged.
So a long trial does not count more than a short one.

Fixations are found from the raw gaze data (Time + GazeDirection X/Y/Z)
with fixations.py. The IsFixation column is not used. Each fixation adds
to the map in proportion to how long it lasted.

How a gaze sample becomes a pixel:
  1. Find the 3D point the person looked at (in Unity world meters):
       - AOI hit         -> HitX/Y/Z (point on the object's AOI box)
       - else table top  -> where the gaze ray meets the table surface
       - else preview    -> where the ray meets the vertical plane of the
                            target preview (TargetHolder)
       - else floor      -> where the ray meets the floor
       - else            -> HitX/Y/Z (point 10 m away along the ray)
  2. Project that 3D point into the screenshot with a virtual camera that
     was fitted to the table and floor edges in the screenshot
     (fit error about 2 px).

Note: objects are placed at random in every trial, so the screenshot shows
only one layout. The heatmap shows WHERE on the table people looked,
not which object they looked at.

Usage (from the project folder):
  Analysis/.venv/bin/python Analysis/gaze_heatmap.py "EyeTracking_*.csv"

Options:
  --image PATH         screenshot to draw on (default: VR-Table_Screen-Shot.png)
  --out PATH           output PNG (default: Analysis/output/heatmap_<csv name>.png)
  --all-samples        use every gaze sample instead of fixations
  --velocity-threshold fixation speed limit in deg/s (default 30)
  --min-duration S     shortest fixation to keep, seconds (default 0.06)
  --include-practice   also use the 5 practice trials
  --sigma-deg D        blur size in degrees of visual angle (default 1.0)
  --scale linear|sqrt  color scale (default linear, the standard choice)
  --cmap NAME          matplotlib colormap (default YlOrRd, not a rainbow)
  --background gray|color  scene in grey (default, colours stand out) or in colour
  --title TEXT         figure title
  --exclude-preview    leave out looks at the target preview, so the table
                       area gets the full color range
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from fixations import DEFAULTS as FIX_DEFAULTS, detect_fixations  # noqa: E402

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Scene geometry (from Assets/Scenes/Main VR Scene.unity), Unity meters
# ---------------------------------------------------------------------------
TABLE_TOP_Y = 0.8602            # Table cube: pos y 0.4852, scale y 0.75
TABLE_X = (-0.9, 0.9)           # scale x 1.8
TABLE_Z = (-0.011, 1.189)       # pos z 0.589, scale z 1.2
PREVIEW_Z = 1.343               # TargetHolder z
PREVIEW_X = (-1.0, 1.0)         # area around the preview that counts
PREVIEW_Y = (TABLE_TOP_Y, 2.5)
FLOOR_X = (-4.87, 5.13)         # Plane: 10 x 10 m at x 0.13
FLOOR_Z = (-5.0, 5.0)

# ---------------------------------------------------------------------------
# Virtual camera fitted to VR-Table_Screen-Shot.png (1710 x 919 px).
# If you take a new screenshot from a different view, these must be refit.
# ---------------------------------------------------------------------------
CAMERA = {
    "image_size": (1710, 919),
    "position": (-0.155, 1.515, -0.738),   # meters
    "yaw_pitch_roll": (5.918, 12.853, 0.707),  # degrees, Unity order
    "focal_px": 1066.722,                  # vertical FOV about 46.6 deg
}


def rotation_matrix(yaw, pitch, roll):
    a, b, c = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return ry @ rx @ rz


def project_to_image(points, image_w, image_h):
    """World points (N,3) -> pixel coords (N,2) in the given image size.
    Points behind the camera get NaN."""
    cam_w, cam_h = CAMERA["image_size"]
    sx, sy = image_w / cam_w, image_h / cam_h
    rot = rotation_matrix(*CAMERA["yaw_pitch_roll"])
    pc = np.einsum("ni,ij->nj", points - np.array(CAMERA["position"]), rot)
    f = CAMERA["focal_px"]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam_w / 2 + f * pc[:, 0] / pc[:, 2]
        v = cam_h / 2 - f * pc[:, 1] / pc[:, 2]
    behind = pc[:, 2] <= 0.01
    u[behind] = np.nan
    v[behind] = np.nan
    return np.c_[u * sx, v * sy]


def gaze_point(origin, direction, hit, aoi):
    """Pick the 3D point the person looked at (see module doc)."""
    if aoi != "NONE":
        return hit
    ox, oy, oz = origin
    dx, dy, dz = direction

    # Table top
    if dy < 0:
        t = (TABLE_TOP_Y - oy) / dy
        if t > 0:
            x, z = ox + t * dx, oz + t * dz
            if TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Z[0] <= z <= TABLE_Z[1]:
                return (x, TABLE_TOP_Y, z)

    # Vertical plane of the target preview
    if dz > 0:
        t = (PREVIEW_Z - oz) / dz
        if t > 0:
            x, y = ox + t * dx, oy + t * dy
            if PREVIEW_X[0] <= x <= PREVIEW_X[1] and PREVIEW_Y[0] <= y <= PREVIEW_Y[1]:
                return (x, y, PREVIEW_Z)

    # Floor
    if dy < 0:
        t = -oy / dy
        x, z = ox + t * dx, oz + t * dz
        if FLOOR_X[0] <= x <= FLOOR_X[1] and FLOOR_Z[0] <= z <= FLOOR_Z[1]:
            return (x, 0.0, z)

    return hit


def is_preview_point(point):
    return point[2] == PREVIEW_Z


def read_trials(csv_paths, include_practice):
    """Return OrderedDict: trial key -> dict of arrays (time, direction, point)."""
    trials = OrderedDict()
    for path in csv_paths:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                practice = row["Practice"] == "True"
                if practice and not include_practice:
                    continue
                f = lambda k: float(row[k])  # noqa: E731
                direction = (f("GazeDirectionX"), f("GazeDirectionY"), f("GazeDirectionZ"))
                point = gaze_point(
                    (f("GazeOriginX"), f("GazeOriginY"), f("GazeOriginZ")),
                    direction,
                    (f("HitX"), f("HitY"), f("HitZ")),
                    row["AOI"].strip() or "NONE",
                )
                key = (os.path.basename(path), practice, row["Block"], row["Trial"])
                t = trials.setdefault(key, {"time": [], "direction": [], "point": []})
                t["time"].append(f("Time"))
                t["direction"].append(direction)
                t["point"].append(point)
    return OrderedDict(
        (k, {name: np.array(v, dtype=float) for name, v in t.items()}) for k, t in trials.items()
    )


def trial_marks(trial, width, height, use_all_samples=False, exclude_preview=False, fix_params=None):
    """
    Pixel positions and weights for one trial.
      fixations (default): one mark per fixation, weight = its duration
      all samples:         one mark per sample, weight = 1
    Fixations are found from Time + GazeDirection (see fixations.py),
    not from the IsFixation column.
    """
    px = project_to_image(trial["point"], width, height)
    preview = trial["point"][:, 2] == PREVIEW_Z
    marks, weights = [], []
    if use_all_samples:
        for i in range(len(px)):
            if exclude_preview and preview[i]:
                continue
            marks.append(px[i])
            weights.append(1.0)
    else:
        for fx in detect_fixations(trial["time"], trial["direction"], **(fix_params or {})):
            sl = slice(fx["start_idx"], fx["end_idx"] + 1)
            if exclude_preview and preview[sl].mean() > 0.5:
                continue
            p = px[sl]
            p = p[np.isfinite(p).all(axis=1)]
            if len(p):
                marks.append(p.mean(axis=0))
                weights.append(fx["duration"])
    if not marks:
        return np.zeros((0, 2)), np.zeros(0)
    return np.array(marks), np.array(weights)


def build_heatmap(trials, width, height, sigma, **mark_options):
    """Average of per-trial heatmaps, each scaled to sum 1."""
    total = np.zeros((height, width))
    used = 0
    n_marks = 0
    for trial in trials.values():
        px, w = trial_marks(trial, width, height, **mark_options)
        if len(px) == 0:
            continue
        ok = (px[:, 0] >= 0) & (px[:, 0] < width) & (px[:, 1] >= 0) & (px[:, 1] < height)
        if not ok.any():
            continue
        grid, _, _ = np.histogram2d(
            px[ok, 1], px[ok, 0], bins=(height, width),
            range=((0, height), (0, width)), weights=w[ok],
        )
        grid = gaussian_filter(grid, sigma)
        s = grid.sum()
        if s > 0:
            total += grid / s
            used += 1
            n_marks += int(ok.sum())
    if used:
        total /= used
    return total, used, n_marks


def degrees_to_pixels(deg, image_h):
    """Visual angle -> pixels in the screenshot camera (near the image center)."""
    scale = image_h / CAMERA["image_size"][1]
    return CAMERA["focal_px"] * np.tan(np.radians(deg)) * scale


def draw(image, heat, out_path, title, caption, scale="linear", cmap_name="YlOrRd",
         min_visible=0.02, background="gray"):
    h, w = heat.shape
    peak = heat.max()
    norm = heat / peak if peak > 0 else heat
    shown = np.sqrt(norm) if scale == "sqrt" else norm

    # Skip the palest 15% of the colormap so weak areas still show on grey
    base = plt.get_cmap(cmap_name)
    cmap = LinearSegmentedColormap.from_list(cmap_name + "_trim", base(np.linspace(0.15, 1, 256)))
    rgba = cmap(shown)
    # Values under min_visible of the maximum are fully transparent;
    # above that, opacity rises quickly so the scene stays visible.
    rgba[..., 3] = np.clip((shown - min_visible) / 0.12, 0, 1) * 0.85

    if background == "gray":
        # Grey, slightly dimmed scene so the heatmap colours stand out
        img = np.asarray(image, float) / 255.0
        image = np.repeat(img.mean(axis=2, keepdims=True), 3, axis=2) * 0.6 + 0.15

    dpi = 100
    top, bottom = 70, 30 + 22 * len(caption)
    total_h = h + top + bottom
    fig = plt.figure(figsize=(w / dpi, total_h / dpi), dpi=dpi)
    ax = fig.add_axes([0, bottom / total_h, 1, h / total_h])
    ax.imshow(image)
    ax.imshow(rgba)
    ax.set_axis_off()
    fig.text(0.01, 1 - 35 / total_h, title, fontsize=14, va="center")

    cax = fig.add_axes([0.66, 1 - 42 / total_h, 0.32, 14 / total_h])
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    if scale == "sqrt":
        cb.set_ticks([0, np.sqrt(0.25), 1])
        cb.ax.set_xticklabels(["0", "0.25", "1"])
    cb.ax.tick_params(labelsize=9)
    cb.set_label("Relative fixation duration (1 = maximum)", fontsize=9, labelpad=2)

    for i, line in enumerate(caption):
        fig.text(0.01, (bottom - 22 - 22 * i) / total_h, line, fontsize=10, va="center",
                 color="#333333")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", help="EyeTracking CSV file(s); wildcards allowed")
    p.add_argument("--image", default=os.path.join(PROJECT_DIR, "VR-Table_Screen-Shot.png"))
    p.add_argument("--out", default=None)
    p.add_argument("--all-samples", action="store_true")
    p.add_argument("--include-practice", action="store_true")
    p.add_argument("--sigma-deg", type=float, default=1.0)
    p.add_argument("--scale", choices=["linear", "sqrt"], default="linear")
    p.add_argument("--cmap", default="YlOrRd")
    p.add_argument("--background", choices=["gray", "color"], default="gray")
    p.add_argument("--title", default=None)
    p.add_argument("--exclude-preview", action="store_true")
    p.add_argument("--velocity-threshold", type=float, default=FIX_DEFAULTS["velocity_threshold"])
    p.add_argument("--min-duration", type=float, default=FIX_DEFAULTS["min_duration"])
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

    trials = read_trials(paths, args.include_practice)
    if not trials:
        sys.exit("No usable gaze samples (check the filters).")

    fix_params = {"velocity_threshold": args.velocity_threshold, "min_duration": args.min_duration}
    sigma_px = degrees_to_pixels(args.sigma_deg, height)
    heat, used, n_marks = build_heatmap(
        trials, width, height, sigma_px,
        use_all_samples=args.all_samples, exclude_preview=args.exclude_preview, fix_params=fix_params,
    )
    if used == 0:
        sys.exit("No gaze points fell inside the image.")

    if args.out:
        out = args.out
    else:
        stem = os.path.splitext(os.path.basename(paths[0]))[0]
        if len(paths) > 1:
            stem += f"_and_{len(paths) - 1}_more"
        if args.exclude_preview:
            stem += "_no_preview"
        if args.scale == "sqrt":
            stem += "_sqrt"
        out = os.path.join(PROJECT_DIR, "Analysis", "output", f"heatmap_{stem}.png")

    title = args.title or (
        f"Relative fixation-duration heatmap (N = {used})"
        + (" - target preview excluded" if args.exclude_preview else "")
    )
    if args.all_samples:
        data_line = "Data: all raw gaze samples (no fixation detection), each sample weight 1."
    else:
        data_line = (f"Data: {n_marks} fixations detected from gaze direction (I-VT, "
                     f"{args.velocity_threshold:g} deg/s, 3-sample median, merge <75 ms & <0.5 deg, "
                     f"min {args.min_duration * 1000:g} ms); each weighted by its duration.")
    caption = [
        data_line,
        f"Each trial/participant normalised to sum 1, then averaged. Gaussian kernel "
        f"sigma = {args.sigma_deg:g} deg (~{sigma_px:.0f} px). "
        f"{'Linear' if args.scale == 'linear' else 'Square-root'} colour scale, "
        f"'{args.cmap}' colormap; values < 2% of maximum transparent; scene shown in grey.",
    ]
    draw(image, heat, out, title, caption, args.scale, args.cmap, background=args.background)

    what = "Samples" if args.all_samples else "Fixations"
    print(f"Files: {len(paths)} | Trials: {used} | {what} used: {n_marks}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
