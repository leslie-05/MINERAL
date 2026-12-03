"""Plot brightness-balanced atlas seams and the paired navigation experiment."""
import argparse
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from mineral.config import INSTRUMENTS, STUDY
from mineral.imagery import product_joins, read_gray, read_json, save_json
from mineral.matchers import METHODS
from mineral.navigation import MODES
from mineral.panel_balance import BrightnessBalance, CALIBRATION_PPD
from mineral.simulate import VARIANTS


OUTPUT = STUDY / "figures/brightness-balanced"
PAIRINGS = tuple(product(INSTRUMENTS, repeat=2))
VARIANT_LABELS = {"original": "Original", "motion_blur": "Motion blur", "clahe": "CLAHE"}
MODE_LABELS = {"lost": "Lost in space", "tracking": "Tracking"}
METHOD_LABELS = {"dense": "Dense", "orb": "ORB"}
# Match the dashboard's teal and blue fix markers.
MATCHER_COLORS = {"dense": "#84dcc3", "orb": "#a5b9ee"}
OUTCOMES = ("within_100m", "100m_to_1km", "accepted_outside_1km", "rejected")
REJECTED = "#dbe2ea"
OUTSIDE_LIMIT = "#f29d92"
INK = "#162c39"
SECONDARY = "#506372"
FIGURE_STYLE = {
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#788996", "grid.color": "#a8b3bc", "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False,
}


def save(figure, output, name, *, transparent=False):
    path = output / f"{name}.png"
    figure.savefig(path, dpi=180, transparent=transparent)
    plt.close(figure)
    return path


def same_join_steps(original, corrected, owners, distance, core):
    """Measure the same 8-pixel join segments before and after balancing."""
    for axis in (0, 1):
        before, after, codes = (a if axis == 0 else a.T for a in (original, corrected, owners))
        changes = product_joins(codes[:, :-1], codes[:, 1:])
        y, x = np.nonzero(changes)
        origin = x if axis == 0 else y
        keep = (origin >= core.start) & (origin < core.stop) & (x >= distance) & (x+1+distance < codes.shape[1])
        y, x = y[keep], x[keep]
        keep = (codes[y,x] == codes[y,x-distance]) & (codes[y,x+1] == codes[y,x+1+distance])
        y, x = y[keep], x[keep]
        if not len(y):
            continue
        left, right = codes[y, x].astype("i8"), codes[y, x+1].astype("i8")
        key = (((x * ((codes.shape[0]+7)//8) + y//8) << 16) + left) * 65536 + right
        order = np.argsort(key, kind="stable")
        edges = np.flatnonzero(np.diff(key[order])) + 1
        for group in np.split(order, edges):
            if len(group) >= 4:
                yy, xx = y[group], x[group]
                yield tuple(abs(float(np.median(image[yy,xx+1+distance].astype("i2") -
                                                image[yy,xx-distance]))) for image in (before, after))


def seam_statistics(original, corrected, owners, distance):
    # Partition by longitude for memory, including the wrapped 360°/0° join.
    ppd = CALIBRATION_PPD
    steps = []
    width = original.shape[1]
    for x in range(0, width, 12*ppd):
        end = min(x+12*ppd, width)
        cols = np.arange(x-distance, end+distance+1) % width
        core = slice(distance, distance+end-x)
        steps.extend(same_join_steps(original[:,cols], corrected[:,cols], owners[:,cols], distance, core))
    values = [{"segments": len(steps), "median_dn": float(np.median(series)),
               "p90_dn": float(np.percentile(series, 90))} for series in np.asarray(steps).T]
    return dict(zip(("before", "after"), values))


def atlas_figures(calibration, output):
    window = (285, 297, -6, 3)
    west, east, south, north = window
    ppd = CALIBRATION_PPD
    ys, xs = slice((10-north)*ppd, (10-south)*ppd), slice(west*ppd, east*ppd)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained", sharex=True, sharey=True)
    stats = {}
    for sensor, pair in zip(INSTRUMENTS, axes):
        balance = BrightnessBalance(calibration, sensor)
        original = np.load(balance.folder/"original.npy", mmap_mode="r")
        corrected = balance.reduced()
        stats[sensor] = {"adjacent": seam_statistics(original, corrected, balance.owners, distance=0),
                         "10_px_from_join": seam_statistics(original, corrected, balance.owners, distance=10)}
        measure = stats[sensor]["10_px_from_join" if sensor == "MI" else "adjacent"]
        after = measure["after"]["median_dn"]
        before = measure["before"]["median_dn"]
        for ax, image, label in zip(pair, (original, corrected), ("Stored panels", "Brightness balanced")):
            ax.imshow(image[ys, xs], extent=window, vmin=0, vmax=255, cmap="gray",
                      interpolation="nearest")
            ax.set_title(f"{sensor} · {label}", loc="left")
            ax.set_xticks(range(west, east+1, 3))
            ax.set_yticks(range(south, north+1, 3))
            ax.set_xticklabels([f"{lon}°E" for lon in range(west, east+1, 3)])
            ax.set_yticklabels([f"{abs(lat)}°{'N' if lat > 0 else 'S'}" if lat else "0°"
                               for lat in range(south, north+1, 3)])
        label = "Across joins at ±2.5 km" if sensor == "MI" else "At joins"
        pair[1].set_title(f"{label} · median {before:g} → {after:g} gray levels",
                          loc="right", fontsize=8, color="#37566c")
    fig.suptitle("Brightness balancing across lunar atlas product joins", fontweight="bold")
    save_json(output/"seam-metrics.json", stats)
    return save(fig, output, "atlas-seams")


def sample_figure(dataset, output):
    manifest = read_json(dataset/"manifests/observations.json")
    rows = [next(row for row in manifest["observations"] if row["id"] == f"{sensor}-120-south_00000")
            for sensor in INSTRUMENTS]
    blur = manifest["settings"]["blur_length"]
    angle = manifest["settings"]["blur_angle_deg"]
    clip, grid = (manifest["settings"][key] for key in ("clahe_clip", "clahe_grid"))
    labels = ("Original", f"Motion blur · {blur} px at {angle:g}°", f"CLAHE · clip {clip:g}, {grid} × {grid} grid")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2), layout="constrained")
    for row, panels in zip(rows, axes):
        for ax, variant, label in zip(panels, VARIANTS, labels):
            image = read_gray(dataset/row["images"][variant]["path"])
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{row['instrument']} · {label}", loc="left", fontsize=10)
            ax.set_axis_off()
    fig.suptitle("Same simulated footprint, three sample treatments · 120 km", fontweight="bold")
    return save(fig, output, "sample-variants")


CASE_KEYS = ["source", "reference", "id", "variant", "mode", "width"]


def read_results(paths, dataset):
    columns = [*CASE_KEYS, "algorithm", "altitude_km", "trajectory", "frame", "status", "surface_error_km"]
    rows = pd.concat([pd.read_csv(path, usecols=columns) for path in paths], ignore_index=True)
    fields = [*CASE_KEYS, "algorithm"]
    if (rows.empty or rows.duplicated(fields).any() or
            not rows.groupby(CASE_KEYS)["algorithm"].agg(set).eq(set(METHODS)).all()):
        raise ValueError("Expected exactly one paired Dense and ORB result per case")
    if not rows["status"].eq("successful").eq(rows["surface_error_km"].notna()).all():
        raise ValueError("Inconsistent fix status and positional error")
    manifest = read_json(dataset/"manifests/observations.json")
    frame_count = int(rows["frame"].max()) + 1
    expected = set()
    for row in manifest["observations"]:
        assignment = row.get("experiment")
        if assignment is not None:
            conditions = [(assignment["reference"], assignment["variant"], assignment["mode"])]
        elif row["frame"] < frame_count:
            conditions = product(INSTRUMENTS, VARIANTS, MODES)
        else:
            continue
        expected.update((row["instrument"], reference, row["id"], variant, mode)
                        for reference, variant, mode in conditions)
    if set(rows[CASE_KEYS[:-1]].itertuples(index=False, name=None)) != expected or rows["width"].nunique() != 1:
        raise ValueError("Missing catalog, variant, mode or trajectory frames in the benchmark")
    errors = rows["surface_error_km"]
    rows["within_100m"] = errors.le(.1)
    rows["100m_to_1km"] = errors.gt(.1) & errors.le(1)
    rows["accepted_outside_1km"] = errors.gt(1)
    rows["rejected"] = errors.isna()
    rows["queries"] = 1
    return rows, manifest["settings"], frame_count


def comparison_axis(ax, x, labels, split, mode_centres):
    ax.set(xlim=(x[0]-.57, x[-1]+.57), ylim=(0, 1.15), xticks=x, xticklabels=labels,
           yticks=np.linspace(0, 1, 5), ylabel="Share of queries")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.40, linewidth=.7)
    ax.axvline(split, color=SECONDARY, alpha=.58, linewidth=.9)
    for mode, centre in zip(MODES, mode_centres):
        ax.text(centre, 1.045, MODE_LABELS[mode], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=12, fontweight="semibold")


def matcher_legend():
    return [Patch(facecolor=color, label=METHOD_LABELS[method])
            for method, color in MATCHER_COLORS.items()]


def pair_figure(rows, reference, source, settings, output):
    selection = rows[rows["reference"].eq(reference) & rows["source"].eq(source)]
    index = pd.MultiIndex.from_product([MODES, VARIANTS], names=["mode", "variant"])
    fig, ax = plt.subplots(figsize=(13.6, 4.5))
    fig.subplots_adjust(left=.073, right=.982, top=.74, bottom=.21)
    x = np.arange(len(index), dtype=float)
    x[len(VARIANTS):] += .85
    captions = [VARIANT_LABELS[v] for v in VARIANTS]
    captions[1] += f" · {settings['blur_length']} px"
    mode_centres = x.reshape(len(MODES), len(VARIANTS)).mean(axis=1)
    comparison_axis(ax, x, captions * len(MODES), x.mean(), mode_centres)
    for (method, color), offset in zip(MATCHER_COLORS.items(), (-.192, .192)):
        data = selection[selection["algorithm"].eq(method)]
        counts = data.groupby(["mode", "variant"])[[*OUTCOMES, "queries"]].sum().reindex(index)
        parts = counts[list(OUTCOMES)].divide(counts["queries"], axis=0).to_numpy()
        base = np.zeros(len(index))
        styles = [{"color": color}, {"facecolor": color, "edgecolor": INK, "hatch": "////", "linewidth": 0},
                  {"color": OUTSIDE_LIMIT}, {"color": REJECTED}]
        for values, style in zip(parts.T, styles):
            ax.bar(x+offset, values, bottom=base, width=.35, **style)
            base += values
        for position, rate in zip(x+offset, parts[:, :2].sum(axis=1)):
            ax.text(position, 1.035, f"{rate:.0%}", ha="center", fontsize=10, fontweight="semibold")
            if rate == 0:
                ax.hlines(1, position-.175, position+.175, colors=color, linewidth=2.5)
    fig.suptitle(f"{reference} reference bank · {source} samples", y=.957, fontsize=20, fontweight="bold")
    bar_counts = selection.groupby(["mode", "variant", "algorithm"]).size()
    smallest, largest = bar_counts.min(), bar_counts.max()
    n = str(smallest) if smallest == largest else f"{smallest}–{largest}"
    trials = "distinct frames" if selection["id"].nunique()*len(MATCHER_COLORS) == len(selection) else "queries"
    width = int(rows["width"].iloc[0])
    fig.text(.5, .864, f"{n} {trials} per bar · {width:,} px processing · labels show fixes within 1 km",
             ha="center", color=SECONDARY)
    legend = matcher_legend() + [
        Patch(facecolor="#b8c5cc", label="Solid ≤100 m"),
        Patch(facecolor="#b8c5cc", edgecolor=INK, hatch="////", linewidth=0, label="Hatched 100 m–1 km"),
        Patch(facecolor=OUTSIDE_LIMIT, label="Accepted >1 km"),
        Patch(facecolor=REJECTED, label="Rejected"),
    ]
    fig.legend(handles=legend, loc="lower center", ncols=len(legend), bbox_to_anchor=(.5, .045))
    return save(fig, output, f"bank-{reference.lower()}-samples-{source.lower()}", transparent=True)


def overview(rows, settings, output):
    fig, ax = plt.subplots(figsize=(23.2, 4.8))
    fig.subplots_adjust(left=.043, right=.993, top=.755, bottom=.27)
    index = pd.MultiIndex.from_tuples(
        [(mode, reference, source, variant) for mode in MODES
         for reference, source in PAIRINGS for variant in VARIANTS],
        names=["mode", "reference", "source", "variant"],
    )
    group_centres = np.arange(len(MODES) * len(PAIRINGS), dtype=float) * 3.48 + 1
    group_centres[len(PAIRINGS):] += .80
    x = (group_centres[:, None] + np.arange(-1, 2)).ravel()
    mode_centres = group_centres.reshape(len(MODES), len(PAIRINGS)).mean(axis=1)
    comparison_axis(ax, x, ["Original", "Blur", "CLAHE"] * len(group_centres), x.mean(), mode_centres)
    for i, (centre, (reference, source)) in enumerate(zip(group_centres, PAIRINGS * len(MODES))):
        ax.text(centre, -.155, f"{reference} bank · {source} samples", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=SECONDARY, fontweight="semibold")
        if i+1 < len(group_centres) and i+1 != len(PAIRINGS):
            ax.axvline((centre+group_centres[i+1])/2, color=SECONDARY, alpha=.22, linewidth=.7)
    for (method, color), offset in zip(MATCHER_COLORS.items(), (-.215, .215)):
        selection = rows[rows["algorithm"].eq(method)]
        counts = selection.groupby(list(index.names))[["within_100m", "100m_to_1km", "queries"]].sum().reindex(index)
        values = counts[["within_100m", "100m_to_1km"]].sum(axis=1)/counts["queries"]
        ax.bar(x+offset, values, color=color, width=.36)
        for position, value in zip(x+offset, values):
            ax.text(position, value+.026, f"{value:.0%}", ha="center", va="bottom", fontsize=8)
            if value == 0:
                ax.hlines(0, position-.175, position+.175, colors=color, linewidth=2.5, clip_on=False, zorder=3)
    fig.suptitle("Lunar fixes within 1 km after panel brightness balancing", y=.959,
                 fontsize=20, fontweight="bold")
    per_matcher = len(rows) // len(MATCHER_COLORS)
    trials = "distinct frames" if rows["id"].nunique() == per_matcher else "queries"
    fig.text(.5, .867,
             f"{per_matcher:,} {trials} per matcher, including rejections · motion blur uses a {settings['blur_length']} px kernel",
             ha="center", color=SECONDARY)
    fig.legend(handles=matcher_legend(), loc="lower center", ncols=2, bbox_to_anchor=(.5, .054))
    return save(fig, output, "all-bank-pairings", transparent=True)


def navigation_figures(paths, dataset, output=OUTPUT):
    rows, settings, _ = read_results(paths, dataset)
    output.mkdir(parents=True, exist_ok=True)
    group = ["reference", "source", "algorithm", "mode", "variant", "altitude_km"]
    counts = rows.groupby(group)[[*OUTCOMES, "queries"]].sum().reset_index()
    counts["within_1km"] = counts["within_100m"] + counts["100m_to_1km"]
    counts.to_csv(output/"outcomes.csv", index=False)
    with plt.rc_context(FIGURE_STYLE):
        figures = [overview(rows, settings, output)]
        figures.extend(pair_figure(rows, ref, src, settings, output) for ref, src in PAIRINGS)
    return figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--results", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.results and not args.dataset:
        parser.error("Supply the corresponding dataset with benchmark results")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False})
    if args.calibration:
        print(atlas_figures(args.calibration, args.output))
    if args.dataset:
        observations = read_json(args.dataset/"manifests"/"observations.json")["observations"]
        if not any("experiment" in row for row in observations):
            print(sample_figure(args.dataset, args.output))
    if args.results:
        for path in navigation_figures(args.results, args.dataset, args.output):
            print(path)


if __name__ == "__main__":
    main()
