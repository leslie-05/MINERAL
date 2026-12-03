"""Export presentation figures from actual matcher and ORB bank-building stages."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mineral.config import ASSETS, BANKS
from mineral.dense_bank import PPD
from mineral.dense_navigation import ENGINE, Reference
from mineral.features import BIT_ORDER
from mineral.geometry import delta_lon, surface_error_m
from mineral.imagery import Atlas, read_json, tile_path
from mineral.mineral_orb import Orb
from mineral.orb_bank import build_block

INK = "#162c39"
TEAL = "#007d88"
GOLD = "#ffdd72"
RED = "#b3284b"


def figure(title, context, rows, cols, size):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, layout="constrained")
    fig.get_layout_engine().set(h_pad=.08, w_pad=.08, wspace=.10, hspace=.07)
    fig.suptitle(f"{title}\n{context}", fontweight="semibold", fontsize=16)
    return fig, axes.ravel()


def save(fig, output, name):
    path = output / (name + ".png")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def animation_stages(fig, axes, descriptions, colorbars=None):
    """Render each scientific panel in isolation for the animated walkthrough."""
    original_dpi = fig.dpi
    layout = fig.get_layout_engine()
    fig.set_dpi(160)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    fig.set_layout_engine("none")
    visibility = {ax: ax.get_visible() for ax in fig.axes}
    stages = []
    for i, (ax, (title, description)) in enumerate(zip(axes, descriptions, strict=True)):
        visible = {ax}
        if colorbars and i in colorbars:
            visible.add(colorbars[i])
        for panel in visibility:
            panel.set_visible(panel in visible)
        canvas.draw()
        renderer = canvas.get_renderer()
        image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        bounds = [panel.get_tightbbox(renderer) for panel in visible]
        x0,y0,x1,y1 = Bbox.union(bounds).extents
        bounds = (max(0, int(x0)-8), max(0, image.height-int(np.ceil(y1))-8),
                  min(image.width, int(np.ceil(x1))+8), min(image.height, image.height-int(y0)+8))
        stages.append((image.crop(bounds), title, description))
    for panel, was_visible in visibility.items():
        panel.set_visible(was_visible)
    fig.set_layout_engine(layout)
    fig.set_dpi(original_dpi)
    return stages


def wrap_text(value, font, width):
    lines, line = [], ""
    for word in value.split():
        trial = f"{line} {word}".lstrip()
        if line and font.getlength(trial) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return "\n".join([*lines,line])


def save_animation(stages, title, output, name):
    regular = findfont(FontProperties(family="DejaVu Sans"))
    bold = findfont(FontProperties(family="DejaVu Sans", weight="bold"))
    header = ImageFont.truetype(bold, 32)
    heading = ImageFont.truetype(bold, 36)
    body = ImageFont.truetype(regular, 27)
    marker = ImageFont.truetype(bold, 18)
    frames = []
    for i, (panel, label, description) in enumerate(stages, 1):
        page = Image.new("RGB", (1280,720), "white")
        draw = ImageDraw.Draw(page)
        draw.text((54,36), title, font=header, fill=INK)
        draw.line((54,88,1226,88), width=3, fill=TEAL)
        panel.thumbnail((724,546), Image.Resampling.LANCZOS)
        page.paste(panel,(54+(724-panel.width)//2,112+(546-panel.height)//2))
        draw.text((812,197), f"STEP {i} OF {len(stages)}", font=marker, fill=TEAL)
        draw.multiline_text((812,237),wrap_text(label,heading,400), font=heading, fill=INK, spacing=7)
        draw.multiline_text((812,341),wrap_text(description,body,400), font=body, fill=INK, spacing=10)
        frames.append(page.quantize(colors=256))
    path = output/(name+".gif")
    durations = [1900]*(len(frames)-1)+[3000]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, disposal=2)
    return path


def raster(ax, array, label, *, vmin=0, vmax=255):
    ax.imshow(array, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(label)
    ax.set_axis_off()


def note(ax, message):
    ax.set_axis_off()
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes, color=INK)


def points(ax, xy, color=GOLD, size=12, label=None):
    xy = np.asarray(xy)
    if xy.size:
        ax.scatter(*xy.T, s=size, facecolors="none", edgecolors=color,
                   linewidths=.65, label=label)


def bank_figure(atlas, west, south, output):
    trace = {}
    coordinates, _ = build_block(atlas, west, south, trace=trace)
    fig, axes = figure(
        "ORB reference bank construction",
        f"{atlas.sensor} atlas block · {west % 360}°E, {south:+d}° latitude at the southwest corner",
        1, 4, (14, 4.7),
    )
    n, halo = trace["core"], trace["halo"]
    raster(axes[0], trace["atlas"], f"1  Atlas read\n{n} px core + {halo} px halo per edge")
    axes[0].add_patch(Rectangle((halo-.5, halo-.5), n, n, fill=False,
                                edgecolor=GOLD, linewidth=1.4))
    for ax, (factor, quota, prepared, xy) in zip(axes[1:], trace["scales"]):
        dimension, border = n/factor, halo/factor
        raster(ax, prepared, f"{factor}× binning · {int(dimension)} px core\n"
                             f"{len(xy):,} kept · up to {quota} per subcell")
        lines = border - .5 + np.linspace(0, dimension, 9)
        ax.vlines(lines, lines[0], lines[-1], color="white", alpha=.27, lw=.55)
        ax.hlines(lines, lines[0], lines[-1], color="white", alpha=.27, lw=.55)
        points(ax, (xy+halo+.5)/factor-.5, size=8)
    fig.supxlabel(f"The 8 × 8 grid controls spatial coverage. After deduplication, the block yields "
                  f"{len(coordinates):,} georeferenced features.", fontsize=10)
    return save(fig, output, "orb-reference-build")


def example_keypoint(trace):
    occupied = (trace["rows"] >= 0).sum(axis=1)
    return int(np.argmax(occupied)) if occupied.size else None


def bucket_plot(ax, trace, offsets):
    query = example_keypoint(trace)
    if query is None:
        note(ax, "No ORB descriptors detected")
        return
    descriptor = trace["codes"][query]
    key = int(descriptor[0]) | (int(descriptor[1]) << 8)
    prefix_bins = [key]
    distances = [0]
    for first in range(16):
        prefix_bins.append(key ^ (1 << first))
        distances.append(1)
        for second in range(first+1,16):
            prefix_bins.append(key ^ (1 << first) ^ (1 << second))
            distances.append(2)
    bins = np.asarray(prefix_bins)
    counts = offsets[bins+1] - offsets[bins]
    for flips, name, color in ((2,"Two bits differ","#879da8"), (1,"One bit differs",TEAL),
                               (0,"Exact prefix",RED)):
        order = np.flatnonzero(np.asarray(distances) == flips)
        ax.scatter(order, counts[order], s=14, label=name, color=color)
    ax.set(title=f"3  Bucket probes for keypoint {query+1}\nPrefix 0x{key:04X} · {len(bins)} buckets",
           xlabel="Probe order", ylabel="Reference rows in bucket")
    ax.legend(fontsize=8, loc="upper right")


def descriptor_figure(trace, database, context, output):
    query = example_keypoint(trace)
    if query is None:
        return None
    raw = np.unpackbits(trace["descriptors"][query], bitorder="big")
    code = trace["codes"][query]
    packed = np.unpackbits(code, bitorder="big")
    fig, a = figure("ORB descriptor packing and storage", context, 1, 3, (12.5, 4.5))
    raster(a[0], raw.reshape(16,16)*255, "1  Original 256-bit descriptor")
    selection = BIT_ORDER[:len(packed)]
    a[0].scatter(selection % 16, selection // 16, color=TEAL, s=5)
    prefix = int(code[0]) | (int(code[1]) << 8)
    raster(a[1], packed.reshape(-1,16)*255, f"2  Packed {len(packed)} bits · prefix 0x{prefix:04X}")
    a[1].add_patch(Rectangle((-.5,-.5),16,1, fill=False, edgecolor=TEAL, lw=2, clip_on=False))
    row = int(trace["rows"][query,0])
    if row < 0:
        note(a[2], "3  This query had no retained bank match")
    else:
        record = database.rows[row]
        bucket = np.searchsorted(database.offsets,row,side="right")-1
        note(a[2], f"3  One returned reference record\n\n"
             f"Bucket prefix 0x{bucket:04X}\n"
             f"80-bit suffix {record['descriptor'].tobytes().hex(' ')}\n"
             f"Quantized x, y = {record['x']}, {record['y']}\n"
             f"Panel {record['panel']} · Hamming {trace['distances'][query,0]} bits")
    fig.supxlabel("Teal dots show the original bit positions selected by MINERAL. "
                  "The outlined row holds the 16-bit query prefix.", fontsize=10)
    return save(fig, output, "orb-descriptor")


def orb_figure(trace, result, offsets, atlas, context, output):
    fig, a = figure("ORB matching from pixels to a verified fix", context, 2, 3, (13, 8.2))
    colorbars = {}
    raster(a[0], trace["binned"], "1  Binned observation")
    raster(a[1], trace["enhanced"], f"2  Contrast enhancement · {len(trace['keypoints']):,} ORB keypoints")
    points(a[1], trace["keypoints"], size=5)
    bucket_plot(a[2], trace, offsets)
    votes = trace["cell_votes"]
    if votes:
        ids = np.asarray([v["cell"] for v in votes])
        scores = [v["score"] for v in votes]
        scatter = a[3].scatter(ids % 360 + .5, ids // 360 - 9.5, c=scores, s=11,
                               cmap="viridis", norm=LogNorm())
        a[3].scatter(ids[0] % 360 + .5, ids[0] // 360 - 9.5, s=58,
                     facecolors="none", edgecolors=RED, label="Highest vote")
        colorbars[3] = fig.colorbar(scatter, ax=a[3], shrink=.65, label="Weighted votes").ax
        a[3].legend(loc="upper left", fontsize=8)
    a[3].set(title="4  Votes in 1° cells", xlim=(0,360), ylim=(-10,10),
             xlabel="Longitude (°E)", ylabel="Latitude (°)")
    raster(a[4], trace["enhanced"], "5  Geometric verification")
    fit = trace.get("verification")
    if fit is not None:
        matches, ransac, stable, cell = fit
        points(a[4], matches[~ransac], "#f36d7d", 14, "RANSAC outlier")
        points(a[4], matches[ransac & ~stable], "#e9edf0", 14, "Failed reprojection")
        points(a[4], matches[stable], GOLD, 15, "Verified inlier")
        a[4].set_title(f"5  Geometric verification · cell {cell % 360 + .5:g}°E, {cell // 360 - 9.5:+g}°")
        a[4].legend(loc="lower right", fontsize=8, facecolor="white", framealpha=.92)
    else:
        a[4].set_title("5  Geometry produced no verified inliers")
    xy = np.asarray(result["reference_lonlat"])
    if xy.size:
        lon, lat = xy.T
        center = float(lon[0])
        lon = center+delta_lon(lon,center)
        if atlas is not None:
            n = atlas.n
            u0, u1 = np.floor((lon.min()-.04)*n), np.ceil((lon.max()+.04)*n)
            v0, v1 = np.floor((10-lat.max()-.04)*n), np.ceil((10-lat.min()+.04)*n)
            left, right, top, bottom = map(int, (u0,u1,v0,v1))
            image, _ = atlas.window(left,top,right-left,bottom-top)
            a[5].imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                        extent=(left/n,right/n,10-bottom/n,10-top/n))
        points(a[5], np.column_stack((lon,lat)), GOLD if atlas is not None else TEAL, 20)
        a[5].set(xlabel="Longitude (°E)", ylabel="Latitude (°)", aspect="equal")
        a[5].ticklabel_format(useOffset=False)
        a[5].set_title(f"6  {len(xy)} geographic inliers · pose {result['status']}")
    else:
        note(a[5], "6  Pose rejected")
    stages = animation_stages(fig, a, [
        ("Prepare the frame", f"Area resampling sets the processing width to {trace['binned'].shape[0]:,} pixels per side."),
        ("Detect keypoints", "Stretch intensity and apply CLAHE, then extract ORB keypoints and binary descriptors."),
        ("Probe Hamming buckets", "MINERAL packs each descriptor to 96 bits and probes 137 prefixes within two bit flips."),
        ("Vote for lunar cells", "Each keypoint can nominate up to four distinct 1° cells. Strong descriptor matches carry more weight."),
        ("Fit and reproject", "RANSAC fits a camera pose. The matcher checks which lunar points reproject to their observed pixel locations."),
        ("Check the fix", "The final inliers carry lunar coordinates. A pose needs spatial support and a lead over a distant alternative."),
    ], colorbars)
    return [save(fig,output,"orb-matching"), save_animation(stages,"ORB matching",output,"orb-process")]


def trace_image(folder, filename, shape=None):
    dtype = "u1" if filename.endswith(".u8") else "<f4"
    data = np.fromfile(folder/filename, dtype=dtype)
    if shape is None:
        side = round(np.sqrt(data.size))
        shape = (side, side)
    return data.reshape(shape)


def dense_figures(folder, result, truth, context, output):
    fig, a = figure("Dense retrieval from pixels to candidate poses", context, 2, 3, (13, 8.2))
    raw = trace_image(folder,"binned.u8")
    raster(a[0], raw, f"1  Binned observation · {raw.shape[0]} px")
    if not (folder/"retrieval.json").is_file():
        if result["candidates"]:
            raise RuntimeError("Dense returned a candidate but its retrieval tile was not captured")
        for ax in a[1:]:
            ax.set_axis_off()
        note(a[3], "The matcher returned no candidate to trace.")
        return [save(fig, output, "dense-retrieval")]

    m = read_json(folder/"retrieval.json")
    lon, lat, altitude, _ = m["seed"]
    ppd = m["ppd"]
    scaled = trace_image(folder,"scaled.f32")
    size = scaled.shape[0]
    raster(a[1], scaled, f"2  Scale template · {altitude:g} km at {ppd} px/°")
    raster(a[2], trace_image(folder,"detail.f32"), f"3  Normalized detail · {size} × {size} px")
    x = (lon*ppd - m["x"]) % (360*ppd)
    y = (10-lat)*ppd - m["y"]
    raster(a[3], trace_image(folder,"tile.u8"), f"4  Unpacked 4-bit reference tile · {m['tile_side']} px")
    a[3].add_patch(Rectangle((x+m["halo"]-size/2-.5, y+m["halo"]-size/2-.5),
                              size,size, fill=False, edgecolor=GOLD, linewidth=1.2))
    response = trace_image(folder,"response.f32",(m["height"], m["width"]))
    hm = a[4].imshow(np.ma.masked_invalid(response), cmap="magma", vmin=-.15, vmax=.35,
                     interpolation="nearest", origin="upper")
    parity = .5*(size % 2)
    a[4].scatter(x-parity, y-parity, s=80, marker="+", color="#56e6ef")
    response_bar = fig.colorbar(hm, ax=a[4], shrink=.7, label="Normalized correlation", extend="both").ax
    a[4].set(title=f"5  FFT score map · seed score {m['seed'][3]:.3f}",
             xlabel="Template centre column (px)", ylabel="Row (px)")
    peaks = np.asarray(result["candidates"])
    scatter = a[5].scatter(peaks[:,1], peaks[:,2], c=peaks[:,0], cmap="viridis", s=13)
    a[5].scatter(lon, lat, marker="+", color=RED, s=62, label="Traced seed")
    a[5].set(title=f"6  {len(peaks)} ranked peaks after deduplication",
             xlabel="Longitude (°E)", ylabel="Latitude (°)", xlim=(0,360), ylim=(-10,10))
    a[5].legend(loc="upper left", fontsize=8)
    peaks_bar = fig.colorbar(scatter, ax=a[5], shrink=.65, label="Raw correlation").ax
    stages = animation_stages(fig,a,[
        ("Prepare the frame", "The native engine reads the observation and bins it to the selected processing width."),
        ("Scale the template", "The engine resizes the observation for each trial altitude at the matching atlas resolution."),
        ("Extract terrain detail", "Subtract a locally smoothed background and normalize texture by its local variance."),
        ("Read the atlas tile", "The engine decodes a 512-pixel tile from the 4-bit detail bank. The outline shows the seed footprint."),
        ("Correlate across shifts", "FFT correlation scores valid template positions in the tile. The cross marks the traced seed."),
        ("Rank candidate poses", "The search combines peaks across scales and removes nearby duplicates. A retained peak seeds registration."),
    ], {4:response_bar,5:peaks_bar})
    paths = [save(fig, output, "dense-retrieval")]
    if not (folder/"registration.json").is_file():
        return [*paths,save_animation(stages,"Dense matching",output,"dense-process")]

    registration = read_json(folder/"registration.json")
    fig, a = figure("Dense pose refinement and patch verification", context, 1, 3, (12.7, 5))
    query = trace_image(folder,"registration-query.f32")
    raster(a[0], trace_image(folder,"intensity.u8"), "1  Intensity atlas neighbourhood")
    raster(a[1], query, "2  Observation sampled for fine registration")
    raster(a[2], trace_image(folder,"registration-reference.f32"), "3  Reference sampled at the refined pose")
    if result["pose"]:
        a[1].set_title(f"2  {len(result['matches'])} spatially verified patches")
        points(a[1], (np.asarray(result["matches"])[:,:2]+.5)*query.shape[0]/raw.shape[0]-.5,
               size=19)
        lons, lats = np.asarray(result["matches"])[:,2:4].T
        left = registration["left"]
        points(a[0], np.column_stack((delta_lon(lons,left/PPD)*PPD-.5,
                                      (10-lats)*PPD-registration["top"]-.5)), size=19)
        pose = result["pose"]
        error = surface_error_m(pose["lon"], pose["lat"], truth["lon"], truth["lat"])
        fig.supxlabel(f"Seed altitude {altitude:g} km · refined {pose['altitude_km']:.2f} km · "
                      f"surface error {error:.1f} m · verification margin {result['verification_margin']:.3f}",
                      fontsize=10)
    else:
        fig.supxlabel("No pose passed final verification.", fontsize=10)
    stages.extend(animation_stages(fig,a,[
        ("Load fine reference", "Read intensities around the selected peak from the 128-pixel-per-degree atlas."),
        ("Verify patch agreement", "The matcher checks a 5 × 5 patch grid. Accepted support must reach at least three image quadrants."),
        ("Report the refined pose", "Registration adjusts position and altitude. A fix also needs an evidence lead over the next candidate."),
    ]))
    paths.extend([save(fig,output,"dense-verification"), save_animation(stages,"Dense matching",output,"dense-process")])
    return paths


def export_process_figures(output, observation="MI-120-south_00000", variant="original",
                           size=1024, atlas_root=None, *, dataset=ASSETS, banks=BANKS):
    """Run both matchers without a prior and export the recorded stages as PNGs and GIFs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(dataset/"manifests"/"observations.json")
    truth = next((r for r in manifest["observations"] if r["id"] == observation), None)
    if truth is None:
        raise ValueError(f"Unknown observation {observation}")
    image = dataset/truth["images"][variant]["path"]
    sensor = truth["instrument"]
    west, south = np.floor([truth["lon"],truth["lat"]]).astype(int)
    atlas = (Atlas(atlas_root, sensor) if atlas_root is not None and
             tile_path(atlas_root,sensor,west,south).is_file() else None)
    context = f"{observation} · {variant} · {size} px · {sensor} reference · global search"
    trace = {}
    with Orb(banks, sensor, size) as orb:
        orb_result = orb.step(image, trace=trace)
        database = orb.database
    reference = Reference(banks/"dense"/sensor)
    if not ENGINE.is_file():
        raise FileNotFoundError("Run python -m mineral setup to build the native engines.")
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        command = [str(ENGINE), str(reference.prefix), str(size), str(image), str(folder)]
        completed = subprocess.run(command, capture_output=True, encoding="utf-8")
        if completed.returncode:
            error = completed.stderr.strip()
            if error.startswith("Usage:"):
                raise RuntimeError("Run python -m mineral setup to add trace support to the native Dense engine.")
            raise RuntimeError(f"Dense trace capture failed: {error}")
        dense_result = json.loads(completed.stdout)
        with plt.rc_context({"figure.facecolor":"white", "axes.facecolor":"white", "text.color":INK,
                             "axes.labelcolor":INK, "axes.edgecolor":"#78909c", "xtick.color":INK,
                             "ytick.color":INK, "font.size":10, "legend.frameon":True}):
            paths = []
            if atlas is not None:
                paths.append(bank_figure(atlas, west, south, output))
            descriptor = descriptor_figure(trace, database, context, output)
            if descriptor is not None:
                paths.append(descriptor)
            paths.extend(orb_figure(trace, orb_result, database.offsets, atlas, context, output))
            paths.extend(dense_figures(folder, dense_result, truth, context, output))
    return paths
