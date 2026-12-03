"""Render paired MINERAL observations from the Kaguya source imagery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import file_digest
from itertools import islice
import math
from pathlib import Path
import shutil

import cv2
import numpy as np

from mineral.config import ASSETS, ALTITUDES_KM, CAMERA_RESOLUTION, FOCAL_LENGTH_MM, PIXEL_PITCH_UM, RADIUS_M
from mineral.geometry import METRES_PER_DEGREE, footprint, gsd_m, ray_geography
from mineral.imagery import Atlas, imagery_revision, read_json, save_json


SOURCES = ("MI", "TC")
PRODUCT = {"MI": "sln-l-mi-5-map-v3.0", "TC": "sln-l-tc-5-ortho-map-v2.0"}
VARIANTS = ("original", "motion_blur", "clahe")
OUTPUT = ASSETS
FIELD_TESTS = ASSETS/"field-tests"
SEED = 241128
MIN_SOURCE_COVERAGE = .995
# Named longitude sectors span highlands, maria, basin rims and the prime meridian.
START_LONGITUDES = ((0, 132), (67, 215), (310, 175), (48, 253), (104, 348))
START_LATITUDES = ((-7.5, 3.0), (-4.5, 7.5), (-2.5, 5.0), (-6.0, 2.5), (-3.5, 6.5))


MU_M3_S2 = 4.902800066e12
LUNAR_ROTATION = 2*math.pi/(27.321661*86400)


@dataclass(frozen=True)
class Frame:
    id: str
    lon: float
    lat: float
    altitude_km: float
    altitude_bin_km: int
    trajectory: str = ""
    frame: int = 0
    time_s: float = 0.
    stress: bool = False
    orbit: dict | None = None


def propagate(spec, overlap_fraction=.7, short_frames=None):
    rp,ra = (RADIUS_M+1000*spec[label] for label in ("perilune_km","apolune_km"))
    a = (rp+ra)/2
    e = (ra-rp)/(ra+rp)
    motion = math.sqrt(MU_M3_S2/a**3)
    inc = math.radians(spec["inclination_deg"])
    direction = spec["direction"]
    anomaly = spec.get("initial_anomaly_rad", -.012)
    start = anomaly
    def clock(f):
        ecc = 2*math.atan2(math.sqrt(1-e)*math.sin(f/2),math.sqrt(1+e)*math.cos(f/2))
        return (ecc-e*math.sin(ecc))/motion
    epoch = clock(start)
    i = 0
    while anomaly < start+2*math.pi and (short_frames is None or i < short_frames):
        r = a*(1-e*e)/(1+e*math.cos(anomaly))
        altitude = (r-RADIUS_M)/1000
        time = clock(anomaly)-epoch
        true_lon = spec["node_deg"]+np.degrees(math.atan2(direction*math.cos(inc)*math.sin(anomaly),math.cos(anomaly)
                                                      )-LUNAR_ROTATION*time)
        true_lat = np.degrees(np.arcsin(math.sin(inc)*math.sin(anomaly)))
        nominal = spec["bin"] or min(ALTITUDES_KM, key=lambda x: abs(x-altitude))
        yield Frame(f"{spec['name']}_{i:05d}",true_lon%360,float(true_lat),altitude,nominal,
                    spec["name"],i,time,spec["stress"],{**spec,"eccentricity":e,"semi_major_axis_m":a})
        anomaly += CAMERA_RESOLUTION*gsd_m(altitude)*(1-overlap_fraction)/RADIUS_M
        i += 1


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def trajectory_specs(seed):
    rng = np.random.default_rng(seed)
    for altitude, longitudes, latitudes in zip(ALTITUDES_KM, START_LONGITUDES, START_LATITUDES):
        for hemisphere, (lon, lat) in zip(("south", "north"), zip(longitudes, latitudes)):
            direction = 1 if hemisphere == "south" else -1
            inclination = math.radians(18)
            anomaly = math.asin(math.sin(math.radians(lat))/math.sin(inclination))
            if hemisphere == "south":
                anomaly = math.pi-anomaly
            else:
                anomaly += 2*math.pi
            offset = math.atan2(direction*math.cos(inclination)*math.sin(anomaly),math.cos(anomaly))
            yield {"name":f"{altitude:03d}-{hemisphere}", "bin":altitude,
                   "perilune_km":altitude, "apolune_km":altitude,
                   "inclination_deg":18, "direction":direction,
                   "node_deg":lon + float(rng.uniform(-.4,.4)) - math.degrees(offset),
                   "initial_anomaly_rad":anomaly,
                   "start_latitude_deg":lat, "stress":False}


def field_test_specs():
    """Additional global snapshots and short overlapping arcs at three latitude bands."""
    for region, arc, snapshots in (
        ("south", (178, -8.7), ((352, -9.55), (92, -6.3), (225, -7.4))),
        ("equatorial", (304, -.55), ((18, -1.45), (132, .05), (251, 1.8))),
        ("north", (78, 6.8), ((347, 9.55), (156, 7.4), (276, 6.2))),
    ):
        lon, lat = arc
        inclination = math.radians(38)
        anomaly = math.asin(math.sin(math.radians(lat))/math.sin(inclination))
        offset = math.atan2(math.cos(inclination)*math.sin(anomaly), math.cos(anomaly))
        yield region, {"name": f"field-{region}-arc", "bin":120, "perilune_km":120,
                       "apolune_km":120, "inclination_deg":38, "direction":1,
                       "node_deg":lon-math.degrees(offset), "initial_anomaly_rad":anomaly,
                       "start_latitude_deg":lat, "stress":False}, snapshots


def blur_kernel(length, angle):
    if length < 1 or length % 2 != 1 or not math.isfinite(angle):
        raise ValueError("Motion blur requires a positive odd length and a finite angle")
    radius = length // 2
    x, y = round(radius * math.cos(math.radians(angle))), round(radius * math.sin(math.radians(angle)))
    kernel = np.zeros((length, length), "f4")
    cv2.line(kernel, (radius-x, radius-y), (radius+x, radius+y), 1, 1, cv2.LINE_8)
    return kernel / kernel.sum()


def augment(image, length, angle, clip, grid):
    return {"original": image,
            "motion_blur": cv2.filter2D(image, -1, blur_kernel(length, angle),
                                        borderType=cv2.BORDER_REFLECT_101),
            "clahe": cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(image)}


def write_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.png")
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f"Could not write {temporary}")
    temporary.write_bytes(encoded.tobytes())
    temporary.replace(path)


def choose_arc(spec, atlases, frames, overlap):
    """Choose the first complete paired arc using an initial sparse coverage check and complete camera rays."""
    axis = np.linspace(0, CAMERA_RESOLUTION-1, 129)
    axes = np.ogrid[:CAMERA_RESOLUTION,:CAMERA_RESOLUTION]
    shifts = (0, 2, -2, 5, -5, 10, -10, *[d for x in range(15, 181, 5) for d in (x, -x)])
    for shift in shifts:
        trial = {**spec, "node_deg":spec["node_deg"]+shift}
        plan = list(islice(propagate(trial, overlap), frames))
        if len(plan) != frames:
            continue
        if any(abs(lat) > 10 for frame in plan
               for _,lat in footprint(frame.lon,frame.lat,frame.altitude_km)):
            continue
        for frame in plan:
            lon, lat = ray_geography(axis[None,:], axis[:,None], frame.lon, frame.lat, frame.altitude_km)
            if any(atlas.sample_with_coverage(lon, lat)[1] < MIN_SOURCE_COVERAGE
                   for atlas in atlases.values()):
                break
        else:
            for frame in plan:
                lon, lat = ray_geography(axes[1], axes[0], frame.lon, frame.lat, frame.altitude_km)
                if any(atlas.sample_with_coverage(lon, lat)[1] < MIN_SOURCE_COVERAGE
                       for atlas in atlases.values()):
                    break
            else:
                return trial
    raise ValueError(f"No complete paired source coverage for {spec['name']}")


def build_trajectory(spec, root, output, settings, frozen):
    name = spec["name"]
    stamp = output / "trajectories" / f"{name}.json"
    if stamp.exists():
        existing = read_json(stamp)
        if existing["settings"] != settings:
            raise ValueError(f"Use a separate output directory for changed settings ({stamp})")
        if all((output / v["path"]).is_file() for row in existing["observations"]
               for v in row["images"].values()):
            if any("source_coverage_fraction" not in row for row in existing["observations"]):
                for row in existing["observations"]:
                    row["source_coverage_fraction"] = 1.0
                save_json(stamp, existing)
            return existing
    balance_root = settings.get("balance_root")
    atlases = {s: Atlas(root, s, lazy=not balance_root, balance_root=balance_root) for s in SOURCES}
    selected = frozen or choose_arc(spec, atlases, settings["frames"], settings["overlap"])
    frames = islice(propagate(selected, settings["overlap"]), settings["frames"])
    records = render_frames(frames, atlases, output, settings)
    document = {"initial_conditions": selected, "settings": settings, "observations": records}
    save_json(stamp, document)
    return document


def render_frames(frames, atlases, output, settings, *, variants=VARIANTS):
    axes = np.ogrid[:CAMERA_RESOLUTION,:CAMERA_RESOLUTION]
    records = []
    for frame in frames:
        corners = footprint(frame.lon, frame.lat, frame.altitude_km)
        if any(abs(lat) > 10 for _, lat in corners):
            raise ValueError(f"{frame.id} leaves the mapped corridor")
        lon, lat = ray_geography(axes[1], axes[0], frame.lon, frame.lat, frame.altitude_km)
        for sensor, atlas in atlases.items():
            clean, coverage = atlas.sample_with_coverage(lon, lat)
            if coverage < MIN_SOURCE_COVERAGE:
                raise ValueError(f"Source gap in {sensor}/{frame.id} at full camera resolution")
            treated = augment(clean, settings["blur_length"], settings["blur_angle_deg"],
                              settings["clahe_clip"], settings["clahe_grid"])
            images = {}
            for variant in variants:
                path = Path("observations") / variant / sensor / f"{frame.id}.png"
                write_png(output/path, treated[variant])
                images[variant] = {"path": path.as_posix(), "bytes": (output/path).stat().st_size,
                                   "sha256": checksum(output/path)}
            source_grid = METRES_PER_DEGREE/atlas.n
            native_gsd = 7.4 if sensor == "TC" else 14.8
            records.append({**asdict(frame), "id": f"{sensor}-{frame.id}", "instrument": sensor,
                            "product": PRODUCT[sensor], "image_simulated": True,
                            "camera": {"width": CAMERA_RESOLUTION, "height": CAMERA_RESOLUTION,
                                       "focal_mm": FOCAL_LENGTH_MM, "pixel_pitch_um": PIXEL_PITCH_UM,
                                       "attitude": "nadir", "yaw_deg": 0, "north_up": True},
                            "footprint": corners, "gsd_m": gsd_m(frame.altitude_km),
                            "source_grid_m": source_grid, "native_source_equatorial_m": native_gsd,
                            "effective_sampling_floor_m": max(source_grid, native_gsd, gsd_m(frame.altitude_km)),
                            "imagery_revision": atlas.balance.revision if atlas.balance else imagery_revision(sensor),
                            "source_coverage_fraction": coverage,
                            "preprocessing": ("PDS DN stretch, geographic mosaic, brightness-balanced product joins, "
                                              "bilinear camera remap" if atlas.balance else
                                              "PDS DN stretch, geographic mosaic, bilinear camera remap"),
                            "seed": settings["seed"], "source_products": sorted(atlas.provenance),
                            "images": images})
        if (frame.frame+1) % 5 == 0:
            print(f"{frame.trajectory}: {frame.frame+1} paired frames", flush=True)
    return records


def field_snapshots(name, coordinates, atlases):
    axis = np.linspace(0, CAMERA_RESOLUTION-1, 129)
    axes = np.ogrid[:CAMERA_RESOLUTION,:CAMERA_RESOLUTION]
    for index, (longitude, latitude) in enumerate(coordinates):
        for offset in (0, 2, -2, 5, -5, 10, -10):
            lon = (longitude+offset) % 360
            coarse = ray_geography(axis[None,:], axis[:,None], lon, latitude, 120)
            if any(atlas.sample_with_coverage(*coarse)[1] < MIN_SOURCE_COVERAGE for atlas in atlases.values()):
                continue
            fine = ray_geography(axes[1], axes[0], lon, latitude, 120)
            if all(atlas.sample_with_coverage(*fine)[1] >= MIN_SOURCE_COVERAGE for atlas in atlases.values()):
                yield Frame(f"{name}_{index:05d}", lon, latitude, 120, 120, name, index)
                break
        else:
            raise ValueError(f"Insufficient coverage for {name} site {index+1}")


def build_field_tests(root, output, settings):
    manifest = output/"scenarios.json"
    if manifest.is_file():
        previous = read_json(manifest)
        if previous["settings"] != settings:
            raise ValueError(f"Use a separate output folder for changed field-test settings ({manifest})")
        if all((output/image["path"]).is_file() for scenarios in previous["scenarios"].values()
               for scenario in scenarios for row in scenario["observations"] for image in row["images"].values()):
            print(f"Field scenarios already rendered in {output}", flush=True)
            return
    balance_root = settings.get("balance_root")
    atlases = {s: Atlas(root, s, lazy=not balance_root, balance_root=balance_root) for s in SOURCES}
    by_mode = {"lost": [], "tracking": []}
    for region, spec, sites in field_test_specs():
        name = f"field-{region}-sites"
        snapshots = render_frames(field_snapshots(name, sites, atlases), atlases, output, settings)
        by_mode["lost"].append({"id": name, "region": region, "observations": snapshots})
        arc = choose_arc(spec, atlases, settings["frames"], settings["overlap"])
        frames = propagate(arc, settings["overlap"], settings["frames"])
        by_mode["tracking"].append({"id": spec["name"], "region": region,
                                    "observations": render_frames(frames, atlases, output, settings)})
    save_json(manifest, {"settings": settings, "scenarios": by_mode})
    print(f"Saved {sum(map(len, by_mode.values()))} field scenarios to {output}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--balance-root", type=Path)
    p.add_argument("--plan", type=Path, default=OUTPUT/"manifests/trajectory_plan.json")
    p.add_argument("--field-tests", action="store_true", help="Render separate dashboard snapshots and arcs")
    p.add_argument("--frames", type=int, help="Frames per arc (25 for the study, 5 for field tests)")
    p.add_argument("--trajectory", nargs="+", choices=[s["name"] for s in trajectory_specs(SEED)])
    p.add_argument("--overlap", type=float, help="Frame overlap (0.7 for the study, 0.35 for field tests)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--blur-length", type=int, default=15)
    p.add_argument("--blur-angle-deg", type=float, default=18)
    p.add_argument("--clahe-clip", type=float, default=2.0)
    p.add_argument("--clahe-grid", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args(argv)
    if args.output is None:
        args.output = FIELD_TESTS if args.field_tests else OUTPUT
    if args.frames is None:
        args.frames = 5 if args.field_tests else 25
    if args.overlap is None:
        args.overlap = .35 if args.field_tests else .7
    if (args.frames < 1 or args.workers < 1 or not 0 < args.overlap < 1 or args.clahe_grid < 1
            or not math.isfinite(args.clahe_clip) or args.clahe_clip <= 0):
        p.error("Choose positive sizes and a fractional overlap between zero and one")
    blur_kernel(args.blur_length, args.blur_angle_deg)
    root = args.data_root
    if root is None:
        root = ASSETS
    settings = {key: getattr(args, key) for key in ("frames", "overlap", "seed", "blur_length",
                                                    "blur_angle_deg", "clahe_clip", "clahe_grid")}
    if args.balance_root:
        settings["balance_root"] = str(args.balance_root)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.field_tests:
        if args.trajectory or args.output.resolve() == OUTPUT:
            p.error("Field tests use a separate output folder and the full set of field scenarios")
        cv2.setNumThreads(1)
        build_field_tests(root, args.output, settings)
        return
    specs = [spec for spec in trajectory_specs(args.seed)
             if args.trajectory is None or spec["name"] in args.trajectory]
    if args.trajectory and args.output.resolve() == OUTPUT:
        p.error("Choose a separate --output for a selected trajectory")
    conservative = args.frames * len(specs) * 2 * 3 * (CAMERA_RESOLUTION**2 + 65536)
    if shutil.disk_usage(args.output).free < conservative:
        raise OSError(f"Rendering requires up to {conservative/1e9:.2f} GB of output space")
    cv2.setNumThreads(1)
    frozen = read_json(args.plan) if args.plan.is_file() else {}
    if frozen and settings["seed"] != frozen["seed"]:
        p.error("Use a different --plan to change the seed")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(build_trajectory, spec, root, args.output, settings,
                           frozen.get("trajectories", {}).get(spec["name"]))
                for spec in specs]
        documents = [job.result() for job in jobs]
    rows = [r for document in documents for r in document["observations"]]
    save_json(args.output/"manifests/trajectory_plan.json", {"seed": settings["seed"],
              "trajectories": {d["initial_conditions"]["name"]: d["initial_conditions"] for d in documents}})
    save_json(args.output/"manifests/observations.json", {"format": 1, "settings": settings,
              "trajectories": [d["initial_conditions"]["name"] for d in documents], "observations": rows})
    print(f"{len(rows)} observations, {len(rows)*len(VARIANTS)} images", flush=True)


if __name__ == "__main__":
    main()
