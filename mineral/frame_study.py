"""Render and test 1,000 distinct frames in a stratified full-corridor study."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from math import asin, atan2, cos, degrees, radians, sin
from pathlib import Path

import cv2
import numpy as np

from mineral.benchmark import collect, host, worker
from mineral.config import ALTITUDES_KM, ASSETS, INSTRUMENTS
from mineral.imagery import Atlas, read_json, save_json
from mineral.matchers import METHODS
from mineral.navigation import MODES
from mineral.simulate import VARIANTS, choose_arc, propagate, render_frames


ROOT = ASSETS / ".balanced"
FRAMES = 4
ADDITIONAL_ARC_FRAMES = 2
STUDY_FRAMES = 1_000
SEED = 241129
OVERLAP = .65


def study_arcs():
    """Cover every condition at five altitudes and add twenty two-frame arcs."""
    rng = np.random.default_rng(SEED)
    groups = list(product(INSTRUMENTS, INSTRUMENTS, MODES, VARIANTS, ALTITUDES_KM, (-1, 1)))
    yield from plan_arcs(groups, rng, 0, FRAMES)
    additional = []
    omissions = (("lost", "original"), ("tracking", "motion_blur"),
                 ("tracking", "clahe"), ("lost", "original"))
    for (source, reference), omitted in zip(product(INSTRUMENTS, repeat=2), omissions):
        for mode, variant in product(MODES, VARIANTS):
            if (mode, variant) != omitted:
                index = len(additional)
                altitude = ALTITUDES_KM[index % len(ALTITUDES_KM)]
                hemisphere = (-1, 1)[index % 2]
                additional.append((source, reference, mode, variant, altitude, hemisphere))
    yield from plan_arcs(additional, rng, len(groups), ADDITIONAL_ARC_FRAMES)


def plan_arcs(groups, rng, start, frame_count):
    sectors = rng.permutation(len(groups))
    for index, (source, reference, mode, variant, altitude, hemisphere) in enumerate(groups):
        direction = 1 if hemisphere == -1 else -1
        tilt = radians(18)
        lat = hemisphere * rng.uniform(1, 8.2)
        longitude = (sectors[index]+rng.random())*360/len(groups)
        anomaly = asin(sin(radians(lat))/sin(tilt))
        anomaly = np.pi-anomaly if direction == 1 else 2*np.pi+anomaly
        offset = atan2(direction*cos(tilt)*sin(anomaly), cos(anomaly))
        name = f"arc-{start+index+1:03d}"
        orbit = {"name": name, "bin": altitude, "perilune_km": altitude, "apolune_km": altitude,
                 "inclination_deg": 18, "direction": direction, "node_deg": longitude-degrees(offset),
                 "initial_anomaly_rad": anomaly, "start_latitude_deg": lat, "stress": False}
        yield source, {"reference": reference, "mode": mode, "variant": variant}, orbit, frame_count


def prepare(panels, calibration, output, jobs):
    settings = {"seed": SEED, "frames": FRAMES, "overlap": OVERLAP, "blur_length": 81,
                "blur_angle_deg": 18, "clahe_clip": 2, "clahe_grid": 8,
                "design": "one condition per distinct frame",
                "panels": str(panels.resolve()), "calibration": str(calibration.resolve())}
    config_path = output / "design.json"
    if config_path.is_file() and read_json(config_path) != settings:
        raise ValueError(f"Use a separate dataset directory for the changed design ({output})")
    save_json(config_path, settings)

    def render(entry):
        source, assignment, orbit, frame_count = entry
        path = output/"trajectories"/f"{orbit['name']}.json"
        if path.is_file():
            document = read_json(path)
            if all((output/image["path"]).is_file() for row in document["observations"]
                   for image in row["images"].values()):
                return document
        atlases = {source: Atlas(panels, source, balance_root=calibration)}
        chosen = choose_arc(orbit, atlases, frame_count, OVERLAP)
        frames = propagate(chosen, OVERLAP, frame_count)
        rows = render_frames(frames, atlases, output, settings, variants=(assignment["variant"],))
        for row in rows:
            row["experiment"] = assignment
        document = {"initial_conditions": chosen, "settings": {**settings, "frames": frame_count},
                    "observations": rows}
        save_json(path, document)
        return document

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        documents = []
        rendered = 0
        for i, document in enumerate(pool.map(render, study_arcs()), 1):
            documents.append(document)
            rendered += len(document["observations"])
            if i % 20 == 0:
                print(f"{rendered} distinct frames ready", flush=True)
    rows = [row for document in documents for row in document["observations"]]
    unique_places = {(round(row["lon"], 8), round(row["lat"], 8), row["altitude_bin_km"]) for row in rows}
    if len(unique_places) != STUDY_FRAMES or len({row["id"] for row in rows}) != len(rows) or len(rows) != STUDY_FRAMES:
        raise ValueError(f"The observation plan must contain exactly {STUDY_FRAMES:,} distinct frames")
    save_json(output/"manifests"/"observations.json",
              {"format": 1, "settings": settings, "observations": rows,
               "trajectories": [document["initial_conditions"]["name"] for document in documents]})


def run(dataset, databases, output, jobs):
    manifest = read_json(dataset/"manifests"/"observations.json")
    shard_root = output/"shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    config = {"dataset": str(dataset.resolve()), "databases": str(databases.resolve()),
              "size": 1024, "jobs": jobs,
              "observations_sha256": sha256((dataset/"manifests"/"observations.json").read_bytes()).hexdigest()}
    stamp = output/"run.json"
    if stamp.is_file() and read_json(stamp)["config"] != config:
        raise ValueError(f"Use a separate benchmark output directory for the changed run ({output})")
    save_json(stamp, {"config": config, "host": host()})
    tasks = []
    for name in manifest["trajectories"]:
        path = dataset/"trajectories"/f"{name}.json"
        rows = read_json(path)["observations"]
        source, test = rows[0]["instrument"], rows[0]["experiment"]
        ref, mode, variant = (test[key] for key in ("reference", "mode", "variant"))
        fingerprint = sha256(path.read_bytes()).hexdigest()[:16]
        catalog = source if ref == source else f"{source}_to_{ref}"
        for algorithm in METHODS:
            shard = shard_root/f"{name}-{catalog}-{mode}-{variant}-{algorithm}-{fingerprint}.json"
            tasks.append((source, ref, algorithm, mode, variant, name, rows, dataset, databases, 1024, shard))
    pending = [task for task in tasks if not task[-1].is_file()]
    with ProcessPoolExecutor(max_workers=jobs, max_tasks_per_child=1) as pool:
        files = [task[-1] for task in tasks if task[-1].is_file()]
        for shard in pool.map(worker, pending):
            files.append(shard)
            if len(files) % 20 == 0:
                print(f"{len(files)}/{len(tasks)} matcher batches complete", flush=True)
                collect(output, files)
    collect(output, files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "benchmark"))
    p.add_argument("--panels", type=Path)
    p.add_argument("--calibration", type=Path, default=ROOT/"calibration")
    p.add_argument("--dataset", type=Path, default=ROOT/"distinct-frames")
    p.add_argument("--databases", type=Path, default=ROOT/"banks")
    p.add_argument("--output", type=Path, default=ROOT/"distinct-run-1000")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if args.jobs < 1 or (args.action == "prepare" and not args.panels):
        p.error("Use a positive worker count and supply --panels for preparation")
    if args.action == "prepare":
        prepare(args.panels, args.calibration, args.dataset, args.jobs)
    else:
        run(args.dataset, args.databases, args.output, args.jobs)


if __name__ == "__main__":
    main()
