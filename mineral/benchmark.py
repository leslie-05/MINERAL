"""Benchmark the same paired image sequences in isolated matcher processes."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
from threading import Event, Thread
from time import perf_counter, sleep
from uuid import uuid4

import cv2
import numpy as np
import psutil

from mineral.config import ASSETS, IMAGE_SIZES, ROOT
from mineral.navigation import DATABASES, MODES, Navigation
from mineral.matchers import METHODS, REFERENCE_CHOICES, reference_sensor
from mineral.geometry import panel_id, surface_error_m
from mineral.imagery import read_json, save_json
from mineral.simulate import OUTPUT, SOURCES, VARIANTS

RESULTS = ASSETS/".runs/benchmark"


def sample_query(matcher, navigation, image):
    """Sample the actual matcher PID, including native allocations and mapped pages."""
    stop = Event()
    samples = []
    process = matcher.process
    before = process.cpu_times()
    def sample():
        while not stop.is_set():
            try:
                samples.append(process.memory_info().rss)
            except psutil.NoSuchProcess:
                return
            stop.wait(.01)
    thread = Thread(target=sample, daemon=True)
    start = perf_counter()
    thread.start()
    try:
        result = navigation.step(image)
    finally:
        stop.set()
        thread.join()
    after = process.cpu_times()
    wall = perf_counter()-start
    cpu = (after.user-before.user)+(after.system-before.system)
    return result, {"roundtrip_ms": wall*1000, "cpu_ms": cpu*1000,
                    "cpu_percent_one_core": cpu/wall*100, "rss_sample_count": len(samples),
                    "rss_sampled_baseline_bytes": samples[0] if samples else None,
                    "rss_sampled_mean_bytes": statistics.mean(samples) if samples else None,
                    "rss_sampled_peak_bytes": max(samples) if samples else None}


def reuse_equivalent_shard(path, dataset, trajectory, rows, variant, sensor):
    """Reuse a completed shard after a metadata-only manifest revision."""
    manifest = dataset/"trajectories"/f"{trajectory}.json"
    fingerprint = sha256(manifest.read_bytes()).hexdigest()[:16]
    alternate = path.with_name(f"{path.stem.rsplit('-',1)[0]}-{fingerprint}.json")
    if alternate == path or not alternate.is_file():
        return False
    actual = {r["id"]: r for r in read_json(manifest)["observations"] if r["instrument"] == sensor}
    fields = ("lon", "lat", "altitude_km", "altitude_bin_km", "time_s", "frame")
    for row in rows:
        current = actual.get(row["id"])
        if current is None or any(row[key] != current[key] for key in fields):
            return False
        if row["images"][variant] != current["images"][variant]:
            return False
    if len(read_json(alternate)) != len(rows):
        return False
    try:
        path.hardlink_to(alternate)
    except FileExistsError:
        pass
    return True


def worker(task):
    sensor, reference, algorithm, mode, variant, trajectory, rows, dataset, databases, size, path = task
    if path.is_file():
        return path
    rows = [r for r in rows if r["instrument"] == sensor]
    if reuse_equivalent_shard(path,dataset,trajectory,rows,variant,sensor):
        return path
    results = []
    started = perf_counter()
    with METHODS[algorithm](databases, reference, size) as engine:
        cold_ms = (perf_counter()-started)*1000
        nav = Navigation(engine, mode)
        previous_good = None
        for row in rows:
            image = dataset/row["images"][variant]["path"]
            item = {"algorithm": algorithm, "source": sensor, "reference": reference, "mode": mode,
                    "variant": variant, "trajectory": trajectory, "id": row["id"], "frame": row["frame"],
                    "time_s": row["time_s"], "altitude_km": row["altitude_bin_km"], "width": size,
                    "truth_lon": row["lon"], "truth_lat": row["lat"], "truth_altitude_km": row["altitude_km"],
                    "truth_panel": panel_id(row["lon"], row["lat"]), "image": row["images"][variant]["path"],
                    "database_bytes": engine.disk_bytes, "cold_open_ms": cold_ms if not results else None}
            result, measured = sample_query(engine, nav, image)
            ranking = result["panel_ranking"]
            pose = result["pose"]
            error = surface_error_m(pose["lon"],pose["lat"],row["lon"],row["lat"])/1000 if pose else None
            lost = result["local_failed"] or (mode == "tracking" and previous_good is False)
            good = error is not None and error <= 1
            item.update({"status": result["status"], "search_method": result["method"],
                         "local_failed": result["local_failed"], "recovery_attempt": lost,
                         "recovery_success_1km": lost and good, "leading_panel": result["leading_panel"],
                         "top1": item["truth_panel"] in ranking[:1], "top3": item["truth_panel"] in ranking[:3],
                         "top5": item["truth_panel"] in ranking[:5], "surface_error_km": error,
                         "altitude_error_km": abs(pose["altitude_km"]-row["altitude_km"]) if pose else None,
                         "confidence": result["confidence"], "confidence_margin": result["confidence_margin"],
                         "regions_examined": len(result["searched"])+(4 if result["local_failed"] else 0),
                         "comparisons": result["comparisons"], "features": result.get("features"),
                         "retained_candidates": result["retained_candidates"], **result["metrics"], **measured,
                         "estimate_lon": pose["lon"] if pose else None, "estimate_lat": pose["lat"] if pose else None})
            previous_good = good
            results.append({"row": item, "result": result})
    scratch = path.with_name(f".{path.stem}-{uuid4().hex}.tmp")
    save_json(scratch, results)
    try:
        # Another worker can finish the same shard in a concurrent resume.
        path.hardlink_to(scratch)
    except FileExistsError:
        pass
    finally:
        scratch.unlink()
    return path


def collect(output, files, algorithms=tuple(METHODS)):
    files = sorted(path for path in files if path.is_file())
    if not files:
        return
    rows = [entry["row"] for path in files for entry in read_json(path)]
    fields = sorted({key for row in rows for key in row})
    temporary = output/"results.tmp.csv"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output/"results.csv")
    def case(row):
        return row["id"], row["source"], row.get("reference", row["source"]), row["variant"], row["mode"]

    pairs = defaultdict(set)
    for row in rows:
        pairs[case(row)].add(row["algorithm"])
    complete = [row for row in rows if pairs[case(row)] == set(algorithms)]
    groups = defaultdict(list)
    for row in complete:
        row = {"reference": row["source"], **row}
        for dimensions in [(), ("source",), ("altitude_km",), ("trajectory",), ("variant",), ("mode",),
                           ("source", "altitude_km", "variant", "mode"), ("source", "reference"),
                           ("source", "reference", "altitude_km", "variant", "mode")]:
            groups[(row["algorithm"], tuple((k, row[k]) for k in dimensions))].append(row)
    summary = []
    for (algorithm, dimensions), group in groups.items():
        errors = [r["surface_error_km"] for r in group if r["surface_error_km"] is not None]
        count = len(group)
        rates = {f"within_{threshold:g}km": sum(e <= threshold for e in errors)/count
                 for threshold in (.1, .5, 1., 3.5)}
        attempted = sum(r["recovery_attempt"] for r in group)
        rss_means = [r["rss_sampled_mean_bytes"] for r in group if r["rss_sampled_mean_bytes"] is not None]
        summary.append({"algorithm": algorithm, **dict(dimensions), "n": count, **rates,
                        "top1": sum(r["top1"] for r in group)/count,
                        "top3": sum(r["top3"] for r in group)/count,
                        "top5": sum(r["top5"] for r in group)/count,
                        "accepted": len(errors), "rejected": count-len(errors),
                        "false_fix_1km": sum(e > 1 for e in errors)/count,
                        "failure_1km": 1-rates["within_1km"],
                        "mean_error_km": statistics.mean(errors) if errors else None,
                        "median_error_km": statistics.median(errors) if errors else None,
                        "p95_error_km": float(np.percentile(errors, 95)) if errors else None,
                        "median_steady_ms": median([r["total_ms"] for r in group if r["cold_open_ms"] is None]),
                        "median_query_ms": median([r["total_ms"] for r in group]),
                        "mean_rss_bytes": statistics.mean(rss_means) if rss_means else None,
                        "peak_sampled_rss_bytes": max((r["rss_sampled_peak_bytes"] for r in group
                                                       if r["rss_sampled_peak_bytes"] is not None), default=None),
                        "recovery_attempts": attempted,
                        "recoveries_1km": sum(r["recovery_success_1km"] for r in group),
                        "local_failures": sum(r["local_failed"] for r in group)})
    save_json(output/"summary.json", {"rows": len(rows),
              "paired_rows": len(complete) if len(algorithms) > 1 else 0, "groups": summary})


def median(values):
    return statistics.median(values) if values else None


def host():
    cpu = platform.processor()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                          text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
            "logical_cores": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(), "opencv": cv2.__version__,
            "numpy": np.__version__, "psutil": psutil.__version__}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=OUTPUT)
    p.add_argument("--databases", type=Path, default=DATABASES)
    p.add_argument("--output", type=Path, help="Defaults to assets/.runs/benchmark, with a suffix for other reference selections")
    p.add_argument("--size", type=int, choices=IMAGE_SIZES, default=1024)
    p.add_argument("--frames", type=int, help="First N frames per trajectory and source")
    p.add_argument("--trajectory", nargs="+")
    p.add_argument("--variant", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--mode", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--source", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument("--reference", choices=(*REFERENCE_CHOICES, "all"), default="same",
                   help="Choose paired, cross-catalog, individual, or all reference banks.")
    p.add_argument("--algorithm", choices=METHODS, nargs="+", default=list(METHODS))
    p.add_argument("--jobs", type=int, default=1, help="Independent workers. Use one for resource comparisons.")
    p.add_argument("--wait-for-dataset", action="store_true", help="Wait for the simulator to write each trajectory")
    args = p.parse_args(argv)
    if args.jobs < 1 or (args.frames is not None and args.frames < 1):
        p.error("Choose positive job and frame counts")
    suffix = "" if args.reference == "same" else f"-{args.reference.lower()}"
    root = (args.output or RESULTS.with_name(RESULTS.name + suffix)).resolve()
    shards = root/"shards"
    shards.mkdir(parents=True, exist_ok=True)
    def locator(path):
        path = path.resolve()
        return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)

    config = {"dataset": locator(args.dataset), "databases": locator(args.databases),
              "size": args.size, "frames": args.frames, "trajectory": args.trajectory,
              "variants": list(args.variant), "modes": list(args.mode), "sources": list(args.source),
              "jobs": args.jobs, "reference": args.reference, "algorithms": args.algorithm}
    stamp = root/"run.json"
    if stamp.exists():
        previous = read_json(stamp)
        previous["config"].setdefault("reference", "same")
        previous["config"].setdefault("algorithms", list(METHODS))
        for entry in ("dataset", "databases"):
            previous["config"][entry] = locator(ROOT/previous["config"][entry])
        if previous["config"] != config:
            p.error("Use a distinct output directory for a changed experiment")
        previous_os = previous["host"]["platform"].split("-", 1)[0]
        if previous_os != platform.platform().split("-", 1)[0]:
            p.error("Use a distinct output directory for benchmark timings on a different operating system")
        previous["config"] = config
    else:
        previous = {"config": config, "host": host()}
    save_json(stamp, previous)
    names = args.trajectory
    if names is None:
        manifest = args.dataset/"manifests/observations.json"
        if manifest.is_file():
            names = read_json(manifest)["trajectories"]
        else:
            from mineral.simulate import SEED, trajectory_specs
            names = [spec["name"] for spec in trajectory_specs(SEED)]
    intended, jobs = set(), {}
    pending = list(names)
    finished = 0
    with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
        while pending or jobs:
            for name in pending[:]:
                path = args.dataset/"trajectories"/f"{name}.json"
                if args.wait_for_dataset and not path.is_file():
                    continue
                document = read_json(path)
                rows = [row for row in document["observations"]
                        if args.frames is None or row["frame"] < args.frames]
                if not rows:
                    raise ValueError(f"No selected frames for {name}")
                fingerprint = sha256(path.read_bytes()).hexdigest()[:16]
                catalogs = [(sensor, reference) for sensor in args.source
                            for reference in (SOURCES if args.reference == "all" else
                                              (reference_sensor(sensor, args.reference),))]
                for (sensor, reference), mode, variant, algorithm in product(
                        catalogs, args.mode, args.variant, args.algorithm):
                    catalog = sensor if reference == sensor else f"{sensor}_to_{reference}"
                    destination = shards/f"{name}-{catalog}-{mode}-{variant}-{algorithm}-{fingerprint}.json"
                    intended.add(destination)
                    if not destination.is_file():
                        task = (sensor, reference, algorithm, mode, variant, name, rows, args.dataset.resolve(),
                                args.databases.resolve(), args.size, destination)
                        jobs[pool.submit(worker, task)] = destination
                pending.remove(name)
            if not jobs:
                if pending:
                    sleep(2)
                continue
            done, _ = wait(jobs, timeout=2, return_when=FIRST_COMPLETED)
            for future in done:
                jobs.pop(future)
                finished += 1
                print(f"{finished} complete, {len(jobs)} queued: {future.result().name}", flush=True)
            if done and finished//4 != (finished-len(done))//4:
                collect(root, intended, args.algorithm)
    collect(root, intended, args.algorithm)


if __name__ == "__main__":
    main()
