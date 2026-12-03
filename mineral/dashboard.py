"""Serve the MINERAL console with saved measurements and live navigation."""
import argparse
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import cv2
import numpy as np
import psutil

from mineral.config import ASSETS, IMAGE_SIZES, STUDY
from mineral.dense_bank import PPD
from mineral.navigation import DATABASES, MODES
from mineral.matchers import METHODS
from mineral.geometry import delta_lon, footprint, surface_error_m
from mineral.imagery import balance_product_joins, read_gray, read_json
from mineral.simulate import FIELD_TESTS, OUTPUT, SOURCES, VARIANTS

STATIC = Path(__file__).parent/"web"


def replay_files(folder):
    archive = folder/"replay.zip"
    if archive.is_file():
        with ZipFile(archive) as zipped:
            return [(archive, name) for name in sorted(zipped.namelist()) if name.endswith(".json")]
    return [(item,None) for item in sorted((folder/"shards").glob("*.json"))]


def read_replay(path, member):
    if member is None:
        return read_json(path)
    with ZipFile(path) as zipped, zipped.open(member) as stream:
        return json.load(stream)


def reference_view(root, source, lon, lat, altitude, points, *, balanced=False, display_size=360):
    ppd = PPD
    footprint_lon = [delta_lon(x, lon) for x, _ in footprint(lon, lat, altitude)]
    width = max(32, round(1.25*np.ptp(footprint_lon)*ppd))
    left, top = round(lon*ppd-width/2), round((10-lat)*ppd-width/2)
    halo = 32 if balanced else 0
    offsets = np.arange(-halo,width+halo)
    x = (left+offsets) % (360*ppd)
    y = top+offsets
    valid = (y >= 0) & (y < 20*ppd)
    raster = np.memmap(root/"dense"/f"{source}.bin", mode="r", dtype="u1", shape=(20*ppd, 360*ppd))
    image = np.zeros((len(y), len(x)), "u1")
    image[valid] = raster[np.ix_(y[valid], x)]
    if balanced:
        # The dense bank is laid out on the nominal PDS product grid.
        degrees = 1 if source == "MI" else 3
        north = ((10+degrees-1)//degrees)*degrees
        product = ((y[:,None]+(north-10)*ppd)//(degrees*ppd))*(360//degrees) + x//(degrees*ppd) + 1
        owners = np.where(image,product,0).astype("u2")
        image = balance_product_joins(image,owners,width=24,sigma=6,strip=4,
                                      min_rows=12,min_strip=3)[halo:halo+width,halo:halo+width]
    if display_size is not None:
        image = cv2.resize(image, (display_size, display_size), interpolation=cv2.INTER_CUBIC)
    hits = [[.5+delta_lon(a, (left+width/2)/ppd)*ppd/width, ((10-b)*ppd-top)/width] for a,b in points]
    return image, hits


@dataclass(frozen=True)
class Scenario:
    root: Path
    rows: list
    modes: tuple = MODES
    region: str | None = None


def handler(dataset, databases, replay, size, field_tests=None):
    @lru_cache(maxsize=2)
    def balance_preview(source):
        metadata = databases / "dense" / f"{source}.json"
        return not (metadata.is_file() and read_json(metadata).get("brightness_balanced"))

    lock = Lock()
    records = {}
    for path in sorted((dataset/"trajectories").glob("*.json")):
        trial = read_json(path)
        for sensor in SOURCES:
            rows = [r for r in trial["observations"] if r["instrument"] == sensor]
            if rows and (dataset/rows[0]["images"]["original"]["path"]).is_file():
                records[sensor, path.stem] = Scenario(dataset, rows)
    if field_tests is not None and (field_tests/"scenarios.json").is_file():
        for mode, scenarios in read_json(field_tests/"scenarios.json")["scenarios"].items():
            for scenario in scenarios:
                for sensor in SOURCES:
                    rows = [r for r in scenario["observations"] if r["instrument"] == sensor]
                    if rows and (field_tests/rows[0]["images"]["original"]["path"]).is_file():
                        records[sensor,scenario["id"]] = Scenario(field_tests, rows, (mode,), scenario["region"])
    frozen = defaultdict(list)
    replay_widths = set()
    for directory in replay:
        directory_widths = set()
        for path, member in replay_files(directory):
            parts = Path(member or path.name).stem.rsplit("-",5)
            if len(parts) != 6:
                continue
            trajectory, source, mode, variant, method, _ = parts
            if (source,trajectory) in records and mode in MODES and variant in VARIANTS and method in METHODS:
                if not directory_widths:
                    sample = read_replay(path,member)
                    directory_widths.update(entry["row"]["width"] for entry in sample)
                frozen[source,trajectory,mode,variant,method].append((path,member))
        replay_widths.update(directory_widths)
    recorded_scenarios = {key[:2] for key in frozen}

    @lru_cache(maxsize=24)
    def replay_shard(path, member, width):
        return {entry["row"]["frame"]:entry["result"] for entry in read_replay(path,member)
                if entry["row"]["width"] == width}

    def recorded(key, index, width):
        for path, member in frozen.get(key, ()):
            value = replay_shard(path,member,width).get(index)
            if value is not None:
                return value
        return None

    live = OrderedDict()
    rss_base = psutil.Process().memory_info().rss

    def query(params):
        source, trajectory = params["source"], params["trajectory"]
        variant, mode, method = params["variant"], params["mode"], params["method"]
        frame = int(params["frame"])
        scenario = records.get((source,trajectory))
        if scenario is None or variant not in VARIANTS or mode not in scenario.modes or method not in METHODS:
            raise ValueError("Invalid experiment selection")
        rows = scenario.rows
        if not 0 <= frame < len(rows):
            raise ValueError("Frame is out of range")
        width = int(params.get("width",size))
        native_width = rows[frame]["camera"]["width"]
        if width not in IMAGE_SIZES or width > native_width or native_width % width:
            raise ValueError("Invalid binning for this observation")
        execution = params.get("execution","auto")
        run = params.get("run","")
        if execution not in ("auto","replay","live") or len(run) > 80:
            raise ValueError("Invalid execution mode")
        return scenario, frame, (source, trajectory, mode, variant, method), width, execution, run

    def observation(root, row, variant):
        path = root/row["images"][variant]["path"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid observation path")
        return path

    def stage_result(key, index, width, execution, run):
        if execution != "replay":
            cached = live.get((key,width,execution,run,index))
            if cached is not None:
                return cached
        return recorded(key,index,width) if execution != "live" else None

    def get_result(scenario, index, key, width, execution, run):
        measured = recorded(key,index,width) if execution != "live" else None
        if measured is not None:
            return measured, "recorded"
        if execution == "replay":
            raise ValueError("No recorded result for this selection. Choose Live engine.")
        scope = (key,width,execution,run)
        if (*scope, index) in live:
            live.move_to_end((*scope, index))
            return live[*scope,index], "live"
        source, _, mode, variant, algorithm = key
        command = [sys.executable, "-m", "mineral.live", algorithm, source,
                   str(width), str(databases)]
        prior = None
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, bufsize=1) as process:
            try:
                for i in range(0 if mode == "tracking" else index, index+1):
                    result = stage_result(key,i,width,execution,run)
                    if result is None:
                        request = {"image": str(observation(scenario.root,scenario.rows[i],variant)), "prior": prior}
                        process.stdin.write(json.dumps(request)+"\n")
                        process.stdin.flush()
                        line = process.stdout.readline()
                        if not line:
                            raise RuntimeError(process.stderr.read().strip() or "Matcher stopped")
                        result = json.loads(line)
                        live[*scope,i] = result
                        if len(live) > 200:
                            live.popitem(last=False)
                    pose = result["pose"]
                    if mode == "tracking":
                        prior = ((pose["lon"],pose["lat"]) if pose and abs(pose["lat"]) <= 10 else None)
            finally:
                process.stdin.close()
        return result, "live"

    @lru_cache(maxsize=24)
    def reference(source, centred_lon, centred_lat, altitude, points):
        image, hits = reference_view(databases, source, centred_lon, centred_lat, altitude, points,
                                     balanced=balance_preview(source), display_size=None)
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Reference render failed")
        return png.tobytes(), hits, [image.shape[1],image.shape[0]]

    def reference_for(rows, index, key, result):
        pose = result["pose"] or next(iter(result["candidates"]), None)
        if pose is None:
            return None, [], None
        return reference(key[0], pose["lon"], pose["lat"],
                         pose.get("altitude_km") or rows[index]["altitude_km"],
                         tuple(map(tuple, result["reference_lonlat"])))

    @lru_cache(maxsize=12)
    def binned_image(path, width):
        image = read_gray(path)
        if image is None:
            raise ValueError(f"Could not read {path.name}")
        image = cv2.resize(image,(width,width),interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png",image)
        if not ok:
            raise RuntimeError("Observation render failed")
        return png.tobytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json", status=200):
            if mime == "application/json":
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            route = urlsplit(self.path)
            args = {key: values[0] for key, values in parse_qs(route.query).items()}
            try:
                static = {"/": ("index.html","text/html"), "/console.css": ("console.css","text/css"),
                          "/console.js": ("console.js","text/javascript")}
                if route.path in static:
                    name, mime = static[route.path]
                    self.reply((STATIC/name).read_bytes(), mime)
                elif route.path == "/api/setup":
                    self.reply({"sources": [s for s in SOURCES if any(k[0] == s for k in records)],
                                "variants": VARIANTS, "modes": MODES,
                                "methods": list(METHODS), "processing_width": size,
                                "processing_widths": IMAGE_SIZES, "replay_widths": sorted(replay_widths),
                                "trajectories": [{"source": source, "id": name, "frames": len(scenario.rows),
                                                  "altitude": scenario.rows[0]["altitude_bin_km"],
                                                  "start_latitude": scenario.rows[0]["lat"],
                                                  "end_latitude": scenario.rows[-1]["lat"],
                                                  "camera_width": scenario.rows[0]["camera"]["width"],
                                                  "modes": scenario.modes, "region": scenario.region,
                                                  "recorded": (source,name) in recorded_scenarios}
                                                 for (source,name), scenario in records.items()]})
                elif route.path == "/api/basemap":
                    sensor = args["source"]
                    if sensor not in SOURCES:
                        raise ValueError("Invalid basemap source")
                    self.reply((ASSETS/"basemap"/f"{sensor}.png").read_bytes(), "image/png")
                elif route.path in ("/api/frame", "/api/image", "/api/reference"):
                    scenario, index, key, width, execution, run = query(args)
                    rows = scenario.rows
                    truth = rows[index]
                    if route.path == "/api/image":
                        path = observation(scenario.root,truth,key[3])
                        png = path.read_bytes() if width == truth["camera"]["width"] else binned_image(path,width)
                        self.reply(png, "image/png")
                        return
                    with lock:
                        result, origin = get_result(scenario,index,key,width,execution,run)
                        png, hits, reference_size = reference_for(rows,index,key,result)
                        if route.path == "/api/reference":
                            self.reply(png, "image/png") if png else self.reply({"error": "No candidate"}, status=404)
                            return
                        pose = result["pose"]
                        error = (surface_error_m(pose["lon"],pose["lat"],truth["lon"],truth["lat"])/1000
                                 if pose else None)
                        track = []
                        for i, record in enumerate(rows):
                            stage = stage_result(key,i,width,execution,run) if i <= index else None
                            track.append({"lon": record["lon"], "lat": record["lat"],
                                          "pose": stage["pose"] if i <= index and stage else None,
                                          "status": stage["status"] if i <= index and stage else None})
                        rss = psutil.Process().memory_info().rss
                        self.reply({"truth": truth, "result": result, "origin": origin, "track": track,
                                    "error_km": error, "reference_available": png is not None,
                                    "reference_size": reference_size, "processing_width": width,
                                    "frame_index": index,
                                    "reference_xy": hits, "viewer_baseline_rss_bytes": rss_base,
                                    "viewer_current_rss_bytes": rss})
                else:
                    self.reply({"error": "Route unavailable"}, status=404)
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                self.reply({"error": str(exc)}, status=400)

    return Handler


def main(argv=None):
    balanced = ASSETS/".balanced"
    samples = balanced/"samples"
    banks = balanced/"banks"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--databases", type=Path)
    ap.add_argument("--replay", type=Path, nargs="*")
    ap.add_argument("--field-tests", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--size", type=int, choices=IMAGE_SIZES, default=1024)
    args = ap.parse_args(argv)
    if args.dataset is None:
        ready = (samples/"manifests/observations.json").is_file() and all(
            (banks/"dense"/f"{sensor}.json").is_file() and
            (banks/f"{sensor}_96"/"database.json").is_file() for sensor in SOURCES
        )
        args.dataset = samples if ready else OUTPUT
    use_balanced = args.dataset.resolve() == samples.resolve()
    databases = args.databases or (banks if use_balanced else DATABASES)
    fields = args.field_tests or (balanced/"field-tests" if use_balanced else FIELD_TESTS)
    replay = args.replay if args.replay is not None else ([] if use_balanced else [STUDY])
    cv2.setNumThreads(1)
    with ThreadingHTTPServer(("127.0.0.1", args.port),
                             handler(args.dataset,databases,replay,args.size,fields)) as server:
        print(f"MINERAL console http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
