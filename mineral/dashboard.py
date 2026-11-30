"""Serve the MINERAL console with saved measurements and live navigation."""
import argparse
from collections import OrderedDict, defaultdict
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

from mineral.config import ASSETS, STUDY
from mineral.navigation import DATABASES, MODES
from mineral.matchers import METHODS
from mineral.geometry import delta_lon, footprint, surface_error_m
from mineral.imagery import read_json
from mineral.simulate import OUTPUT, SOURCES, VARIANTS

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


def reference_view(root, source, lon, lat, altitude, points):
    ppd = 128
    footprint_lon = [delta_lon(x, lon) for x, _ in footprint(lon, lat, altitude)]
    width = max(32, round(1.25*np.ptp(footprint_lon)*ppd))
    left, top = round(lon*ppd-width/2), round((10-lat)*ppd-width/2)
    x = (left+np.arange(width)) % (360*ppd)
    y = top+np.arange(width)
    valid = (y >= 0) & (y < 20*ppd)
    raster = np.memmap(root/"dense"/f"{source}.bin", mode="r", dtype="u1", shape=(20*ppd, 360*ppd))
    image = np.zeros((width, width), "u1")
    image[valid] = raster[np.ix_(y[valid], x)]
    resized = cv2.resize(image, (360, 360), interpolation=cv2.INTER_CUBIC)
    hits = [[.5+delta_lon(a, (left+width/2)/ppd)*ppd/width, ((10-b)*ppd-top)/width] for a,b in points]
    return resized, hits


def handler(dataset, databases, replay, size):
    lock = Lock()
    records = {}
    for path in sorted((dataset/"trajectories").glob("*.json")):
        trial = read_json(path)
        for sensor in SOURCES:
            rows = [r for r in trial["observations"] if r["instrument"] == sensor]
            if rows and (dataset/rows[0]["images"]["original"]["path"]).is_file():
                records[sensor, path.stem] = rows
    frozen = defaultdict(list)
    for directory in replay:
        for path, member in replay_files(directory):
            parts = Path(member or path.name).stem.rsplit("-",5)
            if len(parts) != 6:
                continue
            trajectory, source, mode, variant, method, _ = parts
            if (source,trajectory) in records and mode in MODES and variant in VARIANTS and method in METHODS:
                frozen[source,trajectory,mode,variant,method].append((path,member))

    @lru_cache(maxsize=24)
    def replay_shard(path, member):
        return {entry["row"]["frame"]:entry["result"] for entry in read_replay(path,member)
                if entry["row"]["width"] == size}

    def recorded(key, index):
        for path, member in frozen.get(key, ()):
            value = replay_shard(path,member).get(index)
            if value is not None:
                return value
        return None

    live = OrderedDict()
    rss_base = psutil.Process().memory_info().rss

    def query(params):
        source, trajectory = params["source"], params["trajectory"]
        variant, mode, method = params["variant"], params["mode"], params["method"]
        frame = int(params["frame"])
        if (source, trajectory) not in records or variant not in VARIANTS or mode not in MODES or method not in METHODS:
            raise ValueError("Invalid experiment selection")
        rows = records[source, trajectory]
        if not 0 <= frame < len(rows):
            raise ValueError("Frame is out of range")
        return rows, frame, (source, trajectory, mode, variant, method)

    def observation(row, variant):
        path = dataset/row["images"][variant]["path"]
        if not path.resolve().is_relative_to(dataset.resolve()):
            raise ValueError("Invalid observation path")
        return path

    def get_result(rows, index, key):
        measured = recorded(key,index)
        if measured is not None:
            return measured, "recorded"
        if (*key, index) in live:
            live.move_to_end((*key, index))
            return live[*key, index], "live"
        source, _, mode, variant, algorithm = key
        command = [sys.executable, "-m", "mineral.live", algorithm, source,
                   str(size), str(databases)]
        prior = None
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, bufsize=1) as process:
            try:
                for i in range(0 if mode == "tracking" else index, index+1):
                    result = live.get((*key,i)) or recorded(key,i)
                    if result is None:
                        request = {"image": str(observation(rows[i],variant)), "prior": prior}
                        process.stdin.write(json.dumps(request)+"\n")
                        process.stdin.flush()
                        line = process.stdout.readline()
                        if not line:
                            raise RuntimeError(process.stderr.read().strip() or "Matcher stopped")
                        result = json.loads(line)
                        live[*key,i] = result
                        if len(live) > 200:
                            live.popitem(last=False)
                    pose = result["pose"]
                    if mode == "tracking":
                        prior = ((pose["lon"],pose["lat"]) if pose and abs(pose["lat"]) <= 10 else None)
            finally:
                process.stdin.close()
        return result, "live"

    @lru_cache(maxsize=24)
    def reference(key, index, centred_lon, centred_lat, altitude, points):
        image, hits = reference_view(databases, key[0], centred_lon, centred_lat, altitude, points)
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Reference render failed")
        return png.tobytes(), hits

    def reference_for(rows, index, key, result):
        pose = result["pose"] or next(iter(result["candidates"]), None)
        if pose is None:
            return None, []
        return reference(key, index, pose["lon"], pose["lat"],
                         pose.get("altitude_km") or rows[index]["altitude_km"],
                         tuple(map(tuple, result["reference_lonlat"])))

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
                                "trajectories": [{"source": source, "id": name, "frames": len(rows),
                                                  "altitude": rows[0]["altitude_bin_km"],
                                                  "start_latitude": rows[0]["lat"],
                                                  "end_latitude": rows[-1]["lat"]}
                                                 for (source,name), rows in records.items() if rows]})
                elif route.path == "/api/basemap":
                    sensor = args["source"]
                    if sensor not in SOURCES:
                        raise ValueError("Invalid basemap source")
                    self.reply((ASSETS/"basemap"/f"{sensor}.png").read_bytes(), "image/png")
                elif route.path in ("/api/frame", "/api/image", "/api/reference"):
                    rows, index, key = query(args)
                    truth = rows[index]
                    if route.path == "/api/image":
                        self.reply(observation(truth,key[3]).read_bytes(), "image/png")
                        return
                    with lock:
                        result, origin = get_result(rows,index,key)
                        png, hits = reference_for(rows,index,key,result)
                        if route.path == "/api/reference":
                            self.reply(png, "image/png") if png else self.reply({"error": "No candidate"}, status=404)
                            return
                        pose = result["pose"]
                        error = (surface_error_m(pose["lon"],pose["lat"],truth["lon"],truth["lat"])/1000
                                 if pose else None)
                        track = []
                        for i, record in enumerate(rows):
                            stage = live.get((*key,i)) or recorded(key,i)
                            track.append({"lon": record["lon"], "lat": record["lat"],
                                          "pose": stage["pose"] if i <= index and stage else None,
                                          "status": stage["status"] if i <= index and stage else None})
                        rss = psutil.Process().memory_info().rss
                        self.reply({"truth": truth, "result": result, "origin": origin, "track": track,
                                    "error_km": error, "reference_available": png is not None,
                                    "reference_xy": hits, "viewer_baseline_rss_bytes": rss_base,
                                    "viewer_current_rss_bytes": rss})
                else:
                    self.reply({"error": "Route unavailable"}, status=404)
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                self.reply({"error": str(exc)}, status=400)

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=OUTPUT)
    ap.add_argument("--databases", type=Path, default=DATABASES)
    ap.add_argument("--replay", type=Path, nargs="*", default=[STUDY])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--size", type=int, choices=(512, 1024, 2048), default=1024)
    args = ap.parse_args(argv)
    cv2.setNumThreads(1)
    with ThreadingHTTPServer(("127.0.0.1", args.port),
                             handler(args.dataset, args.databases, args.replay, args.size)) as server:
        print(f"MINERAL console http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
