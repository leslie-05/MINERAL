"""Python access to the standalone MINERAL engine for the simulator and notebook."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

from mineral.config import BANKS, BUILD, IMAGE_SIZES, INSTRUMENTS
from mineral.geometry import footprint, panel_id

ATLAS_ROOT = BANKS / "dense"
ENGINE = BUILD / ("mineral_navigate.exe" if sys.platform == "win32" else "mineral_navigate")


@dataclass(frozen=True)
class Reference:
    prefix: Path

    def __post_init__(self):
        if self.prefix.name not in INSTRUMENTS:
            raise ValueError("Expected a TC or MI reference bank")
        levels = [self.prefix, *(self.prefix.with_name(f"{self.prefix.name}_{level}") for level in (80,56,40,32))]
        required = [self.raster, *(p.with_suffix(".detail.p4") for p in levels)]
        if not all(path.is_file() for path in required):
            raise FileNotFoundError(f"Incomplete dense reference bank {self.prefix}")
        object.__setattr__(self, "bytes", sum(path.stat().st_size for path in required))

    @property
    def raster(self):
        return self.prefix.with_suffix(".bin")


class Navigator:
    def __init__(self, reference, size, executable=ENGINE):
        if size not in IMAGE_SIZES:
            raise ValueError("Unsupported processing resolution")
        if not executable.is_file():
            raise FileNotFoundError("Run python -m mineral setup to build MINERAL")
        self.command = (str(executable), str(reference.prefix), str(size), "-")
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, encoding="utf-8", bufsize=1)
        return self

    def __exit__(self, *exc):
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.stderr.close()
        self.process.wait()

    def step(self, path, prior=None):
        request = str(Path(path).resolve())
        if any(value in request for value in ("\n","\r","\t")):
            raise ValueError("Unsupported character in observation filename")
        if prior is not None:
            request += f"\t{prior[0]:.12f} {prior[1]:.12f}"
        self.process.stdin.write(request + "\n")
        self.process.stdin.flush()
        response = self.process.stdout.readline()
        if not response:
            error = self.process.stderr.read().strip()
            raise RuntimeError(error or "The navigation engine stopped")
        return json.loads(response)


def packet(result, prior):
    pose = result["pose"]
    if pose:
        pose = {**pose, "footprint": footprint(pose["lon"],pose["lat"],pose["altitude_km"])}
    matches = result["matches"]
    candidates = [{"score":s,"lon":lon,"lat":lat,"altitude_km":h,"panel":panel_id(lon,lat)}
                  for s,lon,lat,h in result["candidates"][:14]]
    stats = {
        "total_ms":result["total_ms"], "peak_rss_bytes":result["peak_bytes"],
        "load_ms":result["load_ms"],"load_rss_bytes":result["load_rss_bytes"],
        "reference_ms":result["reference_ms"],
        "matching_ms":result["matching_ms"],"matching_rss_bytes":result["match_rss_bytes"],
        "pose_ms":result["pose_ms"],"pose_rss_bytes":result["pose_rss_bytes"],
        "local_failure_ms":result["local_failure_ms"],
    }
    return {
        "status":"successful" if pose else "rejected", "reason":"" if pose else "Insufficient distributed image agreement",
        "panel":pose["panel"] if pose else None, "leading_panel":candidates[0]["panel"] if candidates else None,
        "pose":pose, "confidence":result["evidence"] if result["evidence"] >= 0 else None,
        "confidence_margin":result["verification_margin"], "candidates":candidates,
        "searched":result["searched"], "method":result["method"], "local_failed":result["local_failure"],
        "previous":prior, "matched_xy":[m[:2] for m in matches], "reference_lonlat":[m[2:4] for m in matches],
        "metrics":stats,
    }
