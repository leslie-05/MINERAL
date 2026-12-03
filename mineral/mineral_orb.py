"""ORB baseline with Hamming buckets, geographic voting and robust verification."""
from contextlib import AbstractContextManager
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil

from mineral.database import Database
from mineral.features import compress, enhance, orb_features, prepare
from mineral.geometry import (METRES_PER_DEGREE, delta_lon, estimate_pose, focal_pixels,
                              local_panels, panel_id, tangent)
from mineral.imagery import read_gray
from mineral.navigation import ALL_PANELS, ResourceTrace, score_cells


def verify(database, rows, distances, cells, xy, scores, size, trace=None):
    """Fit a local north-up similarity, then verify it in spherical camera pixels."""
    candidates = []
    fits = {}
    if trace is not None:
        trace.pop("verification", None)
    for vote in scores[:18]:
        cell = vote["cell"]
        if vote["matches"] < 4:
            continue
        x, y = cell % 360, cell // 360
        options = ((np.abs(cells.astype("i4")//360-y) <= 1)
                   & (((cells.astype("i4")%360-x+1) % 360) <= 2) & (rows >= 0))
        queries, choices = np.where(options)
        quality = np.argsort(distances[queries, choices], kind="stable")
        queries, choices = queries[quality], choices[quality]
        references = rows[queries, choices]
        _, qkeep = np.unique(queries, return_index=True)
        qkeep = np.sort(qkeep)
        _, rkeep = np.unique(references[qkeep], return_index=True)
        keep = qkeep[np.sort(rkeep)[:300]]
        queries, references = queries[keep], references[keep]
        if len(queries) < 5:
            continue
        geo = database.positions(references)
        origin_lon, origin_lat = x+.5, y-9.5
        target = np.column_stack((delta_lon(geo[:, 0], origin_lon)*METRES_PER_DEGREE
                                  *np.cos(np.deg2rad(origin_lat)),
                                  (origin_lat-geo[:, 1])*METRES_PER_DEGREE))
        matches = xy[queries]
        cv2.setRNGSeed(241128)
        affine, mask = cv2.estimateAffinePartial2D(matches, target, method=cv2.RANSAC,
                                                   ransacReprojThreshold=140, maxIters=1400)
        if affine is None:
            continue
        inliers = mask.ravel().astype(bool)
        if inliers.sum() < 5 or np.min(np.ptp(matches[inliers], axis=0)) < size*.14:
            continue
        pose = estimate_pose(matches[inliers], geo[inliers], size, vote["panel"])
        if (pose is None or not 36 <= pose["altitude_km"] <= 218 or abs(pose["yaw_deg"]) > 8
                or panel_id(pose["lon"], pose["lat"]) is None):
            continue
        predicted = tangent(geo, pose["lon"], pose["lat"], pose["altitude_km"])
        angle = np.deg2rad(pose["yaw_deg"])
        rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        pixel = predicted @ rotate.T * focal_pixels(size)/(pose["altitude_km"]*1000)+(size-1)/2
        error = np.linalg.norm(pixel-matches, axis=1)
        tolerance = max(5., 105*focal_pixels(size)/(pose["altitude_km"]*1000))
        stable = inliers & (error <= tolerance)
        if stable.sum() >= 5:
            pose["panel"] = panel_id(pose["lon"], pose["lat"])
            candidates.append((int(stable.sum()), float(np.median(error[stable])),
                               pose, matches[stable], geo[stable]))
            if trace is not None:
                fits[id(pose)] = (matches, inliers, stable, vote["cell"])
    candidates.sort(key=lambda item: (-item[0], item[1]))
    if not candidates:
        return None, [], [], None, None
    votes, _, pose, source, reference = candidates[0]
    if trace is not None:
        trace["verification"] = fits[id(pose)]
    runner = next((item[0] for item in candidates[1:]
                   if abs(delta_lon(item[2]["lon"], pose["lon"])) > .2
                   or abs(item[2]["lat"]-pose["lat"]) > .2), 0)
    margin = votes-runner
    return (pose if margin >= 2 else None, source.tolist(), reference.tolist(), votes, margin)


class Orb(AbstractContextManager):
    def __init__(self, database_root, sensor, size, bits=96):
        self.database = Database(database_root / f"{sensor}_{bits}")
        self.disk_bytes = self.database.disk_bytes
        self.size = size
        self.process = psutil.Process()
        cv2.setNumThreads(1)

    def __exit__(self, *exc):
        return False

    def step(self, image, prior=None, *, trace=None):
        resources = ResourceTrace()
        start = perf_counter()
        comparisons = 0
        try:
            with resources.stage("load"):
                pixels = read_gray(image)
                if pixels is None:
                    raise ValueError(f"Could not decode {image}")
            with resources.stage("preprocessing"):
                binned = prepare(pixels, self.size)
                pixels = enhance(binned)
            with resources.stage("features"):
                xy, binary, _ = orb_features(pixels)
                codes = compress(binary, self.database.bits)
            local = local_panels(*prior) if prior is not None else ()
            panels = local or ALL_PANELS
            method = "local" if local else "global"
            while True:
                with resources.stage("matching"):
                    rows, distances, cells, examined = self.database.match_counted(codes, panels)
                    comparisons += examined
                with resources.stage("panel"):
                    scores = score_cells(rows, distances, cells, self.database.bits)
                    leading = list(dict.fromkeys(s["panel"] for s in scores))
                with resources.stage("pose"):
                    pose, points, geography, confidence, margin = verify(
                        self.database, rows, distances, cells, xy, scores, self.size, trace)
                if trace is not None:
                    trace.update(binned=binned, enhanced=pixels, keypoints=xy, codes=codes,
                                 descriptors=binary, rows=rows, distances=distances, cell_votes=scores)
                if pose or method != "local":
                    break
                panels, method = ALL_PANELS, "reacquisition"
        finally:
            metrics = resources.finish((perf_counter()-start)*1000)
        return {"status": "successful" if pose else "rejected", "pose": pose,
                "method": method, "local_failed": method == "reacquisition", "previous": prior,
                "searched": list(panels), "panel_ranking": leading,
                "leading_panel": leading[0] if leading else None,
                "confidence": confidence, "confidence_margin": margin,
                "matched_xy": points, "reference_lonlat": geography, "metrics": metrics,
                "features": len(codes), "retained_candidates": int(np.count_nonzero(rows >= 0)),
                "comparisons": comparisons,
                "candidates": [{"panel": s["panel"], "score": s["score"],
                                "lon": s["cell"]%360+.5, "lat": s["cell"]//360-9.5}
                               for s in scores[:14]]}
