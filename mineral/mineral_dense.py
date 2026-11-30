"""Release interface to the preserved native dense engine."""
from mineral.dense_navigation import Navigator, Reference, packet

import psutil


class Dense:
    def __init__(self, database_root, sensor, size):
        self.reference = Reference(database_root / "dense" / sensor)
        self.navigator = Navigator(self.reference, size)
        self.disk_bytes = self.reference.bytes

    def __enter__(self):
        self.navigator.__enter__()
        self.process = psutil.Process(self.navigator.process.pid)
        return self

    def __exit__(self, *exc):
        self.navigator.__exit__(*exc)

    def step(self, image, prior=None):
        raw = self.navigator.step(image, prior)
        result = packet(raw, prior)
        result["panel_ranking"] = sorted(
            (p for p, score in enumerate(raw["panel_scores"]) if score > -2),
            key=lambda p: (-raw["panel_scores"][p], p),
        )
        result["leading_panel"] = next(iter(result["panel_ranking"]), None)
        result["comparisons"] = None  # The frozen native engine exposes shortlisted peaks.
        result["retained_candidates"] = len(raw["candidates"])
        result["metrics"]["baseline_rss_bytes"] = raw["start_rss_bytes"]
        return result
