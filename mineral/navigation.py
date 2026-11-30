"""Reproducible comparisons, with truth confined to evaluation."""
from contextlib import contextmanager
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil

if sys.platform != "win32":
    import resource

from mineral.config import BANKS
from mineral.database import DISTANCE_LIMITS
from mineral.geometry import panel_id

DATABASES = BANKS
MODES = ("lost", "tracking")


class Navigation:
    """Use the previous accepted estimate until local and global search both fail."""
    def __init__(self, matcher, mode):
        if mode not in MODES:
            raise ValueError("Unknown navigation mode")
        self.matcher, self.mode = matcher, mode
        self.prior = None

    def step(self, image):
        result = self.matcher.step(image, self.prior)
        pose = result["pose"]
        self.prior = ((pose["lon"], pose["lat"]) if self.mode == "tracking" and pose
                      and panel_id(pose["lon"], pose["lat"]) is not None else None)
        return result


ALL_PANELS = tuple(range(40))

class ResourceTrace:
    """Process RSS samples including OpenCV, native matching and mapped pages."""
    def __init__(self):
        self.process = psutil.Process()
        self.base = self.rss()
        self.name = "other"
        self.samples = {}
        self.times = {}
        self.stop = Event()
        self.thread = Thread(target=self.sample_loop,daemon=True)
        self.thread.start()

    def rss(self):
        return self.process.memory_info().rss

    def sample(self):
        name = self.name
        self.samples.setdefault(name,[]).append(self.rss())

    def sample_loop(self):
        while not self.stop.wait(.002):
            self.sample()

    @contextmanager
    def stage(self,name):
        self.name = name
        before = perf_counter()
        self.sample()
        try:
            yield
        finally:
            self.sample()
            self.times[name] = self.times.get(name,0)+(perf_counter()-before)*1000
            self.name = "other"

    def finish(self,total):
        self.stop.set()
        self.thread.join()
        rss = max([self.base]+[max(x) for x in self.samples.values()])
        if sys.platform == "win32":
            lifetime = self.process.memory_info().peak_wset
        else:
            lifetime = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        return {"total_ms":total,"baseline_rss_bytes":self.base,"peak_rss_bytes":rss,
                "peak_increment_bytes":max(0,rss-self.base),
                "lifetime_peak_rss_bytes":lifetime,
                **{f"{key}_ms":value for key,value in self.times.items()},
                **{f"{key}_peak_rss_bytes":max(x) for key,x in self.samples.items()},
                **{f"{key}_mean_rss_bytes":sum(x)//len(x) for key,x in self.samples.items()}}


def score_cells(rows,distances,cells,bits):
    queries,choices = np.where(rows>=0)
    labels = cells[queries,choices]
    distance = distances[queries,choices].astype("f4")
    limit = DISTANCE_LIMITS[bits]
    contrast = np.clip(distances[:,1].astype("f4")-distances[:,0],0,8)
    weight = ((limit+1-distance)/(limit+1))**2 * (1+.1*contrast[queries])/(1+.45*choices)
    votes = np.bincount(labels,weights=weight,minlength=7200)
    counts = np.bincount(labels,minlength=7200)
    active = np.flatnonzero(counts)
    order = active[np.lexsort((active,-counts[active],-votes[active]))]
    return [{"cell":int(k),"panel":int(k//3600*20 + (k%360)//18),
             "matches":int(counts[k]),"score":float(votes[k])} for k in order]
