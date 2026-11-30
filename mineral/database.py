"""Portable memory-mapped rows and MINERAL2-style Hamming buckets."""
import ctypes
import json
from functools import lru_cache
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from mineral.config import BUILD
from mineral.features import compress
from mineral.geometry import panel_bounds

BUCKETS = 1 << 16
CELL_CANDIDATES = 4
DISTANCE_LIMITS = {96:28,128:38,256:83}


def rows_dtype(bits):
    return np.dtype([("x","<u2"),("y","<u2"),("panel","u1"),("descriptor","u1",(bits//8-2,))])


def write_database(path, sensor, bits, coordinates, panels, raw, scope="full", imagery_revision=None):
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    path.parent.mkdir(parents=True,exist_ok=True)
    if len(raw) == 0 or len(raw) >= 2**31:
        raise ValueError("Database must have between 1 and 2^31−1 features")
    codes = np.empty((len(raw),bits//8), "u1")
    for start in range(0,len(raw),100_000):
        stop = min(start+100_000,len(raw))
        codes[start:stop] = compress(raw[start:stop],bits)
    keys = codes[:,0].astype("u2") | codes[:,1].astype("u2") << 8
    order = np.argsort(keys, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(keys,minlength=BUCKETS))].astype("<u4")
    dtype = rows_dtype(bits)
    counts = np.bincount(panels,minlength=40)
    temporary = Path(tempfile.mkdtemp(prefix=".building-",dir=path.parent))
    try:
        offsets.tofile(temporary/"offsets.u32")
        with (temporary/"rows.bin").open("wb") as file:
            for start in range(0,len(raw),100_000):
                idx = order[start:start+100_000]
                rows = np.empty(len(idx),dtype)
                rows["x"], rows["y"] = coordinates[idx].T
                rows["panel"], rows["descriptor"] = panels[idx],codes[idx,2:]
                rows.tofile(file)
        stats = {"version": 1, "instrument":sensor, "descriptor_bits":bits,
                 "scope":scope, "feature_count":len(raw), "panel_counts":counts.tolist(),
                 "bytes_per_feature":dtype.itemsize,
                 "descriptor_suffix_bytes":int(len(raw)*(bits//8-2)),
                 "coordinate_and_panel_bytes":5*len(raw), "bucket_index_bytes":offsets.nbytes}
        if imagery_revision is not None:
            stats["imagery_revision"] = imagery_revision
        (temporary/"database.json").write_text(json.dumps(stats,indent=2)+"\n")
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


@lru_cache(maxsize=2)
def native_match(counted=False):
    filename = {"darwin": "libmineral_match.dylib", "win32": "mineral_match.dll"}
    library = BUILD/filename.get(sys.platform, "libmineral_match.so")
    if not library.exists():
        raise FileNotFoundError("Run python -m mineral setup before matching")
    name = "mineral_match_cells_counted" if counted else "mineral_match_cells"
    try:
        function = getattr(ctypes.CDLL(str(library)), name)
    except AttributeError as exc:
        raise RuntimeError("Rebuild the ORB library with python -m mineral setup") from exc
    function.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,
                         ctypes.c_void_p,ctypes.c_uint64,ctypes.c_int,
                         ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
    function.restype = ctypes.c_uint64 if counted else None
    return function


class Database:
    def __init__(self,path):
        self.path = Path(path)
        self.meta = json.loads((self.path/"database.json").read_text())
        self.bits = self.meta["descriptor_bits"]
        self.count = self.meta["feature_count"]
        self.dtype = rows_dtype(self.bits)
        offset_path, row_path = self.path/"offsets.u32", self.path/"rows.bin"
        if (self.meta["version"] != 1 or self.bits not in (96,128,256) or
                offset_path.stat().st_size != (BUCKETS+1)*4 or row_path.stat().st_size != self.count*self.dtype.itemsize):
            raise ValueError(f"Invalid database header or file sizes in {path}")
        self.offsets = np.fromfile(offset_path,dtype="<u4")
        if self.offsets[0] or self.offsets[-1] != self.count or np.any(self.offsets[1:] < self.offsets[:-1]):
            raise ValueError(f"Invalid bucket offsets in {path}")
        self.rows = np.memmap(row_path,mode="r",dtype=self.dtype,shape=(self.count,))
        self.disk_bytes = sum((self.path/name).stat().st_size for name in ("database.json","offsets.u32","rows.bin"))

    def match(self, codes, panels):
        return self._match(codes, panels, counted=False)[:3]

    def match_counted(self, codes, panels):
        return self._match(codes, panels, counted=True)

    def _match(self, codes, panels, counted):
        codes = np.ascontiguousarray(codes,dtype="u1")
        if codes.ndim != 2 or codes.shape[1] != self.bits//8 or any(not 0 <= p < 40 for p in panels):
            raise ValueError("Descriptor length or panel selection does not match the database")
        rows = np.empty((len(codes),CELL_CANDIDATES),"i4")
        distances = np.empty(rows.shape,"u2")
        cells = np.empty(rows.shape,"u2")
        comparisons = native_match(counted)(codes.ctypes.data,len(codes),codes.shape[1],self.rows.ctypes.data,
                       self.offsets.ctypes.data,sum(1 << p for p in set(panels)),
                       DISTANCE_LIMITS[self.bits],rows.ctypes.data,distances.ctypes.data,cells.ctypes.data)
        return rows,distances,cells,comparisons

    def positions(self, indices):
        rows = self.rows[indices]
        panel = rows["panel"].astype("i4")
        lon = (panel%20*18 + rows["x"].astype("f8")*(18/65536))%360
        lat = (panel//20*10 - 10.0) + rows["y"].astype("f8")*(10/65536)
        return np.column_stack((lon,lat))


def quantize(lon,lat,panel):
    west,south,_,_ = panel_bounds(panel)
    x = np.clip(np.rint((lon-west)%360*(65536/18)),0,65535)
    y = np.clip(np.rint((lat-south)*(65536/10)),0,65535)
    return np.column_stack((x,y)).astype("<u2")
