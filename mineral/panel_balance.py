"""Calibrate prepared panels and apply the brightness field at any atlas resolution."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling

from mineral.config import WORKING_PIXELS_PER_DEGREE
from mineral.imagery import cells, imagery_revision, read_json, save_json, smooth_join_offsets, tile_path


CALIBRATION_PPD = 128
REVISION = 3
TC_SETTINGS = {"width": 24, "sigma": 6, "strip": 4, "limit": 128, "min_rows": 4, "min_strip": 3}
MI_SETTINGS = {"width": 46, "sigma": 10, "strip": 8, "limit": 110, "min_rows": 4,
               "min_strip": 5, "measurement_gap": 12, "previous_width": 10}
MI_RESIDUAL = {"width": 12, "sigma": 9, "strip": 1, "limit": 28, "min_rows": 4, "min_strip": 1}
SHAPE = (20 * CALIBRATION_PPD, 360 * CALIBRATION_PPD)


def read_degree(path, ppd):
    with rasterio.open(path) as src:
        names = tuple(json.loads(src.tags()["products"]))
        gray = src.read(1, out_shape=(ppd, ppd), resampling=Resampling.average)
        owner = src.read(3, out_shape=(ppd, ppd), resampling=Resampling.nearest)
    gray[owner == 0] = 0
    np.maximum(gray, 1, out=gray, where=owner != 0)
    return gray, owner, names


def degree_grid(panels, sensor, workers):
    ppd = CALIBRATION_PPD
    image = np.zeros(SHAPE, "u1")
    owners = np.zeros(SHAPE, "u2")
    names = {}
    grid = list(cells())

    def read(key):
        return read_degree(tile_path(panels, sensor, *key), ppd)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Keep the submitted read window bounded when one GeoTIFF is slow.
        for start in range(0, len(grid), 256):
            batch = grid[start:start+256]
            for (lon, lat), (gray, product_ids, products) in zip(batch, pool.map(read, batch)):
                x, y = lon * ppd, (9 - lat) * ppd
                index = np.s_[y:y+ppd, x:x+ppd]
                image[index] = gray
                lut = np.asarray([0, *(names.setdefault(name, len(names)+1) for name in products)], "u2")
                owners[index] = lut[product_ids]
            if start % 1024 == 0 or start + len(batch) == len(grid):
                print(f"{sensor} calibration input {start+len(batch):,}/{len(grid):,} degrees", flush=True)
    return image, owners, names


def build(panels, output, sensor, workers):
    folder = output / sensor
    stamp = folder / "balance.json"
    settings = MI_SETTINGS if sensor == "MI" else TC_SETTINGS
    identity = {"imagery_revision": REVISION, "input_imagery_revision": imagery_revision(sensor),
                "panels": str(panels.resolve()), "pixels_per_degree": CALIBRATION_PPD, **settings}
    if sensor == "MI":
        identity["residual"] = MI_RESIDUAL
    if stamp.is_file():
        if read_json(stamp)["calibration"] != identity:
            raise ValueError(f"Choose a separate output directory for a changed calibration ({folder})")
        return
    folder.mkdir(parents=True, exist_ok=True)
    base, owners, names = degree_grid(panels, sensor, workers)
    np.save(folder/"original.npy", base)
    np.save(folder/"owners.npy", owners)
    field = np.lib.format.open_memmap(folder/"offsets.npy", "w+", dtype="i1", shape=SHAPE)
    halo = 80
    length = SHAPE[1]
    for x in range(0, length, 8 * CALIBRATION_PPD):
        width = min(8 * CALIBRATION_PPD, length-x)
        columns = np.arange(x-halo, x+width+halo) % length
        image, products = base[:, columns], owners[:, columns]
        offsets = smooth_join_offsets(image, products, **settings)
        if sensor == "MI":
            # MI v2 already corrects the immediate step. Widen its ramp smoothly,
            # then estimate the remaining step from the adjoining pixels.
            intermediate = np.clip(np.rint(image+offsets), 1, 255).astype("u1")
            offsets += smooth_join_offsets(intermediate, products, **MI_RESIDUAL)
        # Sparse corrections below one gray level do not need native rendering.
        field[:, x:x+width] = np.clip(np.rint(offsets[:, halo:halo+width]), -127, 127).astype("i1")
    field.flush()
    del field
    save_json(stamp, {"calibration": identity, "products": names})
    print(f"{sensor} calibration complete", flush=True)


class BrightnessBalance:
    """Use product ownership to interpolate offsets without blending across joins."""
    def __init__(self, root, sensor):
        self.folder = Path(root) / sensor
        metadata = read_json(self.folder / "balance.json")
        self.products = metadata["products"]
        self.revision = metadata["calibration"]["imagery_revision"]
        if self.revision != REVISION:
            raise ValueError(f"Unsupported brightness calibration revision {self.revision}")
        self.input_revision = metadata["calibration"]["input_imagery_revision"]
        self.offsets = np.load(self.folder/"offsets.npy", mmap_mode="r")
        self.owners = np.load(self.folder/"owners.npy", mmap_mode="r")
        self.scale = WORKING_PIXELS_PER_DEGREE[sensor] // CALIBRATION_PPD

    def apply(self, image, owners, left, top):
        height, width = image.shape
        scale = self.scale
        # The halo supplies both interpolation neighbors at degree boundaries.
        x0, y0 = left//scale-1, top//scale-1
        x1, y1 = (left+width-1)//scale+2, (top+height-1)//scale+2
        columns = np.arange(x0, x1) % self.offsets.shape[1]
        rows = np.clip(np.arange(y0, y1), 0, self.offsets.shape[0]-1)
        low = self.offsets[np.ix_(rows, columns)]
        if not low.any():
            return
        codes = self.owners[np.ix_(rows, columns)]
        for product in np.unique(codes[low != 0]):
            if not product:
                continue
            same = codes == product
            ys, xs = np.nonzero(same & (low != 0))
            xa, xb = max(0, int(xs.min())-1), min(low.shape[1], int(xs.max())+2)
            ya, yb = max(0, int(ys.min())-1), min(low.shape[0], int(ys.max())+2)
            ox, oy = (x0+xa)*scale-left, (y0+ya)*scale-top
            size = ((xb-xa)*scale, (yb-ya)*scale)
            lx, rx = max(0, ox), min(width, ox+size[0])
            ty, by = max(0, oy), min(height, oy+size[1])
            if rx <= lx or by <= ty:
                continue
            crop = np.s_[ty-oy:by-oy, lx-ox:rx-ox]
            shape = np.s_[ya:yb, xa:xb]
            target = image[ty:by, lx:rx]
            weight = same[shape].astype("f4")
            support = cv2.resize(weight, size, interpolation=cv2.INTER_LINEAR)[crop]
            bias = cv2.resize(low[shape]*weight, size, interpolation=cv2.INTER_LINEAR)[crop]
            valid = (owners[ty:by, lx:rx] == product) & (support > .001) & (target != 0)
            target[valid] = np.clip(np.rint(target[valid] + bias[valid]/support[valid]), 1, 255)

    def reduced(self):
        base = np.load(self.folder/"original.npy", mmap_mode="r")
        return np.where(base, np.clip(base.astype("i2")+self.offsets, 1, 255), 0).astype("u1")
