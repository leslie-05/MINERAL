"""PDS acquisition metadata and windowed lunar mosaics."""
from collections import defaultdict
from functools import lru_cache
import gzip
import json
from math import ceil, cos, floor, radians
from pathlib import Path
import sys
from uuid import uuid4

import cv2
import numpy as np
import rasterio
from rasterio.transform import Affine, array_bounds
from rasterio.windows import Window, from_bounds
from rasterio.warp import Resampling, reproject

from mineral.config import ASSETS, RADIUS_M, WORKING_PIXELS_PER_DEGREE
from mineral.geometry import METRES_PER_DEGREE as UNIT

CRS = rasterio.crs.CRS.from_proj4(f"+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +R={RADIUS_M} +units=m +no_defs")
PERIOD = 360 * UNIT
PDS = {"TC": (1, 301989888, 2, 32766), "MI": (2, 92274688, 0, 32767)}
MI_BLEND_WIDTH = 160
MI_BLEND_HALO = 192
MI_MAX_JOIN_DIFFERENCE = 160


def read_gray(path):
    """Read a grayscale image, including paths outside the Windows code page."""
    if sys.platform == "win32":
        try:
            encoded = Path(path).read_bytes()
        except OSError:
            return None
        return cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if encoded else None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def imagery_revision(sensor):
    return 2 if sensor == "MI" else 1


def product_joins(before, after):
    return (before != after) & (before != 0) & (after != 0)


def _balance_vertical_joins(image,owners,correction,width,sigma,strip,limit,min_rows,min_strip,
                            measurement_gap,previous_width):
    changes = product_joins(owners[:,:-1],owners[:,1:])
    kernel = (1,2*round(3*sigma)+1)
    for col in np.flatnonzero(changes.sum(axis=0) >= min_rows) + 1:
        # Compare nearby strips of the two products along the join. Restrict
        # the samples to the product IDs that actually meet on each row.
        band = min(strip,col-measurement_gap,image.shape[1]-col-measurement_gap)
        if band < min_strip:
            continue
        left_id,right_id = owners[:,col-1],owners[:,col]
        left = slice(col-measurement_gap-band,col-measurement_gap)
        right = slice(col+measurement_gap,col+measurement_gap+band)
        left_valid = owners[:,left] == left_id[:,None]
        right_valid = owners[:,right] == right_id[:,None]
        left_count,right_count = left_valid.sum(axis=1),right_valid.sum(axis=1)
        measured = changes[:,col-1] & (left_count >= min_strip) & (right_count >= min_strip)
        if not measured.any():
            continue
        left_level = (image[:,left]*left_valid).sum(axis=1)/np.maximum(left_count,1)
        right_level = (image[:,right]*right_valid).sum(axis=1)/np.maximum(right_count,1)
        weights = measured.astype("f4")
        difference = ((right_level-left_level)*weights).astype("f4")
        # Smooth along the join so an individual crater contributes little.
        smooth = lambda values: cv2.GaussianBlur(values[:,None],kernel,sigmaX=0,sigmaY=sigma).ravel()
        support = smooth(weights)
        bias = np.clip(smooth(difference)/np.maximum(support,.05),
                       -limit,limit)*.5
        bias *= changes[:,col-1]
        for product,start,end,sign in (
            (left_id,max(0,col-width),col,1),
            (right_id,col,min(image.shape[1],col+width),-1),
        ):
            distances = np.abs(np.arange(start,end)-col+.5)
            distance = distances/width
            taper = (1-distance)**2*(1+2*distance)
            if previous_width:
                previous = np.minimum(1, distances/previous_width)
                taper -= (1-previous)**2*(1+2*previous)
            same_product = owners[:,start:end] == product[:,None]
            correction[:,start:end] += sign*bias[:,None]*taper*same_product


def smooth_join_offsets(image,owners,*,width=MI_BLEND_WIDTH,sigma=48,strip=16,
                        limit=MI_MAX_JOIN_DIFFERENCE,min_rows=8,min_strip=4,
                        measurement_gap=0,previous_width=0):
    """Estimate tapered brightness corrections at product joins."""
    correction = np.zeros(image.shape,"f4")
    _balance_vertical_joins(image,owners,correction,width,sigma,strip,limit,min_rows,min_strip,
                            measurement_gap,previous_width)
    _balance_vertical_joins(image.T,owners.T,correction.T,width,sigma,strip,limit,min_rows,min_strip,
                            measurement_gap,previous_width)
    return correction


def balance_product_joins(image,owners,**settings):
    """Remove local brightness steps conservatively without filling gaps."""
    correction = smooth_join_offsets(image,owners,**settings)
    return np.where(owners,np.clip(np.rint(image+correction),1,255),0).astype("u1")


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def products():
    with gzip.open(ASSETS / "products.json.gz", "rt") as f:
        return json.load(f)


def cells(bounds=()):
    for lat in range(-10, 10):
        for lon in range(360):
            if not bounds or any(s <= lat < n and (lon-w) % 360 < e-w for w,s,e,n in bounds):
                yield lon, lat


def raw_path(root, sensor, name):
    return root / "raw" / sensor / name / (name + ".lbl")


def overlap(a, b):
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return box if box[0] < box[2] and box[1] < box[3] else None


def inspect(root, sensor, name, nominal):
    path = raw_path(root, sensor, name)
    band, expected, valid_min, valid_max = PDS[sensor]
    if path.with_suffix(".img").stat().st_size != expected:
        raise ValueError("Unexpected PDS image file length")
    with rasterio.open(path) as src:
        params = src.crs.to_dict()
        radius = params.get("R", params.get("a"))
        if (params.get("proj") != "eqc" or radius != RADIUS_M or
                any(params.get(k, 0) for k in ("lat_0", "x_0", "y_0")) or src.count < band):
            raise ValueError(f"Unexpected projection or bands in {path.name}")
        transform = (Affine.translation(params.get("lon_0", 0) * UNIT, 0)
                     * Affine.scale(1 / cos(radians(params.get("lat_ts", 0))), 1)
                     * src.transform)
        mid = (transform * (src.width / 2, src.height / 2))[0]
        target = (nominal[0] + nominal[2]) / 2 * UNIT
        transform = Affine.translation(round((target-mid) / PERIOD) * PERIOD, 0) * transform
        sample = src.read(band, out_shape=(80, 80), masked=True).compressed()
        sample = sample[(sample >= valid_min) & (sample <= valid_max)]
        percentiles = np.percentile(sample, [2, 50, 98]).tolist() if sample.size else None
        return {"instrument": sensor, "id": name, "nominal": nominal,
                "native_m": abs(src.transform.a), "bounds": array_bounds(src.height, src.width, transform),
                "transform": tuple(transform)[:6], "shape": src.shape, "band": band,
                "dtype": src.dtypes[band-1], "nodata": src.nodatavals[band-1],
                "scale": src.scales[band-1], "offset": src.offsets[band-1],
                "sample_dn_p02_p50_p98": percentiles}


class SourceMosaic:
    """Read independently georeferenced products with one degree of spatial indexing."""
    def __init__(self, root, sensor, revision=None):
        self.root, self.sensor = root, sensor
        self.revision = imagery_revision(sensor) if revision is None else revision
        inventory = read_json(root / "raw/inventory.json")
        records = [r for r in inventory["available"]
                   if r["instrument"] == sensor]
        if not records:
            raise ValueError(f"The inventory has no available {sensor} products")
        samples = [r["sample_dn_p02_p50_p98"] for r in records if r["sample_dn_p02_p50_p98"]]
        anchors = inventory.get("normalization_anchors", {})
        self.anchor = (anchors[sensor] if sensor in anchors else
                       np.median(samples, axis=0) if samples else np.array([0, 50, 100]))
        self.index = defaultdict(list)
        for record in records:
            a,b,c,d = record["bounds"]
            for shift in (-PERIOD, 0, PERIOD):
                box = (a+shift,b,c+shift,d)
                for i in range(floor(box[0]/UNIT), ceil(box[2]/UNIT)):
                    for j in range(max(-11,floor(b/UNIT)), min(11,ceil(d/UNIT))):
                        self.index[i,j].append((record, box, shift))

    def tile(self, lon, lat, corrected=True):
        n = WORKING_PIXELS_PER_DEGREE[self.sensor]
        step = UNIT / n
        core_transform = Affine(step, 0, lon*UNIT-step/2, 0, -step, (lat+1)*UNIT+step/2)
        halo = MI_BLEND_HALO if self.revision == 2 and corrected else 0
        transform = core_transform*Affine.translation(-halo,-halo)
        side = n+2*halo
        box = array_bounds(side, side, transform)
        pixels = np.zeros((side, side), "u1")
        source_ids = np.zeros((side, side), "u1")
        sources = {}
        for i in range(floor(box[0]/UNIT), ceil(box[2]/UNIT)):
            for j in range(floor(box[1]/UNIT), ceil(box[3]/UNIT)):
                for record, extent, shift in self.index[i,j]:
                    area = overlap(box, extent)
                    if area:
                        sources[record["id"], shift] = record, area, shift
        for k, (record, area, shift) in enumerate(sorted(sources.values(), key=lambda t: t[0]["id"]), 1):
            self._paste(pixels, source_ids, transform, record, area, shift, k, corrected)
        if halo:
            core = np.s_[halo:halo+n,halo:halo+n]
            pixels = balance_product_joins(pixels,source_ids)[core].copy()
            source_ids = source_ids[core].copy()
        # Unregistered joins are usually butt joints in these PDS products. Flag
        # the join rather than fabricating texture or smoothing across missing data.
        seams = np.zeros(pixels.shape, "u1")
        seams[:, 1:] = product_joins(source_ids[:,:-1],source_ids[:,1:])
        seams[1:, :] |= product_joins(source_ids[:-1,:],source_ids[1:,:])
        # Include the owner across logical tile boundaries when constructing a halo.
        return pixels, seams, source_ids, core_transform, [item[0] for item in sorted(sources)]

    def _paste(self, output, owners, target, record, area, shift, code, corrected):
        n = output.shape[0]
        window = from_bounds(*area, transform=target)
        x,y = max(0, int(round(window.col_off))), max(0, int(round(window.row_off)))
        end_x = min(n, int(round(window.col_off + window.width)))
        end_y = min(n, int(round(window.row_off + window.height)))
        if end_x <= x or end_y <= y:
            return
        aff = Affine.translation(shift, 0) * Affine(*record["transform"])
        dst = target * Affine.translation(x, y)
        band, _, minimum, maximum = PDS[self.sensor]
        path = raw_path(self.root, self.sensor, record["id"])
        with rasterio.open(path) as src:
            sx, sy = (~aff) * (dst.c, dst.f)
            ix, iy = round(sx), round(sy)
            w, h = end_x-x, end_y-y
            aligned = (abs(sx-ix) < .002 and abs(sy-iy) < .002 and
                       abs(aff.a-dst.a) < 1e-6 and abs(aff.e-dst.e) < 1e-6 and
                       ix >= 0 and iy >= 0 and ix+w <= src.width and iy+h <= src.height)
            if aligned:
                raw = src.read(band, window=Window(ix, iy, w, h), masked=True)
                valid = ~np.ma.getmaskarray(raw) & (raw.data >= minimum) & (raw.data <= maximum)
                values = raw.data
            else:
                bounds = array_bounds(h,w,dst)
                read = from_bounds(*bounds, transform=aff)
                a,b = max(0,floor(read.col_off)-2), max(0,floor(read.row_off)-2)
                c,d = min(src.width,ceil(read.col_off+read.width)+2), min(src.height,ceil(read.row_off+read.height)+2)
                if c <= a or d <= b:
                    return
                win = Window(a,b,c-a,d-b)
                raw = src.read(band, window=win, masked=True).astype("f4").filled(np.nan)
                raw[(raw < minimum) | (raw > maximum)] = np.nan
                values = np.empty((h,w), "f4")
                reproject(raw, values, src_transform=aff*Affine.translation(a,b), src_crs=CRS,
                          dst_transform=dst, dst_crs=CRS, src_nodata=np.nan, dst_nodata=np.nan,
                          resampling=Resampling.bilinear)
                valid = np.isfinite(values)

        quantiles = record["sample_dn_p02_p50_p98"]
        # MI's global display range clipped whole bright and dark regions.
        # Stretch each product before doing the spatial correction at joins.
        lo, mid, hi = quantiles if self.revision == 2 and quantiles is not None else self.anchor
        gain, bias = 1.0, 0.0
        if lo == hi:
            hi = lo + 1
        if self.revision == 1 and corrected and quantiles is not None:
            a,b,c = quantiles
            gain = float(np.clip(np.sqrt((hi-lo)/max(1,c-a)), .75, 1.25))
            bias = float(np.clip((mid-b)*.5, -(hi-lo)*.20, (hi-lo)*.20)) + (1-gain)*b
        scale = 244 / (hi-lo)
        frame = output[y:end_y, x:end_x]
        who = owners[y:end_y, x:end_x]
        normalized = np.clip(np.rint((values[valid]*gain+bias-lo)*scale+6), 1, 255).astype("u1")
        if valid.all() and not frame.any():
            frame[:] = normalized.reshape(frame.shape)
            who[:] = code
            return
        incoming = np.zeros(frame.shape, "u1")
        incoming[valid] = normalized
        shared = valid & (who != 0)
        # Only wide, correlated overlaps can support local equalization and feathering.
        if min(frame.shape) >= 12 and np.count_nonzero(shared) >= 1024 and corrected:
            yl,xl = np.where(shared)
            if min(np.ptp(yl), np.ptp(xl)) >= 12:
                first, second = frame[shared][::8], incoming[shared][::8]
                if np.std(first) > 3 and np.std(second) > 3 and np.corrcoef(first, second)[0,1] > .85:
                    f = np.percentile(first,[10,50,90])
                    s = np.percentile(second,[10,50,90])
                    ratio = np.clip((f[2]-f[0])/max(1,s[2]-s[0]), .85, 1.15)
                    corrected_values = np.clip((incoming[shared]-s[1])*ratio+f[1], 1, 255)
                    a = cv2.distanceTransform((who != 0).astype("u1"), cv2.DIST_L2, 3)[shared]
                    b = cv2.distanceTransform(valid.astype("u1"), cv2.DIST_L2, 3)[shared]
                    weight = b/np.maximum(a+b, 1)
                    frame[shared] = np.rint(frame[shared]*(1-weight)+corrected_values*weight).astype("u1")
        new = valid & (who == 0)
        frame[new], who[new] = incoming[new], code


def tile_path(root, sensor, lon, lat, revision=None):
    revision = imagery_revision(sensor) if revision is None else revision
    folder = sensor if revision == 1 else f"{sensor}_v{revision}"
    return root / "panels" / folder / f"{lon%360:03d}_{lat:+03d}.tif"


def write_tile(root, sensor, lon, lat, source):
    path = tile_path(root, sensor, lon, lat, source.revision)
    if path.exists():
        return
    image,seam,owners,transform,ids = source.tile(lon,lat)
    # The third band is a per-tile product ID so halo readers can recognize unverified joins.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid4().hex}.tmp.tif")
    with rasterio.open(tmp, "w", driver="GTiff", width=image.shape[1], height=image.shape[0],
                       count=3, dtype="uint8", crs=CRS, transform=transform, tiled=True,
                       blockxsize=256, blockysize=256, compress="lzw", interleave="band") as out:
        out.write(image,1)
        out.write(seam,2)
        out.write(owners,3)
        out.update_tags(products=json.dumps(ids), source=f"ISAS/JAXA Kaguya {sensor}",
                        imagery_revision=str(source.revision))
    tmp.replace(path)


class Atlas:
    """Strip reads from prepared tiles. Missing files return zero-valued invalid pixels."""
    def __init__(self, root, sensor, lazy=False, revision=None, balance_root=None):
        self.root, self.sensor = root, sensor
        self.revision = imagery_revision(sensor) if revision is None else revision
        self.source = SourceMosaic(root,sensor,self.revision) if lazy else None
        self.balance = None
        if balance_root is not None:
            from mineral.panel_balance import BrightnessBalance
            self.balance = BrightnessBalance(balance_root, sensor)
            if self.balance.input_revision != self.revision:
                raise ValueError("Brightness calibration and prepared panels use different revisions")
        self.n = WORKING_PIXELS_PER_DEGREE[sensor]
        self.provenance = set()

    @lru_cache(maxsize=128)
    def product_ids(self, path):
        with rasterio.open(path) as src:
            return tuple(json.loads(src.tags()["products"]))

    def window(self, left, top, width, height, guard=False):
        n = self.n
        image = np.zeros((height, width), "u1")
        owner = np.zeros(image.shape, "u2") if guard or self.balance else None
        codes = {}
        for row in range(top//n, (top+height-1)//n+1):
            lat = 9-row
            if not -10 <= lat < 10:
                continue
            for col in range(left//n, (left+width-1)//n+1):
                path = tile_path(self.root, self.sensor, col, lat,self.revision)
                if not path.exists() and self.source is not None:
                    write_tile(self.root,self.sensor,col%360,lat,self.source)
                if not path.exists():
                    continue
                x,y = max(left,col*n), max(top,row*n)
                w = min(left+width,(col+1)*n)-x
                h = min(top+height,(row+1)*n)-y
                window = Window(x-col*n,y-row*n,w,h)
                sy,sx = slice(y-top,y-top+h),slice(x-left,x-left+w)
                with rasterio.open(path) as src:
                    image[sy,sx] = src.read(1,window=window)
                    ids = self.product_ids(path)
                    product_ids = src.read(3,window=window)
                    if self.balance:
                        lut = np.array([0, *(self.balance.products[name] for name in ids)], "u2")
                        owner[sy,sx] = lut[product_ids]
                    elif guard:
                        lut = np.array([0]+[codes.setdefault(name,len(codes)+1) for name in ids], "u2")
                        owner[sy,sx] = lut[product_ids]
                    if not guard:
                        used = np.unique(product_ids)
                        self.provenance.update(ids[i-1] for i in used if i)
        if self.balance:
            self.balance.apply(image, owner, left, top)
        valid = image != 0
        if guard:
            valid[:,1:] &= (owner[:,1:] == owner[:,:-1])
            valid[1:,:] &= (owner[1:,:] == owner[:-1,:])
        return image, valid

    def sample(self, longitude, latitude):
        """Bilinear camera remap with a full-validity requirement for each ray."""
        image, coverage = self.sample_with_coverage(longitude, latitude)
        return image, coverage == 1.0

    def sample_with_coverage(self, longitude, latitude):
        """Return a remapped image and the fraction with complete source support."""
        x,y = longitude*self.n, (10-latitude)*self.n
        left,top = floor(x.min())-1,floor(y.min())-1
        self.provenance.clear()
        source,valid = self.window(left, top, ceil(x.max())-left+2, ceil(y.max())-top+2)
        mx,my = (x-left).astype("f4"), (y-top).astype("f4")
        mapped = cv2.remap(source,mx,my,cv2.INTER_LINEAR)
        coverage = cv2.remap(valid.astype("u1")*255,mx,my,cv2.INTER_LINEAR)
        valid = coverage == 255
        mapped[~valid] = 0
        return mapped, float(valid.mean())
