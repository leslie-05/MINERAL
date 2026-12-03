"""Build both production atlas banks from the verified Kaguya inventory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling

from mineral.config import ASSETS, INSTRUMENTS
from mineral.dense_navigation import ATLAS_ROOT
from mineral.imagery import PDS, raw_path, read_json, save_json

PPD = 128
LEVELS = (128, 80, 56, 40, 32)


def render(record,root,sensor):
    w,s,e,n=record["nominal"]
    band,_,valid_min,valid_max=PDS[sensor]
    h,width=(n-s)*PPD,(e-w)*PPD
    with rasterio.open(raw_path(root,sensor,record["id"])) as src:
        # Keep an intermediate second sample per axis, then area-average.
        source=src.read(band,out_shape=(h*2,width*2),resampling=Resampling.nearest,masked=True)
    valid=~np.ma.getmaskarray(source)&(source.data>=valid_min)&(source.data<=valid_max)
    count=cv2.resize(valid.astype("f4"),(width,h),interpolation=cv2.INTER_AREA)
    total=cv2.resize(np.where(valid,source.data,0).astype("f4"),(width,h),interpolation=cv2.INTER_AREA)
    values=total/np.maximum(count,.25)
    # Matched local tone scales keep ORB and dense patches out of the clip plateaus.
    quant=record["sample_dn_p02_p50_p98"]
    if quant is None:
        return w,s,e,n,np.zeros((h,width),"u1")
    low,_,high=quant
    result=np.clip(np.rint((values-low)*215/max(high-low,1)+20),1,255).astype("u1")
    result[count<.5]=0
    return w,s,e,n,result


def build_intensity(root,output,sensor,workers,balance=None):
    output.mkdir(parents=True,exist_ok=True)
    bank=output/f"{sensor}.bin"
    meta=output/f"{sensor}.json"
    if meta.is_file() and bank.is_file():
        if read_json(meta).get("imagery_revision") != (balance.revision if balance else None):
            raise ValueError(f"Use a separate staging directory for changed imagery ({output})")
        return
    shape=(20*PPD,360*PPD)
    temp=bank.with_suffix(".tmp")
    image=np.memmap(temp,mode="w+",dtype="u1",shape=shape)
    if balance:
        image[:] = balance.reduced()
    else:
        inventory=read_json(root/"raw/inventory.json")["available"]
        products=[r for r in inventory if r["instrument"]==sensor]
        with ThreadPoolExecutor(workers) as pool:
            for i,(w,s,e,n,tile) in enumerate(pool.map(lambda rec:render(rec,root,sensor),products),1):
                x,y=w*PPD,(10-n)*PPD
                height,width=tile.shape
                cut=slice(max(0,-y),min(height,shape[0]-y))
                target=image[max(0,y):min(shape[0],y+height),x:x+width]
                patch=tile[cut]
                target[patch>0]=patch[patch>0]
                if i%500==0 or i==len(products):
                    print(sensor,i,len(products),flush=True)
    image.flush()
    del image
    temp.replace(bank)
    description = {"instrument":sensor,"px_per_degree":PPD,"shape":shape,"bytes":bank.stat().st_size}
    if balance:
        description["imagery_revision"] = balance.revision
    save_json(meta,description)


def build_pyramid(folder, sensor):
    cv2.setNumThreads(1)
    base = np.memmap(folder / f"{sensor}.bin", mode="r", dtype="u1", shape=(20 * PPD, 360 * PPD))
    for level in sorted(set(LEVELS) - {PPD}):
        path = folder / f"{sensor}_{level}.bin"
        if path.is_file() and path.stat().st_size == 7200 * level * level:
            continue
        temp = path.with_suffix(".tmp")
        out = np.memmap(temp, mode="w+", dtype="u1", shape=(20 * level, 360 * level))
        for degree in range(20):
            chunk = base[degree * PPD:(degree + 1) * PPD]
            out[degree * level:(degree + 1) * level] = cv2.resize(
                chunk, (out.shape[1], level), interpolation=cv2.INTER_AREA)
        out.flush()
        del out
        temp.replace(path)


def box(values, radius):
    k = 2 * radius + 1
    return cv2.blur(values, (k, k), borderType=cv2.BORDER_REPLICATE)


def detail(image):
    values = image.astype("f4")
    valid = (image != 0).astype("f4")
    small = box(values, 1) / np.maximum(box(valid, 1), .1)
    standard = small - box(small * valid, 3) / np.maximum(box(valid, 3), .1)
    variance = box(standard ** 2 * valid, 3) / np.maximum(box(valid, 3), .1)
    normalized = standard / np.sqrt(np.maximum(variance, 9))
    result = np.clip(np.rint(128 + normalized * 26), 1, 255).astype("u1")
    result[valid == 0] = 0
    return result


def build_detail(folder, sensor, ppd):
    prefix = sensor if ppd == 128 else f"{sensor}_{ppd}"
    path = folder / f"{prefix}.detail.bin"
    if path.is_file() and path.stat().st_size == 7200 * ppd ** 2:
        return
    source = np.memmap(folder / f"{prefix}.bin", mode="r", dtype="u1", shape=(20*ppd,360*ppd))
    temp = path.with_suffix(".tmp")
    out = np.memmap(temp, mode="w+", dtype="u1", shape=source.shape)
    halo = 8
    for x in range(0, source.shape[1], 5 * ppd):
        w = min(5 * ppd, source.shape[1] - x)
        cols = np.arange(x-halo, x+w+halo) % source.shape[1]
        patch = detail(source[:, cols])
        out[:, x:x+w] = patch[:, halo:halo+w]
    out.flush()
    del out
    temp.replace(path)


def pack(path, ppd):
    dest = path.with_suffix(".p4")
    if dest.is_file() and dest.stat().st_size == 3600*ppd*ppd:
        return
    values = np.memmap(path, mode="r", dtype="u1", shape=(20*ppd,360*ppd))
    temp = dest.with_suffix(".tmp")
    out = np.memmap(temp, mode="w+", dtype="u1", shape=(20*ppd,180*ppd))
    for row in range(0, values.shape[0], 64):
        chunk = values[row:row+64]
        q = np.where(chunk, np.clip((chunk.astype("u2")+8)//16,1,15),0).astype("u1")
        out[row:row+64] = q[:,::2] | (q[:,1::2] << 4)
    out.flush()
    del out
    temp.replace(dest)


def deploy(source, destination):
    if destination.exists() and source.samefile(destination):
        return
    temp = destination.with_suffix(destination.suffix + ".new")
    if temp.exists():
        temp.unlink()
    try:
        os.link(source, temp)
    except OSError:
        shutil.copyfile(source, temp)
    temp.replace(destination)


def build(args):
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    for sensor in args.instrument:
        balance = None
        if args.balance_root:
            from mineral.panel_balance import BrightnessBalance, CALIBRATION_PPD
            if CALIBRATION_PPD != PPD:
                raise ValueError("Brightness calibration must use the Dense base resolution")
            balance = BrightnessBalance(args.balance_root, sensor)
            existing = args.output/f"{sensor}.json"
            if existing.is_file() and read_json(existing).get("imagery_revision") != balance.revision:
                raise ValueError(f"Use a separate output directory for changed imagery ({args.output})")
        build_intensity(args.data_root,args.staging,sensor,args.workers,balance)
        build_pyramid(args.staging,sensor)
        paths = [args.staging/f"{sensor}.bin"]
        for ppd in LEVELS:
            build_detail(args.staging,sensor,ppd)
            name = sensor if ppd == PPD else f"{sensor}_{ppd}"
            path = args.staging/f"{name}.detail.bin"
            pack(path,ppd)
            paths.append(path.with_suffix(".p4"))
        coverage = np.zeros((20,360), dtype="f4")
        raster = np.memmap(paths[0],mode="r",dtype="u1",shape=(20*PPD,360*PPD))
        for y in range(20):
            chunk = raster[y*PPD:(y+1)*PPD]
            coverage[y] = np.mean(chunk.reshape(PPD,360,PPD)>0,axis=(0,2))
        files = {}
        for source in paths:
            deploy(source,args.output/source.name)
            with source.open("rb") as stream:
                files[source.name] = {"bytes":source.stat().st_size,"sha256":hashlib.file_digest(stream,"sha256").hexdigest()}
        meta = {"format":1,"instrument":sensor,"longitude_deg":[0,360],"latitude_deg":[-10,10],
                "panels":40,"levels_px_per_degree":list(LEVELS),"bytes":sum(x["bytes"] for x in files.values()),
                "source_coverage":float(coverage.mean()),"missing_degree_cells":int(np.sum(coverage==0)),"files":files}
        if balance:
            meta["imagery_revision"] = balance.revision
            meta["brightness_balanced"] = True
        path = args.output/f"{sensor}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta,indent=2)+"\n")
        tmp.replace(path)
        print(sensor,meta["bytes"],f"{meta['source_coverage']:.3%} valid atlas pixels",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=ASSETS)
    parser.add_argument("--staging",type=Path,default=ASSETS/".dense-staging")
    parser.add_argument("--output",type=Path,default=ATLAS_ROOT)
    parser.add_argument("--instrument",choices=INSTRUMENTS,nargs="+",default=INSTRUMENTS)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--balance-root",type=Path)
    build(parser.parse_args())
