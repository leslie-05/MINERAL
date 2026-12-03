"""Extract geographically balanced ORB rows and write the reference banks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np

from mineral.config import ASSETS, BANKS, DESCRIPTOR_BITS, INSTRUMENTS
from mineral.database import quantize, write_database
from mineral.features import enhance, orb_features
from mineral.geometry import panel_id
from mineral.imagery import Atlas, cells, imagery_revision, save_json, tile_path


def build_block(atlas, lon, lat, *, trace=None):
    n = atlas.n
    halo = 192
    src, valid = atlas.window(lon*n-halo, (9-lat)*n-halo, n+2*halo,n+2*halo,guard=True)
    if trace is not None:
        trace.update(atlas=src, halo=halo, core=n, scales=[])
    retained_points, retained_desc = [], []
    for factor, quota in [(1,9),(2,3),(4,2)]:
        side = src.shape[0]//factor
        im = src if factor == 1 else cv2.resize(src,(side,side),interpolation=cv2.INTER_AREA)
        mask = valid if factor == 1 else cv2.resize(valid.astype("f4"),(side,side),
                                                   interpolation=cv2.INTER_AREA) > .999
        if not mask.any():
            continue
        prepared = enhance(im,mask)
        xy, desc, response = orb_features(prepared, max(2400, quota*420),mask)
        xy = (xy+.5)*factor-.5-halo
        inside = (xy >= 0).all(axis=1) & (xy < n).all(axis=1)
        xy, desc, response = xy[inside],desc[inside],response[inside]
        counts = np.zeros((8,8),int)
        chosen = []
        for k in np.argsort(-response,kind="stable"):
            i,j = np.floor(xy[k]*8/n).astype(int)
            if counts[j,i] < quota:
                counts[j,i] += 1
                chosen.append(k)
        retained_points.append(xy[chosen])
        retained_desc.append(desc[chosen])
        if trace is not None:
            trace["scales"].append((factor, quota, prepared, xy[chosen]))
    if not retained_points:
        return np.empty((0,2),"<u2"),np.empty((0,32),"u1")
    xy, desc = np.concatenate(retained_points), np.concatenate(retained_desc)
    # Multiple scales may retain different descriptors at the same structure.
    # Suppress repeated descriptors within a two-native-pixel coordinate bin.
    fingerprint = np.column_stack((np.rint(xy/2).astype("i2"),desc[:,:6].astype("i2")))
    _, unique = np.unique(fingerprint,axis=0,return_index=True)
    xy, desc = xy[unique],desc[unique]
    panel = panel_id(lon+.5,lat+.5)
    return quantize(lon+xy[:,0]/n,lat+1-xy[:,1]/n,panel),desc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=ASSETS)
    p.add_argument("--database-root",type=Path,default=BANKS)
    p.add_argument("--instrument", choices=INSTRUMENTS, nargs="+", default=INSTRUMENTS)
    p.add_argument("--bounds",type=int,nargs=4,action="append")
    p.add_argument("--bits",type=int,nargs="+",choices=(96,128,256),default=DESCRIPTOR_BITS)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--balance-root",type=Path)
    p.add_argument("--follow-preparation",action="store_true",
                   help="Wait for all input halo blocks while prepare_panels is running")
    args = p.parse_args(argv)
    if args.bounds and args.database_root.resolve() == (BANKS).resolve():
        p.error("Use a separate database root for a scoped validation build")
    grid = list(cells(args.bounds))
    cv2.setNumThreads(1)
    for sensor in args.instrument:
        paths = {bits:args.database_root/f"{sensor}_{bits}" for bits in args.bits}
        atlas = Atlas(args.data_root,sensor,balance_root=args.balance_root)
        revision = atlas.balance.revision if atlas.balance else imagery_revision(sensor)
        for path in paths.values():
            if path.exists() and json.loads((path/"database.json").read_text()).get("imagery_revision",1) != revision:
                raise ValueError(f"{path} uses older imagery. Choose a separate --database-root for the revised bank.")
        if all(path.exists() for path in paths.values()):
            print(f"{sensor} selected databases already exist",flush=True)
            continue
        absent = [tile for tile in grid if not tile_path(args.data_root,sensor,*tile).is_file()]
        if absent and not args.follow_preparation:
            raise FileNotFoundError(f"{sensor}: {len(absent)} prepared blocks missing, first {absent[0]}")
        scratch = args.database_root/".features"/(sensor if revision == 1 else f"{sensor}_v{revision}")
        scratch.mkdir(parents=True,exist_ok=True)
        scope = {"bounds":args.bounds or [[0,-10,360,10]], "tiles":len(grid), "version":1}
        stamp = scratch/"scope.json"
        if stamp.exists():
            if json.loads(stamp.read_text()) != scope:
                raise ValueError(f"Feature checkpoints in {scratch} use a different scope")
        save_json(stamp,scope)

        def extract(tile):
            lon,lat = tile
            path = scratch/f"{lon:03d}_{lat:+03d}.npz"
            if not path.exists():
                if args.follow_preparation:
                    neighbours = [((lon+x)%360,lat+y) for x in (-1,0,1) for y in (-1,0,1)]
                    needed = [tile_path(args.data_root,sensor,*key) for key in neighbours if key in target_cells]
                    deadline = monotonic()+600
                    while not all(tile.is_file() for tile in needed):
                        if monotonic()>=deadline:
                            raise TimeoutError(f"Waiting for prepared {sensor} blocks around {lon}°, {lat}°")
                        sleep(2)
                positions,desc = build_block(atlas,lon,lat)
                temp = path.with_suffix(".tmp.npz")
                np.savez(temp,positions=positions,desc=desc)
                temp.replace(path)
            return path

        target_cells = set(grid)
        checkpoints = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i,path in enumerate(pool.map(extract,grid),1):
                checkpoints.append(path)
                if i%100==0 or i==len(grid):
                    print(f"{sensor}: features for {i:,}/{len(grid):,} blocks",flush=True)
        coords,raw,panels = [],[],[]
        for tile,path in zip(grid,checkpoints):
            with np.load(path) as data:
                coords.append(data["positions"])
                raw.append(data["desc"])
            panels.append(np.full(len(coords[-1]),panel_id(tile[0]+.5,tile[1]+.5),"u1"))
        coords,raw,panels = np.concatenate(coords),np.concatenate(raw),np.concatenate(panels)
        for bits,path in paths.items():
            if not path.exists():
                write_database(path,sensor,bits,coords,panels,raw,
                               "pilot" if args.bounds else "full",imagery_revision=revision)
            print(f"{path.name}: {len(raw):,} features",flush=True)


if __name__ == "__main__":
    main()
