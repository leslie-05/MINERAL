"""Prepare seam-corrected native-resolution blocks for the 40-panel atlas."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from mineral.config import ASSETS, INSTRUMENTS
from mineral.imagery import SourceMosaic, cells, write_tile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=ASSETS)
    p.add_argument("--instrument", choices=INSTRUMENTS, nargs="+", default=INSTRUMENTS)
    p.add_argument("--bounds", type=int, nargs=4, action="append")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.bounds and args.data_root.resolve() == (ASSETS).resolve():
        p.error("Use a separate data root for a scoped build")
    cv2.setNumThreads(1)
    grid = list(cells(args.bounds))
    for sensor in args.instrument:
        source = SourceMosaic(args.data_root,sensor)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, _ in enumerate(pool.map(lambda tile: write_tile(args.data_root,sensor,*tile,source), grid), 1):
                if i % 100 == 0 or i == len(grid):
                    print(f"{sensor} {i:,}/{len(grid):,} blocks", flush=True)


if __name__ == "__main__":
    main()
