"""Run both CPU matchers on the included Kaguya demonstration frames."""
import argparse
from pathlib import Path

from mineral.config import ASSETS
from mineral.navigation import DATABASES, MODES, Navigation
from mineral.matchers import METHODS, REFERENCE_CHOICES, reference_sensor
from mineral.geometry import surface_error_m
from mineral.imagery import read_json
from mineral.simulate import OUTPUT, SOURCES, VARIANTS


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=SOURCES, default="MI")
    p.add_argument("--reference", choices=REFERENCE_CHOICES, default="same",
                   help="Reference bank to search. 'cross' uses the other instrument.")
    p.add_argument("--variant", choices=VARIANTS, default="original")
    p.add_argument("--mode", choices=MODES, default="lost")
    p.add_argument("--frames", type=int, default=1)
    p.add_argument("--trajectory", default="120-south")
    p.add_argument("--method", choices=[*METHODS, "both"], default="both")
    p.add_argument("--dataset", type=Path, default=OUTPUT)
    p.add_argument("--databases", type=Path, default=DATABASES)
    args = p.parse_args(argv)
    if args.frames < 1:
        p.error("Frame count must be positive")
    root = args.dataset.resolve()
    path = root/"trajectories"/f"{args.trajectory}.json"
    if not path.resolve().is_relative_to(root/"trajectories"):
        p.error("Invalid trajectory name")
    records = [row for row in read_json(path)["observations"] if row["instrument"] == args.source][:args.frames]
    if len(records) != args.frames:
        p.error("Frame count exceeds the chosen trajectory")
    reference = reference_sensor(args.source, args.reference)
    print(f"Observations {args.source} | reference bank {reference}", flush=True)
    for name in METHODS if args.method == "both" else (args.method,):
        with METHODS[name](args.databases,reference,1024) as engine:
            nav = Navigation(engine,args.mode)
            for row in records:
                path = root/row["images"][args.variant]["path"]
                if root == OUTPUT and args.frames == 1 and not path.is_file() and args.trajectory == "120-south":
                    path = ASSETS/"samples"/f"{args.source}-{args.variant}.png"
                result = nav.step(path)
                pose = result["pose"]
                info = "rejected"
                if pose:
                    error = surface_error_m(pose["lon"],pose["lat"],row["lon"],row["lat"])
                    info = f"{pose['lon']:.5f}° E, {pose['lat']:.5f}°, {error:.1f} m surface error"
                print(f"{name:5} {row['id']} {result['method']:13} {info}; "
                      f"{result['metrics']['total_ms']:.0f} ms", flush=True)


if __name__ == "__main__":
    main()
