"""Download, validate, and rebuild MINERAL assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from html.parser import HTMLParser
from itertools import chain
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
from time import sleep
from urllib.parse import quote, urljoin

import requests

from mineral.config import ASSETS, BANKS, ROOT
from mineral.geometry import METRES_PER_DEGREE
from mineral.imagery import PDS, inspect, overlap, products, raw_path, read_json, save_json
from mineral.simulate import PRODUCT, VARIANTS, OUTPUT

RELEASE = "v1.1.0"
DARTS = "https://data.darts.isas.jaxa.jp/pub/pds3/"
ASSET_INDEX = OUTPUT/"manifests/release_assets.json"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def existing_parent(path):
    current = path.resolve()
    while not current.exists():
        current = current.parent
    return current


def enough_space(path, download=0, extracted=0, processed=0):
    free = shutil.disk_usage(existing_parent(path)).free
    material = download+extracted+processed
    reserve = max(100*1024**2, material//20)
    if material and free < material+reserve:
        raise OSError(f"Need {(material+reserve)/1e9:.2f} GB, have {free/1e9:.2f} GB "
                      f"(download {download/1e9:.2f}, extraction {extracted/1e9:.2f}, "
                      f"processing {processed/1e9:.2f} GB, plus reserve)")


def matches(path, size, sha=None):
    return path.is_file() and path.stat().st_size == size and (sha is None or digest(path) == sha)


def fetch(url, target, size, sha=None):
    """Download to a resumable partial and publish only a verified file."""
    if matches(target, size, sha):
        return
    if target.is_symlink():
        raise ValueError(f"Refusing to replace an invalid source symlink {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix+".part")
    for attempt in range(4):
        try:
            offset = temporary.stat().st_size if temporary.is_file() else 0
            if offset == size and temporary.is_file() and matches(temporary, size, sha):
                temporary.replace(target)
                return
            if offset >= size:
                offset = 0
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                resume = response.status_code == 206
                if resume and response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                    raise ValueError(f"Unexpected byte range for {url}")
                with temporary.open("ab" if resume else "wb") as stream:
                    for block in response.iter_content(1024*1024):
                        if stream.tell()+len(block) > size:
                            raise ValueError(f"Server exceeded declared size for {url}")
                        stream.write(block)
            if not matches(temporary, size, sha):
                raise ValueError(f"Length or SHA-256 mismatch for {url}")
            temporary.replace(target)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            sleep(2**attempt)


class Links(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.links = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href" and value)


def get_links(url):
    with requests.get(url, timeout=(15, 90)) as response:
        response.raise_for_status()
        return Links(response.text).links


def content_length(url):
    with requests.head(url, allow_redirects=True, headers={"Accept-Encoding": "identity"},
                       timeout=(15, 90)) as response:
        response.raise_for_status()
        try:
            return int(response.headers["Content-Length"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Archive did not provide an exact size for {url}") from exc


def archive_pairs(sensor):
    """Enumerate detached PDS products from the official longitude indexes."""
    root = DARTS+PRODUCT[sensor]+"/"
    folders = sorted({link for link in get_links(root) if re.fullmatch(r"lon\d{3}/", link)})
    if not folders:
        raise ValueError(f"No longitude directories in {root}")

    def products_at(folder):
        directory = urljoin(root, folder+"data/")
        names = {link.lower(): link for link in get_links(directory)
                 if re.fullmatch(r"[A-Za-z0-9_-]+\.(?:img|lbl)", link, re.IGNORECASE)}
        images = [value for name, value in names.items() if name.endswith(".img")]
        if not images:
            raise ValueError(f"No PDS images in {directory}")
        for name in sorted(images):
            lower = name.lower()
            if lower[:-4]+".lbl" not in names:
                raise ValueError(f"Missing detached PDS label for {directory}{name}")
            yield sensor, name[:-4], None, urljoin(directory, names[lower[:-4]+".lbl"]), urljoin(directory, name)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(chain.from_iterable(pool.map(lambda folder: list(products_at(folder)), folders)))


def label_identity(label, sensor, name):
    text = label.read_text(encoding="latin1")
    if not re.search(r'(?mi)^\s*DATA_SET_ID\s*=\s*"?'+re.escape(PRODUCT[sensor])+r'"?\s*$', text):
        raise ValueError(f"Incorrect PDS dataset in {label}")
    if not re.search(r'(?i)'+re.escape(name)+r'\.img', text):
        raise ValueError(f"PDS label does not reference {name}.img")


def subset_products(sensor, corridor):
    manifest = read_json(ASSETS/"manifests/raw_subset.json")
    known = set(manifest["sources"][sensor]["products"])
    return [item for item in corridor if item[0] == sensor and item[1] in known]


def acquire_raw(args, instruments, scope):
    corridor = [row for row in products() if row[0] in instruments]
    candidates = corridor if scope != "subset" else [
        row for sensor in instruments for row in subset_products(sensor, corridor)]
    missing_floor = sum(PDS[sensor][1] for sensor, name, *_ in candidates
                        if not matches(raw_path(args.data_root, sensor, name).with_suffix(".img"), PDS[sensor][1]))
    print(f"{len(candidates):,} catalogued products, at least {missing_floor/1e9:.2f} GB missing", flush=True)
    if scope == "subset":
        print("A full simulation adds up to 6.39 GB of PNGs plus temporary geographic tiles.")
    else:
        print("Bank construction is separate. A fresh dense build uses roughly 2 GB per source "
              "of workspace, and full-resolution ORB stages can require hundreds of GB.")
    if scope == "full" and args.estimate:
        print("Whole-archive estimates require DARTS file sizes. Use sufficient space for the corridor first.")
        return
    if not args.estimate:
        enough_space(args.data_root, download=missing_floor)
    if scope == "full":
        whole = { (row[0],row[1]):row for sensor in instruments for row in archive_pairs(sensor)}
        whole.update({(row[0],row[1]):row for row in corridor})
        candidates = sorted(whole.values())
    if args.estimate:
        return

    def plan(row):
        sensor, name, nominal, label_url, image_url = row
        label = raw_path(args.data_root, sensor, name)
        image = label.with_suffix(".img")
        if label.is_file():
            label_identity(label, sensor, name)
        label_bytes = label.stat().st_size if label.is_file() else content_length(label_url)
        image_bytes = PDS[sensor][1] if nominal is not None else content_length(image_url)
        return row, label, image, label_bytes, image_bytes

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        planned = list(pool.map(plan, candidates))
        missing = sum((0 if matches(label, lb) else lb)+(0 if matches(image, ib) else ib)
                      for _, label, image, lb, ib in planned)
        # Downloads write directly to resumable partials. Raw PDS has no extraction stage.
        enough_space(args.data_root, download=missing)
        print(f"Preflight: {missing/1e9:.2f} GB download, 0 GB extraction. Build storage is checked separately.",
              flush=True)

        def acquire(item):
            (sensor, name, nominal, label_url, image_url), label, image, lb, ib = item
            fetch(label_url, label, lb)
            label_identity(label, sensor, name)
            fetch(image_url, image, ib)
            return inspect(args.data_root, sensor, name, nominal) if nominal is not None else None

        records = []
        for i, result in enumerate(pool.map(acquire, planned), 1):
            if result is not None:
                records.append(result)
            if i % 25 == 0 or i == len(planned):
                print(f"{i:,}/{len(planned):,} PDS pairs verified", flush=True)

    inventory = args.data_root/"raw/inventory.json"
    previous = read_json(inventory) if inventory.is_file() else {}
    available = {(r["instrument"],r["id"]):r for r in previous.get("available", [])}
    available.update({(r["instrument"],r["id"]):r for r in records})
    previous.update({"available": list(available.values()), "missing_or_invalid": []})
    if scope == "subset":
        previous["normalization_anchors"] = {
            s: v["normalization_anchor"] for s, v in
            read_json(ASSETS/"manifests/raw_subset.json")["sources"].items()}
    save_json(inventory, previous)


def asset_entries(instruments):
    manifest = read_json(ASSET_INDEX)
    if manifest["version"] != RELEASE:
        raise ValueError("Release manifest version mismatch")
    return [item for item in manifest["assets"] if item["source"] in instruments]


def asset_path(root, member):
    """Install published v1 paths under the handover's shared assets directory."""
    original = Path(member)
    if original.is_absolute() or ".." in original.parts:
        raise ValueError(f"Invalid release member {member}")
    if original.parts[:2] == ("datasets", "observations") and len(original.parts) >= 3:
        return root.joinpath(*original.parts[1:])
    if original.parts[:1] == ("databases",) and len(original.parts) >= 2:
        return (root/"banks").joinpath(*original.parts[1:])
    raise ValueError(f"Unknown release member {member}")


def extract_asset(bundle, root, expected):
    """Materialize only the enumerated files and validate each before replacement."""
    remaining = dict(expected)
    with tarfile.open(bundle, "r|*") as archive:
        for member in archive:
            entry = remaining.pop(member.name, None)
            if entry is None or not member.isfile() or member.size != entry["bytes"]:
                raise ValueError(f"Unexpected archive member {member.name}")
            path = asset_path(root,member.name)
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Archive member points outside the project: {member.name}")
            if matches(path, entry["bytes"], entry["sha256"]):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix+".extracting")
            with archive.extractfile(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            if not matches(temporary, entry["bytes"], entry["sha256"]):
                raise ValueError(f"Invalid archived file {member.name}")
            temporary.replace(path)
    if remaining:
        raise ValueError(f"{bundle.name} is missing {len(remaining)} expected files")


def acquire_assets(args, instruments):
    assets = asset_entries(instruments)
    local = args.cache or ASSETS/".downloads"
    base = args.asset_base
    needed = []
    for entry in assets:
        if all(matches(asset_path(ASSETS,name), v["bytes"], v["sha256"]) for name,v in entry["members"].items()):
            continue
        bundle = local/entry["name"]
        has_bundle = matches(bundle, entry["bytes"], entry["sha256"])
        need_extract = sum(v["bytes"] for name,v in entry["members"].items()
                           if not matches(asset_path(ASSETS,name), v["bytes"], v["sha256"]))
        needed.append((entry,bundle,has_bundle,need_extract))
    missing = sum(item["bytes"] for item,_,present,_ in needed if not present)
    extracted = sum(item[3] for item in needed)
    print(f"Preflight: {missing/1e9:.2f} GB download, {extracted/1e9:.2f} GB extraction, 0 GB processing.")
    if args.estimate:
        return
    if missing and not base:
        raise ValueError("Pass --asset-base with the published release asset URL or --cache with local bundles")
    if existing_parent(local).stat().st_dev == ASSETS.stat().st_dev:
        enough_space(local, download=missing, extracted=extracted)
    else:
        enough_space(local, download=missing)
        enough_space(ASSETS, extracted=extracted)
    for item, bundle, present, _ in needed:
        if not present:
            fetch(base.rstrip("/")+"/"+quote(bundle.name), bundle, item["bytes"], item["sha256"])
        extract_asset(bundle, ASSETS, item["members"])
        print(f"Installed {item['name']}", flush=True)


def validate_observations(dataset, instruments):
    document = read_json(dataset/"manifests/observations.json")
    expected = document["settings"]["frames"]
    rows = [row for row in document["observations"] if row["instrument"] in instruments]
    keys = {(row["instrument"], row["trajectory"], row["frame"]) for row in rows}
    ids = {row["id"] for row in rows}
    want = {(sensor, name, i) for name in document["trajectories"] for i in range(expected)
            for sensor in instruments}
    if keys != want or len(ids) != len(rows) or len(keys) != len(rows):
        raise ValueError("Observation identities or trajectory frame counts differ")
    seen, by_frame = set(), {}
    for row in rows:
        if set(row["images"]) != set(VARIANTS) or not row["image_simulated"] or not row["source_products"]:
            raise ValueError(f"Incomplete metadata for {row['id']}")
        if not 0.995 <= row["source_coverage_fraction"] <= 1:
            raise ValueError(f"Insufficient source support for {row['id']}")
        geometry = tuple(row[k] for k in ("lon","lat","altitude_km","time_s","footprint","camera"))
        identity = row["trajectory"], row["frame"]
        if by_frame.setdefault(identity, geometry) != geometry:
            raise ValueError(f"Instrument geometry is misaligned for {identity}")
        for variant, item in row["images"].items():
            name = item["path"]
            path = dataset/name
            if (name in seen or not path.resolve().is_relative_to(dataset.resolve())
                    or not matches(path, item["bytes"], item["sha256"])):
                raise ValueError(f"Missing, duplicated or invalid image {name}")
            with path.open("rb") as stream:
                header = stream.read(24)
            if (len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n"
                    or header[12:16] != b"IHDR" or struct.unpack(">II",header[16:24]) !=
                    (row["camera"]["width"], row["camera"]["height"])):
                raise ValueError(f"Invalid PNG geometry for {name}")
            seen.add(name)
    print(f"Validated {len(rows)} observations and {len(seen)} SHA-256 verified images")


def validate(args, instruments):
    validate_observations(args.dataset, instruments)
    for item in asset_entries(instruments):
        if item["kind"] == "banks":
            for name, entry in item["members"].items():
                if not matches(asset_path(ASSETS,name), entry["bytes"], entry["sha256"]):
                    raise ValueError(f"Bank checksum failed: {name}")
    print(f"Validated dense and ORB bank checksums for {', '.join(instruments)}")


def build(args, instruments):
    if args.balance_root:
        common = ["--data-root", str(args.data_root), "--instrument", *instruments,
                  "--balance-root", str(args.balance_root), "--workers", str(args.workers)]
        index = args.database_root / "dense"
        if args.method != "orb":
            stage = args.database_root.parent / f".{args.database_root.name}-dense-staging"
            subprocess.run([sys.executable, "-m", "mineral.dense_bank", *common,
                            "--output", str(index), "--staging", str(stage)], check=True, cwd=ROOT)
        if args.method != "dense":
            subprocess.run([sys.executable, "-m", "mineral.orb_bank", *common,
                            "--database-root", str(args.database_root)], check=True, cwd=ROOT)
        return
    raw = args.data_root/"raw/inventory.json"
    inventory = read_json(raw)
    available = {(r["instrument"], r["id"]) for r in inventory["available"]}
    missing = [item[1] for item in products() if item[0] in instruments and tuple(item[:2]) not in available]
    if missing:
        raise ValueError(f"A bank rebuild needs the complete corridor ({len(missing):,} missing PDS pairs)")
    if args.fresh:
        # ORB preparation retains high-resolution tiled GeoTIFFs.
        bytes_needed = sum({"MI": 95e9, "TC": 360e9}[s] if args.method != "dense" else 2e9
                           for s in instruments)
        enough_space(args.data_root, processed=int(bytes_needed))
        if (args.database_root/"dense").exists() or any(
                (args.database_root/f"{s}_96").exists() for s in instruments):
            raise ValueError("Use a new --database-root for a fresh build")
    common = ["--data-root", str(args.data_root), "--instrument", *instruments]
    def run(module, options):
        subprocess.run([sys.executable, "-m", module, *common, *options], check=True, cwd=ROOT)
    if args.method != "orb":
        stage = (args.database_root/"staging-dense" if args.fresh else
                 ASSETS/".dense-staging")
        run("mineral.dense_bank", ["--output", str(args.database_root/"dense"),
                                          "--staging", str(stage), "--workers", str(args.workers)])
    if args.method != "dense":
        from mineral.imagery import cells, tile_path
        if any(not tile_path(args.data_root, s, *cell).is_file() for s in instruments for cell in cells()):
            enough_space(args.data_root, processed=int(sum({"MI": 95e9, "TC": 360e9}[s] for s in instruments)))
            run("mineral.prepare_panels", ["--workers", str(args.workers)])
        run("mineral.orb_bank", ["--database-root", str(args.database_root),
                                        "--bits", "96", "--workers", str(args.workers)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    download, builder, validator = [sub.add_parser(name) for name in ("download", "build", "validate")]
    for command in (download, builder, validator):
        command.add_argument("--source", choices=("mi", "tc", "both"), default="both")
    for command in (download, builder):
        command.add_argument("--data-root", type=Path, default=ASSETS)
        command.add_argument("--workers", type=int, default=4)
    scope = download.add_mutually_exclusive_group(required=True)
    for option in ("subset", "raw-subset", "corridor", "full"):
        scope.add_argument("--"+option, action="store_true")
    download.add_argument("--estimate", action="store_true")
    download.add_argument("--asset-base")
    download.add_argument("--cache", type=Path)
    builder.add_argument("--method", choices=("both", "dense", "orb"), default="both")
    builder.add_argument("--database-root", type=Path, default=BANKS)
    builder.add_argument("--balance-root", type=Path, help="Build from the prepared brightness calibration")
    builder.add_argument("--fresh", action="store_true")
    validator.add_argument("--dataset", type=Path, default=OUTPUT)
    pack = sub.add_parser("package", help="Create checksum-pinned release archives")
    pack.add_argument("--dataset",type=Path,default=OUTPUT)
    pack.add_argument("--data-root",type=Path,default=ASSETS)
    pack.add_argument("--output",type=Path,default=ASSETS/".release")
    args = parser.parse_args(argv)
    if hasattr(args, "workers") and args.workers < 1:
        parser.error("Worker count must be positive")
    if args.action == "build" and args.balance_root and args.database_root.resolve() == BANKS.resolve():
        parser.error("Choose a separate --database-root for brightness-balanced banks")
    source = getattr(args,"source","both")
    instruments = ("MI", "TC") if source == "both" else (source.upper(),)
    try:
        if args.action == "package":
            from mineral.package_assets import package
            package(args.dataset,BANKS,args.data_root,args.output,RELEASE)
        elif args.action == "validate":
            validate(args, instruments)
        elif args.action == "build":
            build(args, instruments)
        elif args.subset:
            acquire_assets(args, instruments)
        else:
            scope = "subset" if args.raw_subset else "full" if args.full else "corridor"
            acquire_raw(args, instruments, scope)
    except (OSError, ValueError, requests.RequestException) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
