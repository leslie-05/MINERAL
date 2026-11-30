"""Package versioned observation and bank archives without including raw PDS images."""
from collections import Counter
from math import ceil, floor
import tarfile

import numpy as np

from mineral.geometry import METRES_PER_DEGREE
from mineral.imagery import overlap, products, read_json, save_json
from mineral.simulate import SOURCES, VARIANTS


def raw_subset(dataset, inventory, rows):
    catalog = products()
    sources = {}
    for sensor in SOURCES:
        source_rows = [r for r in rows if r["instrument"] == sensor]
        records = [r for r in inventory["available"] if r["instrument"] == sensor]
        samples = [r["sample_dn_p02_p50_p98"] for r in records if r["sample_dn_p02_p50_p98"]]
        anchor = inventory.get("normalization_anchors", {}).get(sensor)
        if anchor is None:
            anchor = np.median(samples,axis=0).tolist()
        include = {product for row in source_rows for product in row["source_products"]}
        tiles = set()
        for row in source_rows:
            longitude,latitude = zip(*row["footprint"])
            tiles.update((lon%360,lat) for lon in range(floor(min(longitude)-.002),ceil(max(longitude)+.002))
                         for lat in range(floor(min(latitude)-.002),ceil(max(latitude)+.002)))
        for item in records:
            west,south,east,north = (value/METRES_PER_DEGREE for value in item["bounds"])
            if any(overlap((x-.11,y-.11,x+1.11,y+1.11),(west+k,south,east+k,north))
                   for x,y in tiles for k in (-360,0,360)):
                include.add(item["id"])
        selected = {r["id"]:r for r in records if r["id"] in include}
        if include != set(selected):
            raise ValueError(f"The source inventory lacks {sensor} trajectory provenance")
        sources[sensor] = {"normalization_anchor":anchor,"products":sorted(include),"inventory":selected,
                           "official_urls":{item[1]:item[3:] for item in catalog
                                            if item[0]==sensor and item[1] in include}}
    save_json(dataset/"manifests/raw_subset.json",{"format":1,"sources":sources})


def package(dataset, banks, raw_root, output, version):
    from mineral.data import digest, enough_space, validate_observations

    validate_observations(dataset,SOURCES)
    rows = read_json(dataset/"manifests/observations.json")["observations"]
    raw_subset(dataset,read_json(raw_root/"raw/inventory.json"),rows)
    tasks = []
    inventory = {}
    for source in SOURCES:
        dense = banks/"dense"
        orb = banks/f"{source}_96"
        meta = read_json(dense/f"{source}.json")
        orb_meta = read_json(orb/"database.json")
        bank_paths = [dense/f"{source}.json", *(dense/name for name in meta["files"]),
                      *(orb/name for name in ("database.json","rows.bin","offsets.u32"))]
        bank_files = {f"databases/{p.relative_to(banks).as_posix()}":p for p in bank_paths}
        tasks.append((source,"banks",bank_files))
        cases = [row for row in rows if row["instrument"]==source]
        sizes = Counter()
        for variant in VARIANTS:
            files = {f"datasets/{row['images'][variant]['path']}":dataset/row["images"][variant]["path"]
                     for row in cases}
            tasks.append((source,variant,files))
            sizes[variant] = sum(p.stat().st_size for p in files.values())
        inventory[source] = {"images_per_variant":len(cases),"image_bytes":sizes,
                             "dense_bytes":meta["bytes"],"dense_coverage":meta["source_coverage"],
                             "orb_rows":orb_meta["feature_count"],
                             "orb_bytes":sum(p.stat().st_size for p in bank_paths if p.parent==orb)}
    enough_space(output,processed=sum(p.stat().st_size for _,_,files in tasks for p in files.values()))
    output.mkdir(parents=True,exist_ok=True)
    assets = []
    for source,kind,files in tasks:
        destination = output/f"MINERAL-{version}-{source}-{kind}.tar"
        temporary = destination.with_suffix(".tar.tmp")
        members = {name:{"bytes":p.stat().st_size,"sha256":digest(p)}
                   for name,p in sorted(files.items())}
        with tarfile.open(temporary,"w",format=tarfile.PAX_FORMAT) as stream:
            for name in members:
                info = tarfile.TarInfo(name)
                info.size = members[name]["bytes"]
                with files[name].open("rb") as data:
                    stream.addfile(info,data)
        if temporary.stat().st_size >= 2*1024**3:
            raise ValueError(f"{destination.name} exceeds the release asset limit")
        temporary.replace(destination)
        assets.append({"name":destination.name,"source":source,"kind":kind,
                       "bytes":destination.stat().st_size,"sha256":digest(destination),"members":members})
        print(f"{destination.name}: {destination.stat().st_size:,} bytes",flush=True)
    save_json(dataset/"manifests/release_assets.json",{"version":version,"assets":assets})
    save_json(dataset/"manifests/inventory.json",inventory)
    (output/"SHA256SUMS").write_text("".join(f"{item['sha256']}  {item['name']}\n" for item in assets))
