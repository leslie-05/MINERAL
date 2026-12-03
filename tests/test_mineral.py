"""Exercise release data integrity, geometry, admission and experiment pairing."""
from argparse import Namespace
from collections import Counter
from csv import DictReader
from hashlib import sha256
import io
import json
import shutil
import tarfile

import numpy as np
import pytest

from mineral.config import ASSETS, BANKS, STUDY
from mineral.dashboard import handler
from mineral.data import enough_space, extract_asset, label_identity, validate_observations
from mineral.navigation import Navigation
from mineral.benchmark import collect
from mineral.geometry import panel_id, surface_error_m
from mineral.imagery import inspect, products, read_json, smooth_join_offsets
from mineral.simulate import OUTPUT, SOURCES, VARIANTS, augment, blur_kernel, propagate, trajectory_specs


def test_trajectories_and_variants():
    specs = list(trajectory_specs(241128))
    assert Counter(s["bin"] for s in specs) == {a:2 for a in (40,80,120,160,200)}
    first = list(propagate(specs[0], .7, 25))
    assert first == list(propagate(specs[0], .7, 25))
    assert all(b.time_s > a.time_s for a,b in zip(first,first[1:]))
    tracks = [list(propagate(spec,.7,25)) for spec in specs]
    for spec, track in zip(specs,tracks):
        assert track[0].lat == pytest.approx(spec["start_latitude_deg"])
        assert all(2 <= abs(frame.lat) < 9 for frame in track)
    assert min(frame.lat for track in tracks for frame in track) < -7.8
    assert max(frame.lat for track in tracks for frame in track) > 8
    image = np.random.default_rng(8).integers(1,256,(128,128),dtype="u1")
    variants = augment(image,15,90,2.,8)
    assert set(variants) == set(VARIANTS)
    assert all(x.shape == image.shape and x.dtype == image.dtype for x in variants.values())
    assert variants["original"] is image
    for name in ("clahe","motion_blur"):
        assert not np.array_equal(image,variants[name])
    assert np.isclose(blur_kernel(15,90).sum(),1)
    assert np.count_nonzero(blur_kernel(15,90)[:,7]) == 15


def test_tracking_receives_only_estimates():
    class Matcher:
        def __init__(self):
            self.calls = []

        def step(self, image, prior=None):
            self.calls.append((image,prior))
            return {"pose":{"lon":359.99,"lat":.1} if image=="first" else None}

    engine = Matcher()
    nav = Navigation(engine,"tracking")
    for image in ("first","second","third"):
        nav.step(image)
    assert engine.calls == [("first",None),("second",(359.99,.1)),("third",None)]
    engine = Matcher()
    nav = Navigation(engine,"lost")
    nav.step("first")
    nav.step("second")
    assert engine.calls == [("first",None),("second",None)]
    assert surface_error_m(359.99,0,.01,0) < 650
    assert panel_id(360,-.1) == 0


def test_native_brightness_balance_preserves_gaps_and_wrapped_windows():
    from mineral.panel_balance import BrightnessBalance

    owners = np.repeat([[1]*15 + [2]*14 + [0]*3], 16, axis=0).astype("u2")
    source = np.choose(owners, [0, 80, 120]).astype("u1")
    options = {"width": 6, "sigma": 2, "strip": 2, "min_rows": 4, "min_strip": 2}
    offsets = smooth_join_offsets(source, owners, **options)
    assert np.all(offsets[owners == 0] == 0)
    assert offsets[8,14] > 18 and offsets[8,15] < -18
    assert np.all(offsets[:, :8] == 0)

    balance = BrightnessBalance.__new__(BrightnessBalance)
    balance.scale = 4
    balance.owners = owners
    balance.offsets = np.rint(offsets).astype("i1")
    hi_owners = owners.repeat(4, axis=0).repeat(4, axis=1)
    native = source.repeat(4, axis=0).repeat(4, axis=1)
    cols = np.arange(-12, 88) % native.shape[1]
    full = native[8:56, cols]
    for ix in (slice(0, 40), slice(40, 100)):
        part = full[:, ix].copy()
        balance.apply(part, hi_owners[8:56, cols[ix]], -12+ix.start, 8)
        assert np.all(part[hi_owners[8:56, cols[ix]] == 0] == 0)
        full[:, ix] = part
    single = native[8:56, cols].copy()
    balance.apply(single, hi_owners[8:56, cols], -12, 8)
    assert np.array_equal(single, full)
    assert abs(int(full[20, 71])-int(full[20, 72])) <= 2


def test_pds_catalog_and_label_identity(tmp_path):
    counts = Counter(row[0] for row in products())
    assert counts == {"MI":7200,"TC":960}
    sensor, name, _, label_url, image_url = products()[0]
    label = tmp_path/"tile.lbl"
    label.write_text(f'PDS_VERSION_ID = "PDS3"\nDATA_SET_ID = "SLN-L-MI-5-MAP-V3.0"\n^IMAGE = "{name}.img"\n')
    label_identity(label,sensor,name)
    with pytest.raises(ValueError,match="Incorrect PDS dataset"):
        label_identity(label,"TC",name)
    assert label_url.startswith("https://data.darts.isas.jaxa.jp/")
    assert image_url.endswith(name+".img")


@pytest.mark.parametrize("sensor", SOURCES)
def test_arc_raster_metadata(sensor):
    raw = ASSETS/"raw"
    row = next(r for r in products() if r[0] == sensor)
    path = raw/sensor/row[1]/(row[1]+".lbl")
    if not path.is_file():
        pytest.skip("Official PDS fixture unavailable")
    v = inspect(ASSETS,sensor,row[1],row[2])
    assert v["native_m"] == pytest.approx(14.806 if sensor == "MI" else 7.403,rel=1e-4)
    assert v["band"] == (2 if sensor == "MI" else 1)


def test_disk_preflight_and_asset_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil,"disk_usage",lambda path:Namespace(free=200_000_000))
    enough_space(tmp_path/"nested",download=1_000_000)
    with pytest.raises(OSError,match="Need"):
        enough_space(tmp_path/"nested",download=180_000_000,extracted=60_000_000)
    payload = b"bank bytes"
    bundle = tmp_path/"asset.tar"
    with tarfile.open(bundle,"w") as stream:
        member = tarfile.TarInfo("databases/bank")
        member.size = len(payload)
        stream.addfile(member,io.BytesIO(payload))
    matches = {"databases/bank":{"bytes":len(payload),"sha256":sha256(payload).hexdigest()}}
    extract_asset(bundle,tmp_path,matches)
    assert (tmp_path/"banks/bank").read_bytes() == payload
    with pytest.raises(ValueError,match="Unexpected archive member"):
        extract_asset(bundle,tmp_path,{})


def test_benchmark_summary_keeps_rejections(tmp_path):
    fields = {"id":"MI-observation","variant":"clahe","mode":"lost","source":"MI","trajectory":"120-north",
              "altitude_km":120,"top1":False,"top3":True,"top5":True,"total_ms":1,"cold_open_ms":0,
              "rss_sampled_mean_bytes":100,"rss_sampled_peak_bytes":110,"local_failed":False,
              "recovery_attempt":False,"recovery_success_1km":False}
    files = set()
    for reference, algo, error in (("TC","orb",None),("TC","dense",.04),("MI","orb",.02)):
        p = tmp_path/f"{reference}-{algo}.json"
        p.write_text(json.dumps([{"row":{**fields,"reference":reference,"algorithm":algo,"surface_error_km":error}}]))
        files.add(p)
    collect(tmp_path,files)
    summary = read_json(tmp_path/"summary.json")
    assert summary["rows"] == 3
    assert summary["paired_rows"] == 2
    assert any(x["algorithm"]=="orb" and x["rejected"]==1 for x in summary["groups"])
    assert any(x["algorithm"]=="dense" and x["within_0.1km"]==1 for x in summary["groups"])
    assert {group["reference"] for group in summary["groups"] if "reference" in group} == {"TC"}
    assert (tmp_path/"results.csv").is_file()


def test_native_matchers_with_unicode_paths(tmp_path):
    from mineral.database import write_database
    from mineral.dense_navigation import ENGINE
    from mineral.matchers import METHODS
    from mineral.simulate import write_png

    if not ENGINE.is_file():
        pytest.skip("Run python -m mineral setup to build both native engines")
    banks = tmp_path/"月面 banks"
    atlas = banks/"dense"
    atlas.mkdir(parents=True)
    files = {"MI.bin": 360 * 20 * 128**2, "MI.detail.p4": 360 * 20 * 128**2 // 2}
    files.update({f"MI_{level}.detail.p4": 360 * 20 * level**2 // 2 for level in (80,56,40,32)})
    for name, length in files.items():
        with (atlas/name).open("wb") as stream:
            stream.truncate(length)
    write_database(banks/"MI_96", "MI", 96, np.zeros((1, 2), dtype="u2"),
                   np.zeros(1, dtype="u1"), np.zeros((1, 32), dtype="u1"))
    image = tmp_path/"月面 frame.png"
    write_png(image, np.full((512, 512), 128, dtype="u1"))
    color_image = tmp_path/"月面 color.png"
    write_png(color_image, np.full((1024, 1024, 3), 128, dtype="u1"))
    codes = np.zeros((1, 12), dtype="u1")
    with METHODS["orb"](banks,"MI",512) as orb:
        rows, distances, cells = orb.database.match(codes, [0])
        assert (rows[0, 0], distances[0, 0], cells[0, 0]) == (0, 0, 0)
        assert orb.database.match_counted(codes, [0])[3] == 1
        result = orb.step(image)
        assert result["pose"] is None
        assert result["metrics"]["lifetime_peak_rss_bytes"] > 0
    with METHODS["dense"](banks,"MI",512) as dense:
        for frame in (image, color_image):
            result = dense.step(frame)
            assert result["pose"] is None
            assert result["metrics"]["peak_rss_bytes"] > 0


def test_dashboard_loads_without_socket(tmp_path):
    entry = handler(tmp_path,BANKS,[],1024)
    request = object.__new__(entry)
    request.path = "/"
    responses = []
    request.reply = lambda *args, **kw: responses.append((args,kw))
    request.do_GET()
    assert b"MINERAL" in responses[0][0][0]
    request.path = "/api/setup"
    request.do_GET()
    assert responses[1][0][0]["trajectories"] == []


def test_release_inventory_if_installed():
    if not (OUTPUT/"observations").is_dir():
        pytest.skip("Release PNG assets unavailable")
    document = read_json(OUTPUT/"manifests/observations.json")
    assert len(document["trajectories"]) == 10
    assert len(document["observations"]) == 500
    installed = [s for s in SOURCES if (OUTPUT/"observations/original"/s).is_dir()]
    assert len(list((OUTPUT/"observations").rglob("*.png"))) == 750*len(installed)
    assert all(r["source_coverage_fraction"] >= .995 for r in document["observations"])
    assert set(Counter((r["instrument"],r["altitude_bin_km"]) for r in document["observations"]).values()) == {50}
    validate_observations(OUTPUT,installed)


def test_resumable_download_checks_sha256(tmp_path, monkeypatch):
    from mineral import data

    content = b"verified product bytes"
    target = tmp_path/"product.img"
    partial = target.with_suffix(".img.part")
    partial.write_bytes(content[:5])

    class Response:
        status_code = 206
        headers = {"Content-Range": f"bytes 5-{len(content)-1}/{len(content)}"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield content[5:]

    def get(url, **kwargs):
        assert kwargs["headers"]["Range"] == "bytes=5-"
        return Response()

    monkeypatch.setattr(data.requests,"get",get)
    data.fetch("https://example.invalid/product.img", target, len(content), sha256(content).hexdigest())
    assert target.read_bytes() == content
    assert not partial.exists()



def test_published_study_matches_both_hemispheres():
    manifest = read_json(ASSETS/"manifests/observations.json")
    assert set(manifest["trajectories"]) == {spec["name"] for spec in trajectory_specs(241128)}
    observations = {row["id"]:row for row in manifest["observations"]}
    assert {name.rsplit("-",1)[-1] for name in manifest["trajectories"]} == {"north","south"}
    assert all(abs(row["lat"]) >= 2.49 for row in observations.values())
    assert sum(row["lat"] > 0 for row in observations.values()) == 250
    case_keys = set()
    with (STUDY/"results.csv").open(newline="") as stream:
        for result in DictReader(stream):
            row = observations[result["id"]]
            assert float(result["truth_lat"]) == row["lat"]
            assert float(result["truth_lon"]) == row["lon"]
            assert result["image"] == row["images"][result["variant"]]["path"]
            key = (row["id"],result["variant"],result["mode"],result["algorithm"])
            assert key not in case_keys
            case_keys.add(key)
    assert len(case_keys) == 6000
