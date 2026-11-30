# MINERAL

CPU lunar optical navigation from Kaguya imagery. Compare dense matching and ORB on the same simulated spacecraft frames, or replay ten trajectories in the local console.

![MINERAL lunar navigation console](study/figures/tracking-comparison.png)

## Start here

From this directory on macOS, with Python 3.11+ and Xcode command-line tools:

```sh
brew install libpng pkg-config
python -m pip install -e .
python -m mineral setup
python -m mineral demo
python -m mineral view
```

Open [the local console](http://127.0.0.1:8765). The demo runs both engines at 120 km. The console replays measured matches by default and runs the CPU engines for settings without saved results. Use `python -m mineral --help` for all commands.

| Folder | Contents |
| --- | --- |
| `mineral/` | Matchers, simulator, asset commands, and dashboard |
| `assets/` | Kaguya manifests, previews, and locally installed banks and frames |
| `study/` | Notebook, PowerPoint, figures, and all 6,000 benchmark rows |
| `tests/` | Checks for the handover workflows |

## Results

The **3,000 paired cases** cover MI and TC, five altitudes from 40 to 200 km, three image variants, and global and tracking modes. Each altitude has one northern and one southern inclined arc. The frame centres span **7.93°S to 8.65°N**. Both reference banks cover all longitudes within ±10° latitude. Tracking starts globally and uses the last accepted estimate for the next local search.

| Metric on Apple M1 Pro | Dense | ORB |
| --- | ---: | ---: |
| Fixes within 1 km | 3,000 / 3,000 | 2,421 / 3,000 |
| Fixes within 100 m | 3,000 / 3,000 | 2,421 / 3,000 |
| Median error among accepted fixes | 12.1 m | 3.9 m |
| Median global query | 7.71 s | 0.45 s |
| Peak sampled RSS | 46.0 MB | 318.0 MB |

Install `python -m pip install -e '.[study]'` and run [the comparison notebook](study/Comparison.ipynb) to regenerate the figures and [editable PowerPoint](study/MINERAL_presentation.pptx). [Raw comparison](study/results.csv) · [Machine-readable summary](study/summary.json) · [Speaker notes](study/MINERAL_presentation_outline.md)

```sh
python -m mineral benchmark --frames 2 --output assets/.runs/smoke
python -m pip install -e '.[test]'
python -m pytest -q
```

Omit `--frames` to run the complete benchmark. The included data are simulated north-up, nadir views derived from maps that can share imagery with the reference banks. These are desktop prototype results. The full run used eight parallel workers with separate matcher processes per shard.

## Restore or rebuild the assets

This folder has the two banks and all **1,500 PNGs** installed locally. Git keeps the manifests, previews and study, while the large generated files stay under `assets/`. A fresh clone can restore the data from the eight verified v1.1.0 release archives:

```sh
python -m mineral data download --subset --source both --cache assets/.release
python -m mineral data validate
```

Use `--asset-base "$MINERAL_ASSET_BASE"` in place of `--cache` after publishing the v1.1.0 archives. They total 3.775 GB. The scientific payload contains 250 observations per source and three variants per observation.

For reconstruction, `python -m mineral data download --raw-subset` fetches the source tiles needed to rerender the observations with `python -m mineral simulate`. Use `--corridor` to acquire the equatorial products for `python -m mineral data build --source both`. The full corridor is about 954 GB of raw imagery. Add `--estimate` to plan storage before downloading. Use `python -m mineral data package` with a complete local source inventory to regenerate the eight release archives. The acquisition CLI supports `--full` for whole-archive transfers.

MINERAL uses JAXA's SELENE MI reflectance map v3.0 and TC Ortho Map v2.0. We thank the instrument teams and the SELENE Data Archive for the source imagery. [MI data](https://darts.isas.jaxa.jp/en/datasets/sln-l-mi-5-map-v3.0) · [TC data](https://darts.isas.jaxa.jp/en/datasets/sln-l-tc-5-ortho-map-v2.0) · [Citation](CITATION.cff)
