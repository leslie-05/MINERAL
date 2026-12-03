# MINERAL

CPU lunar optical navigation from Kaguya imagery. Compare dense matching and ORB on the same simulated spacecraft frames, or replay ten trajectories in the local console.

![MINERAL lunar navigation console](study/figures/tracking-comparison.png)

## Start here

### macOS

From this directory, with Python 3.11+ and Xcode command-line tools:

```sh
brew install libpng pkg-config
python -m pip install -e .
python -m mineral setup
python -m mineral demo
python -m mineral view
```

### Windows x64

Install 64-bit Python 3.12, CMake on PATH, and Visual Studio 2022 Build Tools with the **Desktop development with C++** workload and Windows SDK. Run these commands from the MINERAL folder in PowerShell. The native build works offline using the installed tools and the Windows PNG decoder. [Visual Studio installation](https://learn.microsoft.com/en-us/visualstudio/install/install-visual-studio)

```powershell
py -3.12 -m pip install -e .
py -3.12 -m mineral setup
```

If you have the Windows binaries, place `mineral_navigate.exe` and `mineral_match.dll` in `assets/.build` and skip the build command. If you copied the observations and banks directly, start with the demo. To restore from archives, copy them into `assets/.release` first.

```powershell
py -3.12 -m mineral data download --subset --source both --cache assets/.release
py -3.12 -m mineral demo
py -3.12 -m mineral view
```

Use `py -3.12` in place of `python` in the examples below. The Windows dense engine uses PocketFFT. Its BSD license is in the bundled header. [PocketFFT source](https://github.com/mreineck/pocketfft/tree/4d865cba24359b05b37da4e75aee24498c3b78e7)

Open [the local console](http://127.0.0.1:8765). The demo runs both engines at 120 km. Select **Run live** to start a fresh match and use **Play** to advance through the selected dataset. Pixel binning offers 2048, 1024 and 512 pixels per side for a full-size frame. Benchmark replay is available at the matching recorded resolution. Drag the globe or corridor map to pan, scroll to zoom, and use **Recenter** to return to following the observation.

The dashboard can also load `assets/field-tests`. It contains independent lost-in-space sites and short tracking arcs for the southern, equatorial and northern corridor. These are additional live tests rendered from the Kaguya products. Copy that folder into the same location on another machine, or generate it from a prepared raw inventory.

```sh
python -m mineral simulate --field-tests --data-root /path/to/kaguya-data
```

The dashboard reference pane displays the crop at its native atlas size and balances brightness across nominal product joins. Zero-valued coverage gaps and the original matching banks are preserved.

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

The bundled timings, figures and `study/engine_sha256.txt` describe the original macOS same-instrument benchmark.

### Cross-catalog testing

`--reference cross` searches the TC bank for MI observations and the MI bank for TC observations. Both matchers use the same reference instrument and observation frames for each comparison. For a single direction, pass `--source MI --reference TC` or `--source TC --reference MI`.

```sh
python -m mineral demo --source MI --reference TC
python -m mineral benchmark --reference cross --trajectory 120-north 120-south --frames 2 --variant original --output assets/.runs/cross-smoke
python -m mineral report --benchmark assets/.runs/cross-smoke --output assets/.runs/cross-smoke/figures
```

The report command requires the `study` extra. The benchmark records the observation instrument as `source` and the bank instrument as `reference` in `results.csv`, with rates for each direction in `summary.json`. Omit the trajectory, frame and variant filters for the full cross-catalog run, which defaults to `assets/.runs/benchmark-cross`.

### Brightness-balanced panels and benchmarks

Use a prepared atlas root containing `panels/TC` and `panels/MI_v2`. Each GeoTIFF carries the source product ownership used to estimate and taper brightness offsets. TC uses one correction near its joins. MI widens the existing narrow transitions and removes residual steps. Simulation and ORB apply the same field at native resolution. Dense rebuilds its intensity atlas and five template levels from the 128-pixel-per-degree calibration grid. Zero remains the no-coverage value.

```sh
python -m mineral.prepare_panels --data-root PREPARED_ATLAS --balance-root assets/.balanced/calibration --workers 6
python -m mineral data build --data-root PREPARED_ATLAS --balance-root assets/.balanced/calibration --database-root assets/.balanced/banks --workers 6
python -m mineral simulate --data-root PREPARED_ATLAS --balance-root assets/.balanced/calibration --output assets/.balanced/samples --blur-length 81
python -m mineral benchmark --dataset assets/.balanced/samples --databases assets/.balanced/banks --reference all --frames 3 --jobs 6 --output assets/.balanced/run
python -m mineral.balanced_report --calibration assets/.balanced/calibration --dataset assets/.balanced/samples --results assets/.balanced/run/results.csv
```

The variants are original, motion blur with an 81 px kernel at 18° on the 2,048 px input, and CLAHE with clip limit 2 on an 8 × 8 grid. The [three-frame comparison](study/figures/brightness-balanced) has 720 queries per matcher across repeated conditions. The plots report accepted fixes within 100 m and 1 km, accepted fixes outside 1 km, and rejections. ORB uses 96-bit descriptors throughout.

The [expanded comparison](study/figures/brightness-balanced-1000) uses 1,000 distinct frames. Both matchers see the same observations, and each frame is assigned to one test condition. Each condition spans five altitudes and both hemispheres.

```sh
python -m mineral.frame_study prepare --panels PREPARED_ATLAS
python -m mineral.frame_study benchmark --jobs 8
python -m mineral.balanced_report --dataset assets/.balanced/distinct-frames --results assets/.balanced/distinct-run-1000/results.csv --output study/figures/brightness-balanced-1000
```

Use the comparison notebook to regenerate the plots from the saved results.

```sh
python -m mineral view --dataset assets/.balanced/samples --databases assets/.balanced/banks --field-tests assets/.balanced/field-tests --replay
```

## Restore or rebuild the assets

This folder has the two banks and all **1,500 PNGs** installed locally. Git keeps the manifests, previews and study, while the large generated files stay under `assets/`. A fresh clone can restore the data from the eight verified v1.1.0 release archives:

```sh
python -m mineral data download --subset --source both --cache assets/.release
python -m mineral data validate
```

Use `--asset-base "$MINERAL_ASSET_BASE"` in place of `--cache` after publishing the v1.1.0 archives. They total 3.775 GB. The scientific payload contains 250 observations per source and three variants per observation.

For reconstruction, `python -m mineral data download --raw-subset` fetches the source tiles needed to rerender the observations with `python -m mineral simulate`. Use `--corridor` to acquire the equatorial products for `python -m mineral data build --source both`. The full corridor is about 954 GB of raw imagery. Add `--estimate` to plan storage before downloading. Use `python -m mineral data package` with a complete local source inventory to regenerate the eight release archives. The acquisition CLI supports `--full` for whole-archive transfers.

MINERAL uses JAXA's SELENE MI reflectance map v3.0 and TC Ortho Map v2.0. We thank the instrument teams and the SELENE Data Archive for the source imagery. [MI data](https://darts.isas.jaxa.jp/en/datasets/sln-l-mi-5-map-v3.0) · [TC data](https://darts.isas.jaxa.jp/en/datasets/sln-l-tc-5-ortho-map-v2.0)
