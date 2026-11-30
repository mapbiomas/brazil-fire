# MapBiomas Fire Catalog - Version 05 (development)

> **Based on `version_04`** (production since 2026-11-16). version_05 turns the
> catalog into a Python package, **`mapbiomas-fire-catalog`**, and replaces the
> hand-written cell 0 of every notebook with a Colab form, following the GIF
> Factory (`utils/mapbiomas_gif_factory`). The pipeline itself (M0-M9) is the
> same as version_04. See [Changes from version_04](#changes-from-version_04).
>
> Colab links: [`COLAB_LINKS.csv`](./COLAB_LINKS.csv) /
> [`COLAB_LINKS.txt`](./COLAB_LINKS.txt). Review notes and ideas for later:
> [`docs/backlog.md`](./docs/backlog.md).

## Colab links

| Country | MONITOR_01 (S2 monthly) | Annual (Landsat) |
|---|---|---|
| Brazil | [monitor_01_brazil.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_brazil.ipynb) | [collection_06_brazil.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_06_brazil.ipynb) |
| Bolivia | [monitor_01_bolivia.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_bolivia.ipynb) | [collection_02_bolivia.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_02_bolivia.ipynb) |
| Colombia | [monitor_01_colombia.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_colombia.ipynb) | [collection_02_colombia.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_02_colombia.ipynb) |
| Chile | [monitor_01_chile.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_chile.ipynb) | [collection_02_chile.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_02_chile.ipynb) |
| Ecuador | [monitor_01_ecuador.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_ecuador.ipynb) | [collection_02_ecuador.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_02_ecuador.ipynb) |
| Paraguay | [monitor_01_paraguay.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_paraguay.ipynb) | [collection_03_paraguay.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_03_paraguay.ipynb) |
| Venezuela | [monitor_01_venezuela.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_venezuela.ipynb) | [collection_02_venezuela.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_02_venezuela.ipynb) |
| Peru | [monitor_01_peru.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/monitor_01_peru.ipynb) | [collection_03_peru.ipynb](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_05/notebooks/collection_03_peru.ipynb) |

Full URLs are also available in [`COLAB_LINKS.csv`](./COLAB_LINKS.csv).

## Changes from version_04

- **Package.** `src/fire_catalog/` is an installable package
  (`pyproject.toml`, name `mapbiomas-fire-catalog`, import `fire_catalog`).
  The modules keep their flat names (`M0_auth_config`, `M1_export_ui`...):
  `import fire_catalog` puts `fire_catalog/core` on `sys.path`, so the module
  cells of the notebooks did not change. Campaigns and targets moved inside the
  package (`src/fire_catalog/campaigns`, `src/fire_catalog/targets`).
- **M0 is two form cells.** "0 · Install" installs the package (PyPI version or
  test branch) instead of cloning the repository. "0 · Connect" has the campaign,
  language and Earth Engine project, and under Advanced the campaign folder and
  bucket; every path comes from the campaign file through
  `fire_catalog.start.build_options` (checked in `tests/test_start.py`). Signing in
  runs in the cell, installs GDAL only when it is missing, and shows a status card
  instead of a traceback when Earth Engine refuses the project.
- **Heavy steps run from their own cell** (`ui_m2.run()` …) under each interface,
  so Colab stays busy while they work.
- **Notebooks are generated.** `tools/build_notebooks.py` writes the title and
  setup cells of the 16 notebooks; the module cells are kept. Run it after
  changing cell 0 or adding a campaign (`--check` fails when a notebook is out of date).
- **Earthy theme** (`core/M_theme.py`, same palette as the GIF Factory) applied
  to the shared `PipelineStepUI`, so every module interface (M1, M2, M4, M5, M6)
  gets it. Module-specific inline colors are still the version_04 ones.
- **M5 work plan** (`m5_workplan.json`) lives in `FIRE_CATALOG_WORKDIR` or
  `~/.fire_catalog`, not inside the code folder.

## Versions: development and production on PyPI

| Stage | Package version | How a notebook gets it |
|---|---|---|
| Production | stable: `0.5.0`, `0.5.1`... | default (`VERSION` empty) or `VERSION = '0.5.0'` |
| Development | pre-release: `0.5.1.dev1`, `0.5.1rc1` | `VERSION = '0.5.1.dev1'` (pip ignores pre-releases unless asked) |
| A branch, before any release | none | `TEST_BRANCH = 'my-branch'` (installs from GitHub) |

Until the first release exists on PyPI, cell 0 falls back to installing from the
`main` branch of this repository.

Release: bump `version` in `pyproject.toml`, merge, then push the tag
`fire-catalog-v<version>`; `.github/workflows/fire-catalog-publish.yml` runs the
tests, builds and publishes (PyPI trusted publishing, one-time setup on pypi.org).

## Run locally

```bash
pip install -e network/catalog/development/version_05[test]
python -I -m unittest discover -s network/catalog/development/version_05/tests
python network/catalog/development/version_05/tools/build_notebooks.py --check
```

## Overview

This folder contains the classification engine of the MapBiomas Fire Catalog.
It started as the Peru monitor (Sentinel-2 monthly) and now runs any campaign
declared in `src/fire_catalog/campaigns/`, with the prediction target declared in `src/fire_catalog/targets/`.

The monitor flow (`MONITOR_01`) is validated. The annual collection flow
(`COLLECTION_02`, Landsat) is in final validation. Post-processing, statistics
and promotion are handled by the GEE scripts (M7-M9).

## Pipeline (M0-M9)

| Module | Responsibility | Code |
|---|---|---|
| **M0** | Campaign/target resolution, authentication, paths | `M0_auth_config.py`, `M_campaigns.py`, `M_targets.py` |
| **M1** | Export quality mosaics from GEE to GCS chunks | `M1_export_logic.py`, `M1_export_ui.py` |
| **M2** | Assemble chunks into COGs, sync the cache, remove the source chunks | `M2_mosaic_logic.py`, `M2_mosaic_ui.py` |
| **M3** | Collect training samples in GEE | `M3_toolkit.js` (v08 snapshot), `M3_sample_ui.py` |
| **M4** | Train the DNN, evaluate and save weights/metrics | `M4_algorithms_dnn.py`, `M4_data_extractor.py`, `M4_ui.py` |
| **M5** | Tile inference (probability + auxiliary band) | `M5_inference.py`, `M5_classifier.py`, `M5_classifier_ui.py` |
| **M6** | Regional mosaic, consolidated stats, GEE upload | `M6_publisher.py`, `M6_ui.py` |
| **M7** | GEE curation: ft00 selection/merge, ft01 burned-probability threshold, ft02 LULC + isolated pixels, ft03 temporal memory | `src/gee/M7_*.js` |
| **M8** | GEE statistics per stage and LULC | `src/gee/M8_statistics.js` |
| **M9** | GEE promotion UI (pre-official) | `src/gee/M9_00_promote_ui.js` |

> **M6 vs M7:** M6 publishes the regional product (mosaic + statistics + GEE
> upload). The burned-probability threshold, LULC masking, isolated-pixel removal
> and the temporal filter live in M7 (`ft01`/`ft02`/`ft03`). The old "curator" role is now the M9 promotion UI.

### GEE scripts (canonical source)

The `.js` files in this folder are mirrors. The canonical scripts live in the
`mapbiomas-fire` GEE repository (`users/mapbiomasworkspace1/mapbiomas-fire`):

| Local file | GEE script |
|---|---|
| `M7_00_selection_merge.js` | [`5-MapBiomas-Fuego/M7/ft00_selection_merge`](https://code.earthengine.google.com/?scriptPath=users/mapbiomasworkspace1/mapbiomas-fire:5-MapBiomas-Fuego/M7/ft00_selection_merge) |
| `M7_01_probability_filter.js` | `5-MapBiomas-Fuego/M7/{country}/{CAMPAIGN}/{monthly|yearly}/ft01_probability_filter` (e.g. [peru/MONITOR_01/monthly](https://code.earthengine.google.com/?scriptPath=users/mapbiomasworkspace1/mapbiomas-fire:5-MapBiomas-Fuego/M7/peru/MONITOR_01/monthly/ft01_probability_filter)) |
| `M7_02_lulc_filters.js` | `5-MapBiomas-Fuego/M7/{country}/{CAMPAIGN}/{monthly|yearly}/ft02_lulc_filters` (e.g. [peru/MONITOR_01/monthly](https://code.earthengine.google.com/?scriptPath=users/mapbiomasworkspace1/mapbiomas-fire:5-MapBiomas-Fuego/M7/peru/MONITOR_01/monthly/ft02_lulc_filters)) |
| `M7_03_temporal_filter.js` | `5-MapBiomas-Fuego/M7/{country}/{CAMPAIGN}/{monthly|yearly}/ft03_temporal_filter` (e.g. [peru/MONITOR_01/monthly](https://code.earthengine.google.com/?scriptPath=users/mapbiomasworkspace1/mapbiomas-fire:5-MapBiomas-Fuego/M7/peru/MONITOR_01/monthly/ft03_temporal_filter)) |
| `M8_statistics.js` | [`5-MapBiomas-Fuego/M8/M8_statistics`](https://code.earthengine.google.com/?scriptPath=users/mapbiomasworkspace1/mapbiomas-fire:5-MapBiomas-Fuego/M8/M8_statistics) |
| `M9_00_promote_ui.js` | [`5-MapBiomas-Fuego/M9/M9_00_promote_ui`](https://code.earthengine.google.com/?scriptPath=users/mapbiomasworkspace1/mapbiomas-fire:5-MapBiomas-Fuego/M9/M9_00_promote_ui) |

The GEE Code Editor links require access to the `mapbiomas-fire` repository.
When a script changes in GEE, update the mirror in `src/gee/`.

## Classification output

- Each tile stores **probability (int16, 0-1000)** and an auxiliary band
  (`dayOfYear` for `burned_area`).
- Burned rule: `probability > 0`. Model evaluation in M4 still uses 0.5, because that is a
  model-quality metric, not the product threshold.
- Only `burned_area` is enabled today. Other targets require a profile in
  `src/fire_catalog/targets/` and are rejected until implemented.

## Storage layout

```
GCS images:      {gcs_root}/LIBRARY_IMAGES/{SENSOR}/{PERIODICITY}/{MOSAIC}/{period}/COG/
GCS campaign:    {gcs_root}/{CAMPAIGN}/LIBRARY_MODELS
                 {gcs_root}/{CAMPAIGN}/LIBRARY_SAMPLES
                 {gcs_root}/{CAMPAIGN}/LIBRARY_CLASSIFICATIONS
GEE:             {gee_root}/{CAMPAIGN}/...
```

Annual assets use `ANNUALLY` in GCS and the legacy `YEARLY` folder in GEE.
The old `.../FIRE/MONITOR/VERSION_01/...` paths are no longer used.

## Campaigns and targets

Cell 0 of every notebook is a Colab form; the code behind it is:

```python
from fire_catalog.start import start

session = start(
    "peru.monitor_01",                 # campaign id: <country>.<campaign>
    language="Español",                # Português | English | Español
    gee_project="mapbiomas-fire-485203",  # Earth Engine project that runs the tasks
    gcs_bucket="mapbiomas-fire",
)
```

`start` reads `src/fire_catalog/campaigns/peru.monitor_01.json` (sensor,
periodicity, mosaics, GCS/GEE roots, region asset), calls `set_global_opts`,
authenticates and shows a status card. To see or reuse the values without
connecting: `fire_catalog.start.build_options("peru.monitor_01")`.

To add a country or a region, copy the closest campaign file, adapt it, add a
notebook named `<campaign>_<country>.ipynb` (copy the closest one) and run
`tools/build_notebooks.py`.

Campaigns are declared in `src/fire_catalog/campaigns/*.json` and targets in
`src/fire_catalog/targets/*.json`. The catalog covers eight countries; annual
campaigns use **Collection 02**, except Brazil (**Collection 06**) and Paraguay
and Peru (**Collection 03**).

## Environment

```bash
conda env create -f environment.yml
conda activate fire_monitor
pip install -e .
```

- M4 uses TensorFlow `compat.v1`; M5 inference runs in NumPy (no TensorFlow).
- M2 needs GDAL/rasterio; M1/M3 need `earthengine-api`; all stages use `gcsfs`.

## Status and next steps

- `MONITOR_01` (Sentinel-2 monthly): validated.
- `COLLECTION_02` (Landsat annual): final end-to-end validation.
- M7-M9: current GEE curation/statistics/promotion flow.
- Next: finish the collection validation, add future target profiles, and
  deprecate `version_00`/`version_01` after a public notice.
