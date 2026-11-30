# MapBiomas Fire Catalog - Version 06 (development)

> **Based on `version_05`.** version_06 runs the whole catalog from Google Colab
> (M7-M9 included) and organizes it as a **library of notebooks, one per step**,
> the same for every campaign. The campaign (country, state, biome) is chosen in
> cell 0 and read from the shared registry
> [`network/catalog/campaigns`](../../campaigns/README.md), outside the package.
>
> Colab links: [`COLAB_LINKS.csv`](./COLAB_LINKS.csv) /
> [`COLAB_LINKS.txt`](./COLAB_LINKS.txt). Review notes and ideas for later:
> [`docs/backlog.md`](./docs/backlog.md).

## The library

Start at **00** every day: it checks access and shows what exists and which notebook comes next.

| # | Notebook | Modules | What it does |
|---|---|---|---|
| 00 | [00_painel_campanha](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/00_painel_campanha.ipynb) | M0 | Connects, checks access and shows what already exists at each stage and which notebook comes next. |
| 01 | [01_imagens](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/01_imagens.ipynb) | M1 + M2 | Exports the Earth Engine mosaics to GCS and assembles the COGs. |
| 02 | [02_amostras](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/02_amostras.ipynb) | M3 | GEE toolkit links to draw polygons and the inventory of the samples already saved. |
| 03 | [03_treino](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/03_treino.ipynb) | M4 | Trains the network with the live panel and compares models. |
| 04 | [04_classificacao](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/04_classificacao.ipynb) | M5 | Classifies tile by tile with the live map. |
| 05 | [05_publicacao](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/05_publicacao.ipynb) | M6 | Regional mosaics, statistics and upload to Earth Engine. |
| 06 | [06_pos_processamento](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/06_pos_processamento.ipynb) | M7 | ft00 (one model per region, national image) and the ft01–ft03 filters. |
| 07 | [07_estatisticas_promocao](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/07_estatisticas_promocao.ipynb) | M8 + M9 | Burned area by filter stage and promotion of the chosen version to PRE_PUBLIC. |
| 90 | [90_nova_campanha](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/90_nova_campanha.ipynb) | — | Creates the campaign of a new region: regions, sensors, folders and filters. Validates and writes the file. |

What is code and what is configuration:

| Layer | What | Where |
|---|---|---|
| Module | M0-M9 code, interfaces, theme, pt/en/es texts, defaults, GEE scripts | package `mapbiomas-fire-catalog` (`src/fire_catalog`) |
| Campaign | region, sensors, periodicity, regions asset, GEE/GCS roots, M7 filters | `network/catalog/campaigns/*.json` (a copy ships in the package for offline use) |
| Session | Earth Engine project, language, `CAMPAIGN_FOLDER`, test branch | "0 · Install" (version, test branch) and "0 · Connect" (campaign, language, project; Advanced: folder, bucket, registry) |

Access is given by the catalog's Google Group, never by keys in notebooks or slides:
see [`network/catalog/ACCESS.md`](../../ACCESS.md).

## Changes from version_04

- **Package.** `src/fire_catalog/` is an installable package
  (`pyproject.toml`, name `mapbiomas-fire-catalog`, import `fire_catalog`).
  The modules keep their flat names (`M0_auth_config`, `M1_export_ui`...):
  `import fire_catalog` puts `fire_catalog/core` on `sys.path`, so the module
  cells of the notebooks did not change. Campaigns and targets moved inside the
  package (`src/fire_catalog/campaigns`, `src/fire_catalog/targets`).
- **Cell 0 is a form.** Campaign, language and Earth Engine project are Colab
  form fields; every path comes from the campaign file through
  `fire_catalog.start.build_options` (same values the version_04 notebooks wrote
  by hand, checked in `tests/test_start.py`). The install cell installs the package
  instead of cloning the repository, installs GDAL only when it is missing, and
  shows a status card instead of a traceback when Earth Engine refuses the project.
- **Cell 0 in two.** "0 · Install" (package version, test branch; once per session) and
  "0 · Connect" (campaign, language, Earth Engine project; under Advanced the campaign
  folder, bucket and campaign registry). Signing in runs in the cell, not from a button.
- **Notebooks are generated.** `tools/build_notebooks.py` writes the whole
  library from `fire_catalog/library.py`. Run it after changing a cell
  (`--check` fails when a notebook is out of date). `tools/sync_campaigns.py`
  validates the campaign registry and refreshes the copy inside the package.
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
pip install -e network/catalog/development/version_06[test]
python -I -m unittest discover -s network/catalog/development/version_06/tests
python network/catalog/development/version_06/tools/build_notebooks.py --check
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
