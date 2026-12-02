# MapBiomas Fire Monitor – Fire Trajectory and Origin (version_02)

## 🔗 Open in Colab

| Notebook | What it is |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_02/notebooks/fire_origin.ipynb) `notebooks/fire_origin.ipynb` | **Interface**: pick the year, run each step with a button and see the status of every month. The code comes from the package in `src/` |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_02/mapbiomas_fire_origin.ipynb) `mapbiomas_fire_origin.ipynb` | The same pipeline as a single notebook with all the code inside (kept for reference) |

📖 Methodology, explained interactively: [mapbiomas.github.io/brazil-fire/fire_origin/](https://mapbiomas.github.io/brazil-fire/fire_origin/)

Development version of the fire trajectory and origin product. It starts from [`version_01`](../version_01/) and receives improvements one step at a time. Everything it writes goes to `v2` / `_v2` locations, so v1 data is never changed.

## 🗂️ Folder structure

```
mapbiomas_fire_monitor/fire_origin/version_02/
├── README.md
├── pyproject.toml                    # package mapbiomas-fire-origin
├── notebooks/fire_origin.ipynb       # thin notebook: connect + interface
├── mapbiomas_fire_origin.ipynb       # single-notebook version (all code inline)
├── src/fire_origin/
│   ├── config.py                     # Config: window of months, parameters and every GCS/GEE path
│   ├── months.py  gee.py             # month arithmetic; GEE/GCS helpers, waiting for tasks, changed months
│   ├── step1_hotspots.py             # 1    hotspots: GEE → CSV in the bucket
│   ├── step2_events.py               # 2    ST-DBSCAN, event numbers, Lapsetime/R, retroactive update
│   ├── step2_1_table.py              # 2.1  events as a table in GEE
│   ├── step3_raster.py               # 3    0.001° raster, fill and interpolation
│   ├── step3_1_ingest.py             # 3.1  GeoTIFF → image in GEE
│   ├── step4_product.py              # 4    30 m product inside the monthly scar
│   ├── checks.py                     # status table, product statistics and map, source of the trajectory, comparison with v1
│   └── ui.py                         # the interface
└── tests/                            # offline tests (synthetic hotspots, no GEE/GCS)
```

## 📦 Where things are saved

```
gs://mapbiomas-fire/monitor/fire_origin/v2/
├── 01_hotspots/            hotspots_YYYY_MM.csv
├── 02_events/              events_YYYY_MM.csv, _changed_months.json
└── 03_trajectory_raster/   trajectory_YYYY_MM.tif

projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_origin_v2/
├── events/                 tables  events_YYYY_MM        (step 2.1)
├── trajectory_raster/      images  YYYY_MM, 0.001°       (step 3.1)
└── fire_origin/            images  YYYY_MM, 30 m, 5 bands (step 4, the product)
```

`_changed_months.json` lists the months that step 2 wrote or changed (a continuing event also corrects the time in previous months). Steps 2.1, 3, 3.1 and 4 read it to redo only what became out of date.

## ▶️ Run

1. Open `notebooks/fire_origin.ipynb` with the badge above and run the connect cell.
2. In the interface choose the year and run the steps **in order**: 1 → 2 → 2.1 → 3 → 3.1 → 4. Check the status table after each one.
3. To reprocess the series, do one year at a time, in order (2019, 2020, …); each year continues the events of the previous one.

Locally: `pip install -e ".[test]"` then `pytest -q`.

## 🗺️ Improvement plan

| Step | Change | Changes the result? | Status |
|---|---|---|---|
| P1 | Outputs in separate `v2` locations; step 2.1 reads the right folder; delete cell locked | No | ✅ done |
| P2 | Progress and timing messages in step 2 | No | ✅ done |
| P3 | Faster step 2: event-number inheritance without a per-point loop | No (byte-identical CSVs on a synthetic test) | ✅ done |
| P4 | Retroactive update only for events that continued; rewrite only changed files; record changed months | Yes (fix) | ✅ done |
| P5 | Rebuild, in steps 3, 3.1 and 4, the months changed by the retroactive update | Yes (update) | ✅ done |
| P6 | Rasterization keeps the lowest relative time per pixel, so the origin pixel is not overwritten | Yes (fix) | ✅ done |
| P7 | Faster rasterization: only blocks with hotspots; larger CSV chunks | No | ✅ done |
| P8 | Step 4: smaller band types, month checks in Python, pyramid by minimum | Slightly (format) | ✅ done |
| P9 | Folder/file names in English by step; band `fire_relative_time` | No | ✅ done |
| P10 | Step 2.1 kept: rebuilds changed months and waits for the ingestion | No | ✅ done |
| P11 | Trajectory search goes backwards first (M, M-1, M-2, M-3), then forwards | Yes (method) | ✅ done |
| P12 | Package in `src/` and a notebook in interface format (like `version_05`) | No | ✅ done (steps 1, 2.1, 3.1 and 4 wait for their GEE tasks) |
| P13 | Time in minutes, if the hotspots have minute precision | No | pending (needs the seconds check on the hotspot CSV) |

## 🕒 Version history

- **2026-12-01** – version_02 created from version_01 v1.0.2 with P1–P8 (single notebook).
- **2026-12-02** – P9–P11: English names, step 2.1 rebuilds changed months, backward-first search.
- **2026-12-02** – P12: package `fire_origin` (`src/`), interface notebook `notebooks/fire_origin.ipynb` and offline tests. The package's step 4 builds exactly the same GEE operations as the single notebook (checked symbolically).

## 📚 Data sources

Same as [`version_01`](../version_01/README.md#-data-sources).
