# MapBiomas Fire Monitor – Fire Trajectory and Origin (version_01)

## 🔗 Open in Colab

| Notebook | What it is |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_01/notebooks/fire_origin.ipynb) `notebooks/fire_origin.ipynb` | **Interface**: a tab to pick the period and see the status of every month, and one tab per step with a run button, progress and log. The code comes from the package in `src/` |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_01/mapbiomas_fire_origin.ipynb) `mapbiomas_fire_origin.ipynb` | The same pipeline as a single notebook with all the code inside (kept for reference) |

📖 Methodology, explained interactively: [mapbiomas.github.io/brazil-fire/fire_origin/](https://mapbiomas.github.io/brazil-fire/fire_origin/)

First definitive version of the fire trajectory and origin product. It started from a first single-notebook prototype (removed from the repository after this version was validated; it stays in the Git history) and brings the improvements of the plan below. Everything it writes goes to `fire_origin/v1` in the bucket and `fire_origin_v1` in GEE; the prototype's data (`..._v1` names) is never changed.

## 🗂️ Folder structure

```
mapbiomas_fire_monitor/fire_origin/version_01/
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
│   ├── checks.py                     # status table, product statistics and map, source of the trajectory
│   └── ui.py                         # the interface
└── tests/                            # offline tests (synthetic hotspots, no GEE/GCS)
```

## 📦 Where things are saved

```
gs://mapbiomas-fire/monitor/fire_origin/v1/
├── 01_hotspots/            hotspots_YYYY_MM.csv
├── 02_events/              events_YYYY_MM.csv, _changed_months.json
└── 03_trajectory_raster/   trajectory_YYYY_MM.tif

projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_origin_v1/
├── fire_events/                      tables  events_YYYY_MM        (step 2.1)
├── trajectory_fire_hotspots_events/  images  YYYY_MM, 0.001°       (step 3.1)
└── burned_area_trajectory_and_origin/ images  YYYY_MM, 30 m, 5 bands (step 4, the product)
```

`_changed_months.json` lists the months that step 2 wrote or changed (a continuing event also corrects the time in previous months); the panel marks them as changed. Every step runs only the chosen period and redoes a month only when its source is newer than its output, so include the changed months in the period of the next steps.

## ▶️ Run

1. Open `notebooks/fire_origin.ipynb` with the badge above and run its two cells: ⚙️ Configuração (connects to Earth Engine) and 🔥 Interface de processamento (the step tabs).
2. In the first tab choose the period (first and last month; the last month with hotspots is detected automatically) and run the steps **in order**, each in its own tab: 1 Hotspots → 2 Events → 2.1 Upload GEE (events) → 3 Trajectory → 3.1 Upload GEE (trajectory) → 4 Burned area of the month. Check the status table after each one.
3. To reprocess the series, start in 2019 and move forward in order (one year at a time or in longer periods); each month continues the events of the previous one.

Locally: `pip install -e ".[test]"` then `pytest -q`.

## 💡 Which account to run each step with (a hint, also shown next to each button)

| Account | Use it for |
|---|---|
| normal account | status and checks (light work) |
| service account (Colab Pro, only 1 GEE task at a time) | steps **2** and **3**: lots of memory and processing in Colab; they only use Cloud Storage, so the account does not need access to the GEE project |
| super account (free Colab, up to 40 GEE tasks) | steps **1**, **2.1**, **3.1** and **4**: they send many tasks to GEE |

## 🗺️ Improvement plan

| Step | Change | Changes the result? | Status |
|---|---|---|---|
| P1 | Outputs in separate `v1` locations; step 2.1 reads the right folder; delete cell locked | No | ✅ done |
| P2 | Progress and timing messages in step 2 | No | ✅ done |
| P3 | Faster step 2: event-number inheritance without a per-point loop | No (byte-identical CSVs to the prototype on a synthetic test) | ✅ done |
| P4 | Retroactive update only for events that continued; rewrite only changed files; record changed months | Yes (fix) | ✅ done |
| P5 | Rebuild, in steps 3, 3.1 and 4, the months changed by the retroactive update | Yes (update) | ✅ done |
| P6 | Rasterization keeps the lowest relative time per pixel, so the origin pixel is not overwritten | Yes (fix) | ✅ done |
| P7 | Faster rasterization: only blocks with hotspots; larger CSV chunks | No | ✅ done |
| P8 | Step 4: smaller band types, month checks in Python, pyramid by minimum | Slightly (format) | ✅ done |
| P9 | Folder/file names in English by step; band `fire_relative_time` | No | ✅ done |
| P10 | Step 2.1 kept: rebuilds changed months and waits for the ingestion | No | ✅ done |
| P11 | Trajectory search goes backwards first (M, M-1, M-2, M-3), then forwards | Yes (method) | ✅ done |
| P12 | Package in `src/` and a notebook in interface format (like `version_05`) | No | ✅ done (each GEE step has a "wait for the tasks" option: on by default in steps 1 and 3.1, whose next step needs the result; off in 2.1 and 4) |
| P13 | Time in minutes, if the hotspots have minute precision | No | pending (needs the seconds check on the hotspot CSV) |

## 🕒 Version history

- **2026-12-01** – version created from the prototype (v1.0.2) with P1–P8 (single notebook, then called version_02).
- **2026-12-02** – P9–P11: English names, step 2.1 rebuilds changed months, backward-first search.
- **2026-12-02** – This version became the first definitive one (`version_01`); the single notebook was kept as `prototype/` until this version was validated, then removed (Git history). P12: package `fire_origin` (`src/`), interface notebook `notebooks/fire_origin.ipynb` and offline tests. The package's step 4 builds exactly the same GEE operations as the single notebook (checked symbolically).
- **2026-12-02** – 0.4.4: steps 2.1, 3 and 3.1 redo a month only when its source is newer than its output (event CSV → table and GeoTIFF; GeoTIFF → image). A rerun after a lost connection continues where it stopped, and the order of runs across accounts no longer matters for these steps.
- **2026-12-03** – 0.4.6: every step runs only the months of the chosen period; step 4 also skips a month whose product is newer than the trajectory rasters it uses. The changed-months list is only shown in the status.
- **2026-12-03** – 0.4.7: step 4 skips a month that has no trajectory raster yet (before, it exported the product with no trajectory). Once the raster is uploaded, step 4 redoes the month by itself.
- **2026-12-03** – 0.4.8: the "wait for the GEE tasks" box starts unticked in every step.
- **2026-12-03** – 0.4.9: the period starts as 2025-01 to 2025-12.
- **2026-12-03** – 0.5.0: GEE folders renamed: `fire_events` (2.1), `trajectory_fire_hotspots_events` (3.1) and `burned_area_trajectory_and_origin` (4, the product). Assets under the old names are moved automatically (no reprocessing); only what is pending is processed.
- **2026-12-03** – 0.5.1: the product folder is `burned_area_trajectory_and_origin` (images from `fire_origin` or `fire_trajectory_and_origin` are moved there automatically).

## 📚 Data sources

- Monthly hotspots (South America): `projects/mapbiomas-fire-485203/assets/DATABASE/monthly-focus-sul-america`
- Monthly burned area (MapBiomas Fire Monitor): `projects/mapbiomas-public/assets/brazil/fire/monitor/mapbiomas_fire_monthly_burned_v1`
- Biomes: IBGE (`projects/ee-ipam/assets/IBGE/IBGE_Biomas`)
- Access to the private assets and to the bucket requires MapBiomas Fire credentials.
