# MapBiomas Fire Monitor – Fire Trajectory and Origin (version_02, in development)

## 🔗 Open in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_02/mapbiomas_fire_origin.ipynb)

Development version of the fire trajectory and origin product. It starts from [`version_01`](../version_01/) and receives improvements one step at a time, each one compared with v1 on October 2026. Everything this version writes goes to `_v2` folders and collections, so v1 data is never changed.

📖 Methodology, explained interactively: [mapbiomas.github.io/brazil-fire/fire_origin/](https://mapbiomas.github.io/brazil-fire/fire_origin/)

## 🗂️ Folder structure

```
mapbiomas_fire_monitor/fire_origin/version_02/
├── README.md
└── mapbiomas_fire_origin.ipynb   # whole pipeline in a single Colab notebook
```

## 🗺️ Improvement plan

| Step | Change | Changes the result? | Status |
|---|---|---|---|
| P1 | Outputs in `_v2` folders/collections (already created, with the v1 DBSCAN CSVs of Apr–Sep 2026 copied as the test base); step 2.1 reads the right folder; delete cell locked | No | ✅ done |
| P2 | Progress and timing messages in step 2 | No | ✅ done |
| P3 | Faster step 2: cluster-ID inheritance vectorized (no per-point loop), no GeoDataFrame | No (byte-identical CSVs on a synthetic test) | ✅ done |
| P4 | Retroactive update only for events that continued into the month; rewrite only changed files; record changed months (`_meses_alterados.json`); step 2.0 compares with v1 | Yes (fix) | ✅ done |
| P5 | Rebuild, in steps 3, 3.1 and 4, the months changed by the retroactive update (step 4 with ±3 months; skip months whose burned area is not published yet) | Yes (update) | ✅ done |
| P6 | Rasterization keeps the lowest relative time per pixel, so the origin pixel is not overwritten | Yes (fix) | ✅ done |
| P7 | Faster rasterization: only blocks with hotspots; larger CSV chunks | No | ✅ done |
| P8 | Step 4: smaller band types, month checks in Python, pyramid policy that does not mix the fallback value 2 (time band stays in milliseconds) | Slightly (format) | ✅ done |
| P9 | Folder/file names in English by step (`01_hotspots`, `02_events`, `03_trajectory_raster`); band `fire_relative_time` | No | ✅ done |
| P10 | Step 2.1 kept: rebuilds changed months and waits for the ingestion | No | ✅ done |
| P11 | Trajectory search goes backwards first (M, M-1, M-2, M-3), then forwards | Yes (method) | ✅ done |
| P12 | Code as a package in `src/` and a notebook in interface format (like `version_05`); step 4 reports when it finishes | No | pending |
| P13 | Time in minutes, if the hotspots have minute precision | No | pending |

## ▶️ How to run

1. Open the notebook with the Colab badge above.
2. Run the import, authentication and parameters cells (`VERSAO = 'v2'`).
3. Run the helper-functions cell after the parameters, then the steps in order. Steps 1 and 3.1 wait for their GEE tasks; steps 2.1 and 4 only submit them ([Task Manager](https://code.earthengine.google.com/tasks)).

Step 1 writes to the same hotspot folder as v1 (`01_FOCOS_MENSAIS_ORIGINAL`), which is input data shared by both versions; `SOBRESCREVER_ETAPA1 = False` keeps the CSVs already exported by v1.

The `_v2` GEE folder and collections (`focos-st-dbscan-output_v2`, `st_fire_origins_raster30m_v2`, `fire_monitor_trajetory_v2`) were created once on 2026-12-01 with a preparation cell that was then removed; they must exist before steps 2.1, 3.1 and 4.

## 🕒 Version history

- **2026-12-01** – version_02 created from version_01 v1.0.2 with P1, P2 and P3.
- **2026-12-01** – P4. Synthetic 8-month test: v1 left 305 hotspots in 9 events with a wrong `Lapsetime` (events that started before the 6-month window were recalculated with only part of their hotspots); v2 had none.
- **2026-12-01** – Preparation cell removed (already run); step 1 defaults to not overwriting; `process_feature`, `_read_csv_optimized`, `run_st_dbscan`, `get_traj_image` and `consolidate_month` written more compactly (step 2 output byte-identical and same GEE operations on a test).
- **2026-12-01** – P5. New helper cell (months to process, wait for GEE tasks). Steps 3 and 3.1 redo the window plus the months changed by step 2, replacing the old TIFF/image; step 3.1 waits for the ingestions; step 4 redoes every month within ±3 months of a rebuilt raster and skips months without published burned area. Tested with simulated GCS/GEE.
- **2026-12-01** – P6 + P7 (step 3): one hotspot per pixel, the one with the lowest `R_lapsetime` (tie: earliest); only blocks with hotspots are written/filled; CSV read in 2,000,000-row chunks. Synthetic test with rasterio: identical raster when no two hotspots share a pixel; with shared pixels the old code lost 50 of 58 origin pixels, the new one none; chunk size does not change the result.
- **2026-12-01** – P8 (step 4): band types Float32 (trajectory), Int32 (cluster), Float64 (time in ms), UInt8 (origin zone/point); months with a raster checked once in Python; trajectory pyramid by minimum.
- **2026-12-01** – Step P9 (changing the event rule: separate distance/time limits, merging events, non-repeating IDs) removed from the plan.
- **2026-12-01** – Full reprocessing mode (`ANO_REPROCESSAR`: one year at a time, 2019 → 2026), a check panel (`conferir()`: what exists at each step, month by month; `detalhado=True` adds hotspot/event counts and the longest event) and final-product checks (`estatisticas_produto`, `mapa_produto`).

## 📚 Data sources

Same as [`version_01`](../version_01/README.md#-data-sources).
- **2026-12-02** – P9–P11: English names (`gs://mapbiomas-fire/monitor/fire_origin/v2/{01_hotspots,02_events,03_trajectory_raster}`, GEE `fire_origin_v2/{events,trajectory_raster,fire_origin}`), `_changed_months.json`, band `fire_relative_time`; step 2.1 rebuilds changed months and waits; trajectory search backwards first. The GEE folder and collections are created automatically by the helper cell. Hotspots must be exported again to the new folder (step 1).
