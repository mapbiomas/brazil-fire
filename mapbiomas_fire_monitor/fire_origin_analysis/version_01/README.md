# MapBiomas Fire Monitor – Fire Origin Analysis (version_01)

Where fires start: number of fires by **land cover** (MapBiomas Collection 11, legend level 1.1) and by **land tenure** (7 classes) of their origin, by state, municipality and month, plus ~5 km fishnet maps (Pará first) compared with the previous year and with the mean of earlier years.

Analysis only: it reads the existing origin product [`fire_origin/version_01`](../../fire_origin/version_01/) (`fire_monitor_trajetory_v1`) and does not reprocess it.

## 🗂️ Folder structure

```
fire_origin_analysis/version_01/
├── README.md
├── src/
│   ├── origin_points.py   # Earth Engine: one origin point per fire, with land cover, tenure and municipality
│   └── aggregate.py       # pandas: state/municipality x month tables, 5 km fishnet, page data
├── tools/
│   ├── build_from_csv.py  # origin-point CSVs -> app/data/ and tables/
│   └── make_demo_data.py  # fake data to work on the page (shows a "sample data" banner)
├── data_raw/              # origin-point CSVs and municipality names
├── tables/                # wide CSV tables (one column per class)
└── app/                   # static page (index.html + data/)
```

## 🔥 Definitions

| Term | Meaning |
|---|---|
| Fire | One `fire_cluster_id` (> 0) with at least one `fire_origin_point = 1` pixel in the month |
| Origin class | Land cover (legend 1.1) and land tenure of the origin pixel; if a fire has several origin patches, the largest one counts |
| Fishnet cell | 5 000 m square in Web Mercator (true side 4.92–5.00 km in Pará); value = fires whose origin falls in it |
| vs previous year | Same months of the previous year |
| vs mean | Mean of the same months over all earlier years available (the trajectory product starts in 2019) |

Land-tenure classes: Assentamento, Terra Indígena, Unidade de Conservação, FPND, outras terras públicas, imóveis rurais, outros.

## ▶️ How to run

1. Export the origin points of each month (`src/origin_points.py`, `export_month(year, month)`; default output is a table asset in `FOGO/MONITORAMENTO/fire_origin_points_v1`, which works with the mbsa queue), or download them as CSV into `data_raw/`.
2. `python tools/build_from_csv.py data_raw/origin_points_*.csv` writes `app/data/` and `tables/`.
3. Open `app/index.html` through a local server (`python -m http.server` in `app/`).

## 📚 Data sources

- Origin: `projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_monitor_trajetory_v1`
- Land cover: `projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_coverage_v3`
- Land tenure: `projects/ee-ipam/assets/IPAM/FUNDIARIO/Base_Fundiaria_v4_IPAM_semCAR_2026`
- Municipalities: `projects/mapbiomas-workspace/AUXILIAR/municipios_2025`; names in `data_raw/municipios.csv` from [kelvins/municipios-brasileiros](https://github.com/kelvins/municipios-brasileiros) (MIT)

## 🕒 Version history

- **v1.0.0 (2026-12-01)** – first version: origin points, tables, fishnet and page; preliminary run for Pará, September 2026 (last month available in the trajectory product).
