# MapBiomas Fire Monitor – Fire Trajectory and Origin

Monthly product that groups the hotspots detected by satellites into fire events, estimates the order in which each event spread (the spread trajectory) and delimits the likely origin of the fire. The result is placed inside the monthly burned-area scar of the Fire Monitor, at 30 m, with 5 bands: spread trajectory, event number, time, origin zone and origin point.

## 🔗 Open in Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_01/notebooks/fire_origin.ipynb)

📖 **Methodology, explained interactively:** [mapbiomas.github.io/brazil-fire/fire_origin](https://mapbiomas.github.io/brazil-fire/fire_origin/)

## 🗂️ Folder structure

```
mapbiomas_fire_monitor/fire_origin/
├── README.md
├── version_01/     # first definitive version: package (src/), interface notebook, tests
├── prototype/      # the single notebook that produced the first assets, kept for reference
└── methodology/    # the interactive methodology page (GitHub Pages)
```

| Folder | What it is | Open |
|---|---|---|
| [`version_01`](./version_01/) | Package `fire_origin` (one module per step), a Colab interface (pick the year, run each step with a button, see the status of every month) and offline tests. Writes to `gs://mapbiomas-fire/monitor/fire_origin/v1/` and `fire_origin_v1` in GEE | [Interface notebook](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_01/notebooks/fire_origin.ipynb) · [single notebook](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/version_01/mapbiomas_fire_origin.ipynb) |
| [`prototype`](./prototype/) | The first version, a single notebook (assets named `..._v1`). Not developed further | [Notebook](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/mapbiomas_fire_monitor/fire_origin/prototype/mapbiomas_fire_origin.ipynb) |
| [`methodology`](./methodology/) | Static page in Portuguese, English and Spanish: overview in 4 steps, how events, trajectory and the final product are built, detailed workflow and technical guide | [Page](https://mapbiomas.github.io/brazil-fire/fire_origin/) |

## ▶️ How to run

1. Open the interface notebook with the badge above and run the connect cell (authorize Earth Engine).
2. Choose the year and run the steps **in order**: 1 Hotspots → 2 Events → 2.1 Upload GEE (events) → 3 Trajectory → 3.1 Upload GEE (trajectory) → 4 Burned area of the month, checking the status table after each one.
3. To reprocess the series, do one year at a time, in order (2019, 2020, …).

A hint next to each button suggests which account to use: the *service* account (Colab Pro, one GEE task at a time) for the heavy Colab steps 2 and 3, and the *super* account (up to 40 GEE tasks) for the steps that send many tasks to GEE (1, 2.1, 3.1 and 4).

## 📚 Inputs

- Monthly hotspots for South America (all satellites), as GEE assets.
- Monthly burned-area scars of the [MapBiomas Fire Monitor](https://plataforma.brasil.mapbiomas.org/).
- Access to the private assets and to the bucket requires MapBiomas Fire credentials.
