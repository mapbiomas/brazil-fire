# MapBiomas Fire Monitor

Scripts for the continuous monitoring of fire in Brazil: products derived from the monthly MapBiomas Fire Monitor and tools to export and distribute its data.

## 🗂️ Folder structure

```
mapbiomas_fire_monitor/
├── fire_origin/
│   ├── prototype/    # first single-notebook version (assets named ..._v1)
│   ├── version_01/   # first definitive version: package, interface notebook, new folder names
│   └── methodology/  # interactive methodology page (GitHub Pages)
├── version_01/       # export & distribution tool (export_and_vectorization)
└── version_02/       # export & distribution engine (mapbiomas_cog package)
```

| Folder | What it is |
|---|---|
| [`fire_origin/version_01`](./fire_origin/version_01/) | Monthly fire trajectory and ignition-origin product, first definitive version (`fire_origin/v1` in the bucket and `fire_origin_v1` in GEE) |
| [`fire_origin/prototype`](./fire_origin/prototype/) | The single notebook that produced the first assets (`..._v1` names); kept for reference |
| [`fire_origin/methodology`](./fire_origin/methodology/) | Interactive explanation of the method, published at [mapbiomas.github.io/brazil-fire/fire_origin](https://mapbiomas.github.io/brazil-fire/fire_origin/) |
| [`version_01/export_and_vectorization`](./version_01/export_and_vectorization/) | Export, mosaic, publication and optional vectorization of MapBiomas catalog data |
| [`version_02`](./version_02/) | Tiled, resumable COG export engine that replaces the version_01 export |

Product folders follow `<product>/version_NN`, where `NN` is the version of the product (the version is also the first folder of the bucket path, e.g. `fire_origin/v1/01_hotspots`).
