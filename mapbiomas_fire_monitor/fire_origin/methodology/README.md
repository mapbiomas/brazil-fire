# Fire trajectory and origin · methodology page

## 🔗 Open the page: **[mapbiomas.github.io/brazil-fire/fire_origin/](https://mapbiomas.github.io/brazil-fire/fire_origin/)**

Interactive explanation (Portuguese, English, Spanish) of the fire trajectory and origin product. It opens with a 4-step overview for first-time readers; the detailed workflow (chapter 7) and the technical guide (chapter 9: storage, accounts, bottlenecks) are for the people who develop the product. It covers: how hotspots become fire events (ST-DBSCAN), how the relative time R is computed, how events crossing months are updated, how hotspots become pixels, and how the monthly 30 m product is built. It also lists the changes from `version_01` to `version_02`.

## 🗂️ Folder structure

```
mapbiomas_fire_monitor/fire_origin/methodology/
├── README.md
├── index.html   # the whole page (HTML, CSS and JavaScript, no external dependencies)
└── logos/       # copies of utils/_base/logos/Monitor_*.png, resized
```

## ▶️ Run locally

Open `index.html` in a browser. Add `?lang=pt`, `?lang=en` or `?lang=es` to choose the language.

## Notes

- Published by `.github/workflows/pages.yml` (copied to `_site/fire_origin/`) and listed on the root page (`utils/fire_showcase`).
- All figures use simulated hotspots; the method parameters (2.2 km, 48 h, 2 hotspots, 0.001° raster, 15-pixel fill, ±3 months) come from the notebooks in `../version_01` (and the earlier `../prototype`).
- Text in the three languages lives in the `I18N` object at the top of the script; Spanish and English texts should be reviewed by native speakers.
