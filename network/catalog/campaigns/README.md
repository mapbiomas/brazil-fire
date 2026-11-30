# Campaign registry

One JSON file per campaign (`<region>.<product>.json`, e.g. `peru.monitor_01.json`).
A campaign binds a region (a country, a state, a biome) to a data source, sensors,
periodicity, the Earth Engine and Cloud Storage roots and the post-processing (M7)
parameters. It is **configuration, not code**: every version of the catalog reads it.

- The Colab notebooks read this folder from GitHub when cell 0 runs
  (`CAMPAIGNS_SOURCE` empty = `main`; `github@<branch>` to test a branch).
- A private registry can live in a bucket (`gs://bucket/prefix`, with an
  `index.json` and the campaign files) and be added in `CAMPAIGNS_SOURCE`.
- The package ships a copy (`src/fire_catalog/campaigns/`) so it still works offline.

## Add a region

1. Write `<region>.<product>.json` here (copy a similar campaign and change it).
2. Run `python network/catalog/development/version_06/tools/sync_campaigns.py`:
   it validates the file, rewrites `index.json` and refreshes the package copy.
3. Open a pull request. Once merged, the campaign can be picked or typed in cell 0
   of any notebook, without a new package release.

Required keys: `id`, `country`, `source`, `campaign`, `sensors`, `periodicity`,
`gcs_root`, `gee_project`, `gee_root`, `asset_regions`. The rest has defaults
(see `Campaign.from_dict` in `src/fire_catalog/core/M_campaigns.py`).

## Mosaics

The mosaics are decided when the campaign is registered, so M1 and the following
steps only export and offer what was agreed for it:

- `mosaic_methods`: the reductions M1 exports, in order of priority: the first is the
  main one and is tab 1 in M1 (`minnbr`, `minnbr_buffer`, `median`, `minndvi`; the list
  lives in `M_mosaics.py`).
- `export_bands`: the bands M1 exports for each reduction. Default
  `blue, green, red, nir, swir1, swir2, dayOfYear` (`dayOfYear` is the Julian day of the
  minNBR). Extra bands for tests (elevation, slope, a quality band) go here.
- `model_bands`: the bands M4 selects by default for training. Default
  `red, nir, swir1, swir2`. They must be among `export_bands`.

Notebook `90_nova_campanha` asks for them in its "Mosaics" step and checks them.
