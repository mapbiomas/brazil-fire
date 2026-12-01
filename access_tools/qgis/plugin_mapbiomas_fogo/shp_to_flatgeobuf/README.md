# shp_to_flatgeobuf

Small script that converts shapefiles (`.shp`) to [FlatGeobuf](https://flatgeobuf.org/) (`.fgb`), a single-file, spatially indexed format that is fast to read in QGIS, GDAL and web maps.

## Requirements

```bash
pip install geopandas
```

## Usage

Run from the repository root:

```bash
# one file (output next to the input)
python access_tools/qgis/plugin_mapbiomas_fogo/shp_to_flatgeobuf/shp_to_flatgeobuf.py data/fire_scars.shp

# a whole folder (recursive), writing to another folder
python access_tools/qgis/plugin_mapbiomas_fogo/shp_to_flatgeobuf/shp_to_flatgeobuf.py data/ -o out/

# reproject while converting
python access_tools/qgis/plugin_mapbiomas_fogo/shp_to_flatgeobuf/shp_to_flatgeobuf.py data/ -o out/ --crs EPSG:4326
```

| Option | Description |
| --- | --- |
| `-o`, `--output-dir` | Output folder (default: next to each input file) |
| `--crs` | Reproject, e.g. `EPSG:4326` (default: keep the original CRS) |
| `--overwrite` | Replace existing `.fgb` files (default: skip with an error) |

Each file is converted independently; a failure is reported and the others continue. The exit code is `1` if any file failed.

## Google Colab (Earth Engine assets -> public GitHub Release)

`colab_assets_to_flatgeobuf.ipynb` converts a vector asset per year (e.g. `annual_burned-brazil_burned_area_1985` ... `2025`) into one `.fgb` per year and publishes each one as an asset of a GitHub Release (`fire-col5-1-annual-burned-fgb`) of this repository, so anyone can open it by URL (for example in the MapBiomas Fogo QGIS plugin):

`https://github.com/mapbiomas/brazil-fire/releases/download/fire-col5-1-annual-burned-fgb/annual_burned-brazil_burned_area_<year>.fgb`

Earth Engine assets cannot store `.fgb` files and the MapBiomas storage buckets are not public, so releases are used. Each asset is exported to a temporary shapefile in your Google Drive, converted (a copy of the `.fgb` stays in your Drive), uploaded to the release, and the temporary files are deleted. Limits: 2 GiB per file. Requirements: read access to the assets and a GitHub token with write access to this repository, stored as the Colab secret `GITHUB_TOKEN` (never paste it in the notebook). The notebook runs `YEARS = [1985]` by default; test the URL in QGIS before publishing all years.

## Notes

- Attribute names longer than 10 characters are already truncated in the source shapefile; the conversion does not restore them.
- FlatGeobuf holds one geometry type per file, like a shapefile.

## Tests

```bash
python -m unittest discover -s access_tools/qgis/plugin_mapbiomas_fogo/shp_to_flatgeobuf/tests
```
