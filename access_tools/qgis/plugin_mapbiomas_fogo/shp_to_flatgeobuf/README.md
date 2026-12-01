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

## Google Colab (Earth Engine assets, one `.fgb` per year)

`colab_assets_to_flatgeobuf.ipynb` converts a vector asset per year (e.g. `annual_burned-brazil_burned_area_1985` ... `2025`) into one `.fgb` per year in a **private** Cloud Storage bucket (nothing is made public). Earth Engine assets cannot store `.fgb` files, so the output is a bucket folder. Each asset is exported to a temporary shapefile in the bucket, converted, uploaded and the temporary files are deleted. Set the asset folder, project and bucket in the "Settings" cell; the account needs read access to the assets and write access to the bucket. The last section of the notebook explains how to read the private files (GeoPandas, QGIS, sharing, signed URLs).

## Notes

- Attribute names longer than 10 characters are already truncated in the source shapefile; the conversion does not restore them.
- FlatGeobuf holds one geometry type per file, like a shapefile.

## Tests

```bash
python -m unittest discover -s access_tools/qgis/plugin_mapbiomas_fogo/shp_to_flatgeobuf/tests
```
