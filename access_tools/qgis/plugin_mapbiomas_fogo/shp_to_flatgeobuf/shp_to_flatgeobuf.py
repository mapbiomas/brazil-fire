"""Convert shapefiles (.shp) to FlatGeobuf (.fgb).

Usage (from the repository root):

    python access_tools/qgis/plugin_mapbiomas_fogo/shp_to_flatgeobuf/shp_to_flatgeobuf.py INPUT [-o OUTPUT_DIR] [--crs EPSG:4326] [--overwrite]

INPUT is a .shp file or a folder (searched recursively for .shp files).
Requires: geopandas (and pyogrio, installed with it).
"""
import argparse
import sys
from pathlib import Path


def find_shapefiles(source):
    """Return the list of .shp files for a file or a folder."""
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() != ".shp":
            raise ValueError(f"Not a shapefile: {source}")
        return [source]
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.suffix.lower() == ".shp")
    raise FileNotFoundError(f"Input not found: {source}")


def convert(shp_path, out_dir=None, crs=None, overwrite=False):
    """Convert one shapefile to FlatGeobuf. Returns the output path."""
    import geopandas as gpd  # imported here so --help works without it

    shp_path = Path(shp_path)
    out_dir = Path(out_dir) if out_dir else shp_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (shp_path.stem + ".fgb")

    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} already exists (use --overwrite)")

    gdf = gpd.read_file(shp_path)
    if crs:
        gdf = gdf.to_crs(crs)
    gdf.to_file(out_path, driver="FlatGeobuf", engine="pyogrio")
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert shapefiles to FlatGeobuf (.fgb).")
    parser.add_argument("input", help=".shp file or folder with shapefiles")
    parser.add_argument("-o", "--output-dir", help="output folder (default: next to each input)")
    parser.add_argument("--crs", help="reproject to this CRS, e.g. EPSG:4326 (default: keep original)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing .fgb files")
    args = parser.parse_args(argv)

    files = find_shapefiles(args.input)
    if not files:
        print("No shapefiles found.", file=sys.stderr)
        return 1

    failed = 0
    for shp in files:
        try:
            out = convert(shp, args.output_dir, args.crs, args.overwrite)
            print(f"OK    {shp} -> {out}")
        except Exception as exc:  # keep going with the other files
            failed += 1
            print(f"FAIL  {shp}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
