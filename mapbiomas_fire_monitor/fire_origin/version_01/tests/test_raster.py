"""Step 3 on synthetic hotspots: a pixel shared by several hotspots keeps the lowest R (the origin)."""
import numpy as np
import pandas as pd
import rasterio

from fire_origin import step3_raster as r


def test_shared_pixel_keeps_origin_and_blocks_are_sparse(tmp_path):
    rows = [  # same pixel: the origin (R = 0) comes first in time but LAST in the file
        {"Longitude": -50.0004, "Latitude": -12.0005, "DataHora": "2026-10-01 10:00:00", "R_lapsetime": 0.6, "system:time_start": 3, "CLUSTER_ID": 1},
        {"Longitude": -50.0004, "Latitude": -12.0005, "DataHora": "2026-10-01 00:00:00", "R_lapsetime": 0.0, "system:time_start": 1, "CLUSTER_ID": 1},
        {"Longitude": -50.0105, "Latitude": -12.0105, "DataHora": "2026-10-02 00:00:00", "R_lapsetime": 1.0, "system:time_start": 9, "CLUSTER_ID": 1},
        {"Longitude": -40.0, "Latitude": -5.0, "DataHora": "2026-10-03 00:00:00", "R_lapsetime": 0.5, "system:time_start": 5, "CLUSTER_ID": 2}]
    csv = tmp_path / "e.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    r.read_chunks = lambda uri, cols, chunk=r.CSV_CHUNK: pd.read_csv(uri, usecols=lambda c: c in cols, chunksize=chunk)
    extent = r.compute_extent([str(csv)])
    profile, w, h = r.make_profile(*extent)
    inter, final = tmp_path / "i.tif", tmp_path / "f.tif"
    blocks = r.rasterize_chunks([str(csv)], str(inter), profile, w, h, extent[0], extent[3], block=2048)
    r.fill_nodata(str(inter), str(final), profile, w, h, blocks, block=2048)
    with rasterio.open(inter) as ds:
        data = ds.read()
        row, col = ds.index(-50.0004, -12.0005)
    assert data[0, row, col] == 0.0 and data[1, row, col] == 1                 # lowest R (and its time) stayed
    assert len(blocks) < ((w + 2047) // 2048) * ((h + 2047) // 2048)           # not every block was written
    with rasterio.open(final) as ds:
        filled = ds.read(1)
    assert (filled != r.NODATA).sum() > (data[0] != r.NODATA).sum()            # nearest-hotspot fill added pixels
