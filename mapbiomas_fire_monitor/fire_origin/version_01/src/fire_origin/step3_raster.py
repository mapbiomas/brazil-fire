"""Step 3: rasterize the clustered hotspots (0.001°, South America), fill around them and interpolate R per event."""
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import QhullError

from . import gee
from .months import ym

BANDS = ["R_lapsetime", "system:time_start", "CLUSTER_ID"]
R_IDX, TIME_IDX, EVENT_IDX = 0, 1, 2
RESOLUTION = 0.001            # degrees (~110 m)
NODATA = -9999
FILL_DISTANCE = 15            # pixels filled around the hotspots
BLOCK = 2048                  # block size (pixels)
CSV_CHUNK = 2_000_000         # CSV rows read at a time
CSV_COLUMNS = {"Longitude", "Latitude", "DataHora", *BANDS}
WORKDIR = Path("/content/hotspots_work")


def read_chunks(uri, columns, chunk=CSV_CHUNK):
    return pd.read_csv(uri, usecols=lambda c: c in columns, chunksize=chunk, storage_options={"token": "google_default"})


def valid_rows(chunk):
    chunk = chunk.dropna(subset=["Longitude", "Latitude"])
    return chunk if chunk.empty else chunk.loc[np.isfinite(chunk[["Longitude", "Latitude"]].to_numpy(dtype="float64")).all(axis=1)]


def compute_extent(files, chunk=CSV_CHUNK):
    minx, miny, maxx, maxy, total = float("inf"), float("inf"), float("-inf"), float("-inf"), 0
    for f in files:
        for part in read_chunks(f, {"Longitude", "Latitude"}, chunk):
            v = valid_rows(part)
            if v.empty:
                continue
            xy = v[["Longitude", "Latitude"]].to_numpy(dtype="float64")
            minx, maxx = min(minx, float(xy[:, 0].min())), max(maxx, float(xy[:, 0].max()))
            miny, maxy = min(miny, float(xy[:, 1].min())), max(maxy, float(xy[:, 1].max()))
            total += len(v)
    if total == 0:
        raise ValueError("No valid hotspots in the CSVs.")
    return minx, miny, maxx, maxy


def make_profile(minx, miny, maxx, maxy):
    width, height = int(np.ceil((maxx - minx) / RESOLUTION)) + 1, int(np.ceil((maxy - miny) / RESOLUTION)) + 1
    profile = {"driver": "GTiff", "height": height, "width": width, "count": len(BANDS), "dtype": "float64", "crs": "EPSG:4326",
               "transform": from_origin(minx, maxy, RESOLUTION, RESOLUTION), "nodata": NODATA, "tiled": True,
               "blockxsize": 512, "blockysize": 512, "compress": "deflate", "BIGTIFF": "YES"}
    return profile, width, height


def band_values(chunk):
    if "system:time_start" not in chunk.columns:
        chunk["system:time_start"] = (chunk["DataHora"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    values = chunk[BANDS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    values[~np.isfinite(values)] = NODATA
    return values


def _inf_nodata(x):
    return np.where(x == NODATA, np.inf, x)


def rasterize_chunks(files, path, profile, width, height, minx, maxy, chunk=CSV_CHUNK, block=BLOCK):
    """Hotspots into pixels, only in blocks that have hotspots (unwritten blocks read as NODATA). When several
    hotspots share a pixel, the one with the lowest R (tie: earliest) stays. Returns the blocks with hotspots."""
    block_cols = (width + block - 1) // block
    blocks_with_hotspots = set()
    with rasterio.open(path, "w+", **profile) as dst:
        for f in files:
            print(f"Rasterizing: {f}")
            for part in read_chunks(f, CSV_COLUMNS, chunk):
                part["DataHora"] = pd.to_datetime(part["DataHora"])
                rows = valid_rows(part)
                if rows.empty:
                    continue
                lons, lats = rows["Longitude"].to_numpy("float64"), rows["Latitude"].to_numpy("float64")
                r_f, c_f = (maxy - lats) / RESOLUTION, (lons - minx) / RESOLUTION
                r_i, c_i = np.rint(r_f), np.rint(c_f)
                r_f = np.where(np.isclose(r_f, r_i, rtol=0, atol=1e-9), r_i, r_f)
                c_f = np.where(np.isclose(c_f, c_i, rtol=0, atol=1e-9), c_i, c_f)
                lines, cols = np.floor(r_f).astype("int64"), np.floor(c_f).astype("int64")
                values = band_values(rows)
                block_id = (lines // block) * block_cols + cols // block
                order = np.argsort(block_id, kind="stable")
                block_id, lines, cols, values = block_id[order], lines[order], cols[order], values[order]
                ids, starts = np.unique(block_id, return_index=True)
                ends = np.append(starts[1:], len(block_id))
                for bid, a, b in zip(ids, starts, ends):
                    blocks_with_hotspots.add(int(bid))
                    l0, c0 = int(bid // block_cols) * block, int(bid % block_cols) * block
                    win = Window(c0, l0, min(block, width - c0), min(block, height - l0))
                    data = dst.read(window=win)
                    ll, cc, v = lines[a:b] - l0, cols[a:b] - c0, values[a:b]
                    r, t = _inf_nodata(v[:, R_IDX]), _inf_nodata(v[:, TIME_IDX])
                    px = ll * int(win.width) + cc
                    o = np.lexsort((t, r, px))
                    one = o[np.r_[True, px[o][1:] != px[o][:-1]]]          # one hotspot per pixel: lowest R
                    l1, c1 = ll[one], cc[one]
                    r_at, t_at = _inf_nodata(data[R_IDX, l1, c1]), _inf_nodata(data[TIME_IDX, l1, c1])
                    better = (data[EVENT_IDX, l1, c1] == NODATA) | (r[one] < r_at) | ((r[one] == r_at) & (t[one] < t_at))
                    sel = one[better]
                    data[:, ll[sel], cc[sel]] = v[sel].T
                    dst.write(data, window=win)
    return blocks_with_hotspots


def group_by_cluster(clusters):
    order = np.argsort(clusters, kind="stable")
    sorted_ = clusters[order]
    ids, starts = np.unique(sorted_, return_index=True)
    return {i: order[a:b] for i, a, b in zip(ids, starts, np.append(starts[1:], len(sorted_)))}


def fill_by_cluster(data):
    """Nearest-hotspot fill up to FILL_DISTANCE pixels, then linear interpolation of R inside each event."""
    val_r, val_t, clusters = data[R_IDX], data[TIME_IDX], data[EVENT_IDX]
    seeds = clusters != NODATA
    out = np.full_like(data, NODATA)
    if not seeds.any():
        return out
    dist, (near_l, near_c) = distance_transform_edt(~seeds, return_indices=True)
    reach = dist <= FILL_DISTANCE
    cluster_px = clusters[near_l, near_c]
    out[EVENT_IDX] = np.where(reach, cluster_px, NODATA)
    out[TIME_IDX] = np.where(reach, val_t[near_l, near_c], NODATA)
    out[R_IDX] = np.where(reach, val_r[near_l, near_c], NODATA)
    tl, tc = np.nonzero(reach)
    sl, sc = np.nonzero(seeds)
    targets, by_seed = group_by_cluster(cluster_px[tl, tc]), group_by_cluster(clusters[sl, sc])
    for cid, idx in by_seed.items():
        if len(idx) < 3 or cid not in targets:
            continue
        ls, cs = sl[idx], sc[idx]
        try:
            interp = LinearNDInterpolator(np.column_stack([cs, ls]), val_r[ls, cs])
        except QhullError:
            continue
        la, ca = tl[targets[cid]], tc[targets[cid]]
        res = interp(np.column_stack([ca, la]))
        ok = np.isfinite(res)
        out[R_IDX][la[ok], ca[ok]] = res[ok]
    return out


def fill_nodata(src_path, dst_path, profile, width, height, blocks_with_hotspots=None, block=BLOCK):
    """Fill in blocks with a margin; blocks without hotspots in them or their neighbours stay NODATA."""
    block_cols = (width + block - 1) // block
    with rasterio.open(src_path) as src, rasterio.open(dst_path, "w", **profile) as dst:
        for l0 in range(0, height, block):
            for c0 in range(0, width, block):
                bl, bc = l0 // block, c0 // block
                near = {(bl + dl) * block_cols + bc + dc for dl in (-1, 0, 1) for dc in (-1, 0, 1)
                        if bl + dl >= 0 and 0 <= bc + dc < block_cols}
                if blocks_with_hotspots is not None and not (near & blocks_with_hotspots):
                    continue
                win = Window(c0, l0, min(block, width - c0), min(block, height - l0))
                ml, mc = min(FILL_DISTANCE, l0), min(FILL_DISTANCE, c0)
                big = Window(c0 - mc, l0 - ml, min(win.width + mc + FILL_DISTANCE, width - c0 + mc), min(win.height + ml + FILL_DISTANCE, height - l0 + ml))
                data = fill_by_cluster(src.read(window=big))
                dst.write(data[:, ml:ml + int(win.height), mc:mc + int(win.width)], window=win)
        dst.descriptions = tuple(BANDS)


def run(cfg):
    fs = gee.gcs()
    WORKDIR.mkdir(parents=True, exist_ok=True)
    changed = gee.read_changed_months(cfg)
    todo = gee.months_to_redo(cfg)
    for i, (year, month) in enumerate(todo, 1):
        gee.progress(f"{year}-{month:02d} · montando a trajetória", i, len(todo))
        name = f"trajectory_{ym(year, month)}.tif"
        dest = f"{cfg.gcs_raster}/{name}"
        marker = " (changed by step 2)" if (year, month) in changed else ""
        print(f"\n{gee.BLUE}⏳ RASTER {ym(year, month)}{marker}{gee.RESET}")
        csv = f"{cfg.gcs_events}/events_{ym(year, month)}.csv"
        if not fs.exists(csv):
            print(f"{gee.RED}❌ {ym(year, month)}: CSV not found ({csv}).{gee.RESET}")
            continue
        if fs.exists(dest) and ((year, month) not in changed or gee.up_to_date(gee.gcs_time(fs, dest), gee.gcs_time(fs, csv))):
            print(f"{gee.YELLOW}⏭️ {ym(year, month)}: TIFF already up to date (newer than the CSV).{gee.RESET}")
            continue
        t0 = time.time()
        local = WORKDIR / name
        extent = compute_extent([csv])
        profile, width, height = make_profile(*extent)
        with TemporaryDirectory(dir=WORKDIR) as tmp:
            inter = Path(tmp) / "intermediate.tif"
            blocks = rasterize_chunks([csv], inter, profile, width, height, extent[0], extent[3])
            fill_nodata(inter, local, profile, width, height, blocks)
            if fs.exists(dest):
                print(f"♻️ Replacing the old TIFF of {ym(year, month)}")
                fs.rm(dest)
            fs.put(str(local), dest)
        local.unlink(missing_ok=True)
        print(f"{gee.GREEN}✅ {ym(year, month)} uploaded ({(time.time() - t0) / 60:.1f} min){gee.RESET}")
