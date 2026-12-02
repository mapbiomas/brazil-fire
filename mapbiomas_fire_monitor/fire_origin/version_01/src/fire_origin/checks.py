"""Checks: what exists at each step (month by month), product statistics and a map, source of the trajectory."""
import ee
import pandas as pd

from . import gee
from .months import shift_month, ym


def _try(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def status(cfg, months=None, detailed=False):
    """Table with what exists at each step. Columns that need GEE show "?" when the account cannot read GEE.
    detailed=True also reads the CSVs (slower)."""
    fs, opts = gee.gcs(), {"token": "google_default"}
    months = months or cfg.months()
    rasters = _try(lambda: gee.list_children(cfg.gee_raster_collection))
    products = _try(lambda: gee.list_children(cfg.gee_product_collection))
    tables = _try(lambda: gee.list_children(cfg.gee_events_folder))
    changed = _try(lambda: gee.read_changed_months(cfg), set())
    rows = []
    for y, m in months:
        n = ym(y, m)
        csv1, csv2 = f"{cfg.gcs_hotspots}/hotspots_{n}.csv", f"{cfg.gcs_events}/events_{n}.csv"
        tif = f"{cfg.gcs_raster}/trajectory_{n}.tif"
        has_burned = None if products is None else _try(lambda: gee.asset_exists(f"{cfg.burned_asset_col}/brazil-{y}-{m}"), True)
        row = {"month": n,
               "1 hotspots": "✅" if fs.exists(csv1) else "❌",
               "2 events": "✅" if fs.exists(csv2) else "❌",
               "2.1 table": "?" if tables is None else ("✅" if f"events_{n}" in tables else "❌"),
               "3 TIFF": f"✅ {fs.size(tif) / 1e6:.0f} MB" if fs.exists(tif) else "❌",
               "3.1 raster": "?" if rasters is None else ("✅" if n in rasters else "❌"),
               "4 product": "?" if products is None else ("✅" if n in products else ("⏳" if not has_burned else "❌")),
               "changed": "•" if (y, m) in changed else ""}
        if detailed and fs.exists(csv1) and fs.exists(csv2):
            total = len(pd.read_csv(csv1, usecols=["latitude"], storage_options=opts))
            d = pd.read_csv(csv2, usecols=["CLUSTER_ID", "Lapsetime"], storage_options=opts)
            row.update({"hotspots": total, "in events": len(d), "% in events": round(100 * len(d) / max(total, 1), 1),
                        "events": d["CLUSTER_ID"].nunique(), "longest event (days)": round(d["Lapsetime"].max() / 24, 1)})
        rows.append(row)
    return pd.DataFrame(rows)


def product_stats(cfg, year, month, scale=1000):
    """Area (km²) with trajectory, without trajectory (R = 2) and in the origin zone, for one month of the final product."""
    img = ee.Image(f"{cfg.gee_product_collection}/{ym(year, month)}")
    r, area = img.select("fire_relative_time"), ee.Image.pixelArea().divide(1e6)
    parts = ee.Image.cat([area.updateMask(r.gte(0).And(r.lte(1))).rename("with_trajectory"),
                          area.updateMask(r.eq(2)).rename("without_trajectory"),
                          area.updateMask(img.select("fire_origin_zone").eq(1)).rename("origin_zone")])
    km2 = parts.reduceRegion(ee.Reducer.sum(), cfg.region(), scale, maxPixels=1e13, bestEffort=True).getInfo()
    total = (km2["with_trajectory"] or 0) + (km2["without_trajectory"] or 0)
    print(f"📊 {year}-{month:02d}: burned ≈ {total:,.0f} km² | with trajectory {100 * (km2['with_trajectory'] or 0) / max(total, 1):.1f}% "
          f"| without (R = 2) {100 * (km2['without_trajectory'] or 0) / max(total, 1):.1f}% | origin zone ≈ {km2['origin_zone'] or 0:,.0f} km²")
    return km2


def product_map(cfg, year, month):
    """Interactive map of one month of the final product."""
    import geemap
    img = ee.Image(f"{cfg.gee_product_collection}/{ym(year, month)}")
    r = img.select("fire_relative_time")
    m = geemap.Map(center=[-10, -55], zoom=4)
    m.addLayer(r.updateMask(r.lte(1)), {"min": 0, "max": 1, "palette": ["5c0f0a", "a01e10", "d6481e", "f08c28", "f8d66e"]}, "Trajectory R (0 to 1)")
    m.addLayer(r.eq(2).selfMask(), {"palette": ["a8a29e"]}, "No trajectory (R = 2)")
    m.addLayer(img.select("fire_origin_point").selfMask(), {"palette": ["000000"]}, "Origin point")
    return m


def trajectory_source(cfg, year, month, collection=None, scale=1000):
    """Which month each scar pixel's trajectory comes from, in km² and %, with the search order of the config."""
    collection = collection or cfg.gee_raster_collection
    existing = gee.list_children(collection)
    burned = ee.Image(f"{cfg.burned_asset_col}/brazil-{year}-{month}").selfMask().gt(0)
    source = ee.Image.constant(0).updateMask(ee.Image.constant(0))
    for off in reversed(cfg.search_order):
        y, m = shift_month(year, month, off)
        if y < 2019 or ym(y, m) not in existing:
            continue
        r = ee.Image(f"{collection}/{ym(y, m)}").select("R_lapsetime")
        source = ee.Image.constant(off + 10).updateMask(r.gte(0).And(r.lte(1))).unmask(source, sameFootprint=False)
    source = source.unmask(99).updateMask(burned).toInt().rename("source")
    res = ee.Image.pixelArea().divide(1e6).addBands(source).reduceRegion(
        ee.Reducer.sum().group(1, "source"), cfg.region(), scale, maxPixels=1e13, bestEffort=True).getInfo()
    total = sum(g["sum"] for g in res["groups"]) or 1
    rows = []
    for g in sorted(res["groups"], key=lambda g: g["source"]):
        off = g["source"] - 10
        if g["source"] == 99:
            label, kind = "no trajectory (R = 2)", "-"
        else:
            y, m = shift_month(year, month, off)
            label, kind = f"{ym(y, m)} ({'M' if off == 0 else f'M{off:+d}'})", ("same month" if off == 0 else "earlier" if off < 0 else "later")
        rows.append({"trajectory from": label, "group": kind, "km2": round(g["sum"]), "%": round(100 * g["sum"] / total, 1)})
    df = pd.DataFrame(rows)
    print(f"🔥 Scar {year}-{month:02d}: " + " | ".join(f"{k}: {v:.1f}%" for k, v in df.groupby("group")["%"].sum().items()))
    return df


def compare_with_prototype(cfg, months=None, prototype_base=None):
    """Compare this version's event CSVs with the prototype's CSVs month by month (hotspots, events, changed Lapsetime/R)."""
    fs, opts = gee.gcs(), {"token": "google_default"}
    prototype_base = prototype_base or f"gs://{cfg.bucket}/monitor/product_fire_origin/02_st-dbscan-output_v1"
    rows = []
    for y, m in (months or cfg.months()):
        p1, p2 = f"{prototype_base}/DBSCAN_{ym(y, m)}.csv", f"{cfg.gcs_events}/events_{ym(y, m)}.csv"
        if not (fs.exists(p1) and fs.exists(p2)):
            rows.append({"month": ym(y, m), "note": "missing in the prototype or here"})
            continue

        def load(path):
            d = pd.read_csv(path, storage_options=opts, low_memory=False)
            if "foco_id" not in d.columns:
                d["foco_id"] = d["Latitude"].round(5).astype(str) + "_" + d["Longitude"].round(5).astype(str) + "_" + d["DataHora"].astype(str)
            return d.drop_duplicates("foco_id")
        d1, d2 = load(p1), load(p2)
        j = d1.merge(d2, on="foco_id", suffixes=("_proto", "_v1"))
        rows.append({"month": ym(y, m), "hotspots prototype": len(d1), "hotspots v1": len(d2),
                     "events prototype": d1["CLUSTER_ID"].nunique(), "events v1": d2["CLUSTER_ID"].nunique(),
                     "different event": int((j["CLUSTER_ID_proto"] != j["CLUSTER_ID_v1"]).sum()),
                     "different Lapsetime": int((j["Lapsetime_proto"] != j["Lapsetime_v1"]).sum()),
                     "different R": int(((j["R_lapsetime_proto"] - j["R_lapsetime_v1"]).abs() > 1e-6).sum())})
    return pd.DataFrame(rows)
