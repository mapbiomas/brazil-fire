"""Step 4: final product (30 m, 5 bands per month): trajectory inside the monthly burned-area scar.

Bands: fire_relative_time (Float32, 0-1; 2 = burned without trajectory), fire_cluster_id (Int32, 0 = none),
fire_time_start (Float64, ms; 0 = none), fire_origin_zone (UInt8, R <= 0.1), fire_origin_point (UInt8, R == 0).
The search for each scar pixel goes backwards first (M, M-1, M-2, M-3) and then forwards (M+1, M+2, M+3).
"""
import ee

from . import gee
from .months import shift_month, ym

FINAL_BANDS = ["fire_relative_time", "fire_cluster_id", "fire_time_start"]
PYRAMIDING = {"fire_relative_time": "min", "fire_cluster_id": "sample", "fire_time_start": "sample",
              "fire_origin_zone": "mode", "fire_origin_point": "mode"}


def trajectory_image(cfg, year, month):
    """Monthly raster with the final band names; valid only where there is a trajectory (0 <= R <= 1)."""
    img = ee.Image(f"{cfg.gee_raster_collection}/{ym(year, month)}")
    r = img.select("R_lapsetime").toDouble()
    r = r.updateMask(r.gte(0).And(r.lte(1))).rename("fire_relative_time")
    cl = img.select("CLUSTER_ID").toDouble()
    cl = cl.updateMask(cl.neq(-9999)).unmask(0).rename("fire_cluster_id")
    t = img.select("system_time_start").toDouble()
    t = t.updateMask(t.neq(-9999)).unmask(0).rename("fire_time_start")
    return ee.Image.cat([r, cl, t]).updateMask(r.mask()).toDouble()


def consolidate_month(cfg, year, month, rasters):
    """`rasters`: names (YYYY_MM) of the months that already have a trajectory raster in GEE."""
    burn = ee.Image(f"{cfg.burned_asset_col}/brazil-{year}-{month}").selfMask()
    base_date = ee.Date.fromYMD(year, month, 1)
    empty = ee.Image.constant([0, 0, 0]).rename(FINAL_BANDS).toDouble().updateMask(ee.Image.constant(0))
    composite = empty
    for offset in reversed(cfg.search_order):  # reversed: the highest priority is laid on top
        y, m = shift_month(year, month, offset)
        if y >= 2019 and ym(y, m) in rasters:
            composite = trajectory_image(cfg, y, m).unmask(composite, sameFootprint=False)
    fallback = ee.Image.constant([2.0, 0.0, 0.0]).rename(FINAL_BANDS).toDouble()
    base = composite.unmask(fallback, sameFootprint=False).updateMask(burn.gt(0)).toDouble()
    r = base.select("fire_relative_time")
    return ee.Image.cat([
        r.toFloat(),
        base.select("fire_cluster_id").toInt32(),
        base.select("fire_time_start"),
        r.gte(0).And(r.lte(0.1)).rename("fire_origin_zone").toUint8(),
        r.eq(0).rename("fire_origin_point").toUint8(),
    ]).set({"year": year, "month": month, "system:index": ym(year, month), "system:time_start": base_date.millis()})


def months_to_build(cfg):
    """Months of the chosen period (from 2019 on)."""
    return [mm for mm in gee.months_to_redo(cfg) if mm[0] >= 2019]


def sources_time(cfg, year, month, rasters):
    """Newest update among the inputs of a month's product: the burned-area image and the trajectory rasters it can use."""
    times = [gee.asset_time(f"{cfg.burned_asset_col}/brazil-{year}-{month}")]
    for offset in cfg.search_order:
        y, m = shift_month(year, month, offset)
        if ym(y, m) in rasters:
            times.append(gee.asset_time(f"{cfg.gee_raster_collection}/{ym(y, m)}"))
    times = [t for t in times if t is not None]
    return max(times) if times else None


def run(cfg, wait=True):
    rasters = gee.list_children(cfg.gee_raster_collection)
    months = months_to_build(cfg)
    print(f"📅 Months to consolidate: {', '.join(ym(*m) for m in months)}")
    tasks = {}
    for i, (y, m) in enumerate(months, 1):
        gee.progress(f"{y}-{m:02d} · enviando exportação", i, len(months))
        name = ym(y, m)
        target = f"{cfg.gee_product_collection}/{name}"
        if not gee.asset_exists(f"{cfg.burned_asset_col}/brazil-{y}-{m}"):
            print(f"{gee.YELLOW}⏭️ {name}: burned area not published yet. Skipping.{gee.RESET}")
            continue
        if name not in rasters:
            print(f"{gee.YELLOW}⏭️ {name}: no trajectory raster yet (run steps 3 and 3.1 first). Skipping.{gee.RESET}")
            continue
        try:
            done = gee.asset_time(target)
            if gee.up_to_date(done, sources_time(cfg, y, m, rasters)):
                print(f"⏭️ {name}: product already up to date (newer than its trajectory rasters).")
                continue
            if done is not None:
                ee.data.deleteAsset(target)
                print(f"♻️ {name}: old image deleted (a trajectory raster is newer)")
            task = ee.batch.Export.image.toAsset(
                image=consolidate_month(cfg, y, m, rasters), description=f"fire_origin_{cfg.version}_{name}",
                assetId=target, scale=30, region=cfg.region(), maxPixels=1e13, pyramidingPolicy=PYRAMIDING)
            task.start()
            tasks[name] = task.id
            print(f"🚀 {name}: task {task.id}")
        except Exception as e:
            print(f"❌ Error exporting {name}: {e}")
            gee.problem(name)
    if wait and tasks:
        failed = gee.wait_tasks(tasks, cfg.poll_seconds)
        print(f"\n{gee.RED}⚠️ Failed: {', '.join(failed)}{gee.RESET}" if failed else f"\n{gee.GREEN}✅ Step 4 done: {len(tasks)} months exported.{gee.RESET}")
    return tasks
