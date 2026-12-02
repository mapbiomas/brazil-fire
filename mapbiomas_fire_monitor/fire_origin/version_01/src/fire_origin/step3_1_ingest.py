"""Step 3.1: ingest the GeoTIFFs as images of the trajectory collection in GEE (waits for the ingestion)."""
import time
from datetime import datetime, timezone

import ee
import rasterio

from . import gee
from .months import ym

GEE_BANDS = ["R_lapsetime", "system_time_start", "CLUSTER_ID"]


def run(cfg, wait=True):
    fs, changed, tasks = gee.gcs(), gee.read_changed_months(cfg), {}
    print(f"📁 Destination collection: {cfg.gee_raster_collection}")
    todo = gee.months_to_redo(cfg)
    for i, (y, m) in enumerate(todo, 1):
        gee.progress(f"{y}-{m:02d} · subindo imagem", i, len(todo))
        name, asset_name = f"trajectory_{ym(y, m)}", ym(y, m)
        tif, asset = f"{cfg.gcs_raster}/{name}.tif", f"{cfg.gee_raster_collection}/{asset_name}"
        if not fs.exists(tif.replace("gs://", "")):
            print(f"⚠️ GeoTIFF not found: {name}.tif")
            continue
        try:
            with rasterio.open(tif) as src:
                bands = src.count
            if bands != len(GEE_BANDS):
                print(f"⚠️ {name}: expected {len(GEE_BANDS)} bands, found {bands}. Skipping.")
                continue
            if gee.asset_exists(asset):
                if (y, m) not in changed or gee.up_to_date(gee.asset_time(asset), gee.gcs_time(fs, tif)):
                    print(f"⏭️ {asset_name}: already in GEE and up to date.")
                    continue
                ee.data.deleteAsset(asset)
                print(f"♻️ {asset_name}: old image deleted (month changed by step 2)")
            manifest = {
                "name": gee.full_asset_name(asset),
                "tilesets": [{"id": "tileset_1", "sources": [{"uris": [tif]}]}],
                "bands": [{"id": b, "tileset_id": "tileset_1", "tileset_band_index": i} for i, b in enumerate(GEE_BANDS)],
                "start_time": datetime(y, m, 1, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z"),
                "properties": {"year": y, "month": m, "total_bands": bands},
            }
            task_id = ee.data.newTaskId()[0]
            ee.data.startIngestion(task_id, manifest)
            tasks[asset_name] = task_id
            print(f"🚀 {name} ({bands} bands) ➔ {asset_name} | task {task_id}")
            time.sleep(0.5)
        except Exception as e:
            print(f"❌ Error sending {name}: {e}")
            gee.problem(name)
    if wait and tasks:
        failed = gee.wait_tasks(tasks, cfg.poll_seconds)
        print(f"\n{gee.RED}⚠️ Failed: {', '.join(failed)}. Check before step 4.{gee.RESET}" if failed
              else f"\n{gee.GREEN}✅ Step 3.1 done. You can go on to step 4.{gee.RESET}")
    elif not tasks:
        print(f"\n{gee.YELLOW}ℹ️ Nothing to ingest.{gee.RESET}")
    return tasks
