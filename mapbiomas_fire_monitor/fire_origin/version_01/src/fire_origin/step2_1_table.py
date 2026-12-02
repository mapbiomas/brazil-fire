"""Step 2.1: ingest the clustered CSVs as tables in GEE (hotspots grouped into events, for queries in GEE)."""
import time

import ee

from . import gee
from .months import ym


def run(cfg, wait=True):
    fs, changed, tasks = gee.gcs(), gee.read_changed_months(cfg), {}
    print(f"📁 Destination: {cfg.gee_events_folder}")
    for y, m in gee.months_to_redo(cfg):
        name = f"events_{ym(y, m)}"
        csv, asset = f"{cfg.gcs_events}/{name}.csv", f"{cfg.gee_events_folder}/{name}"
        if not fs.exists(csv):
            print(f"⚠️ CSV not found: {name}")
            continue
        if gee.asset_exists(asset):
            if (y, m) not in changed:
                print(f"⏭️ {name}: already in GEE and unchanged.")
                continue
            ee.data.deleteAsset(asset)
            print(f"♻️ {name}: old table deleted (month changed by step 2)")
        manifest = {"name": asset, "sources": [{"uris": [csv], "crs": "EPSG:4326"}]}
        tasks[name] = ee.data.startTableIngestion(None, manifest)["id"]
        print(f"🚀 {name} | task {tasks[name]}")
        time.sleep(0.5)
    if wait and tasks:
        failed = gee.wait_tasks(tasks, cfg.poll_seconds)
        print(f"\n{gee.RED}⚠️ Failed: {', '.join(failed)}{gee.RESET}" if failed else f"\n{gee.GREEN}✅ Step 2.1 done.{gee.RESET}")
    elif not tasks:
        print(f"\n{gee.YELLOW}ℹ️ Nothing to ingest.{gee.RESET}")
    return tasks
