"""Step 1: export the monthly hotspots (South America, all satellites) from GEE to CSV in the bucket."""
import time

import ee

from . import gee
from .months import ym

SELECTORS = ["foco_id", "datahora", "latitude", "longitude", "satelite", "pais", "estado", "municipio",
             "bioma", "diasemchuva", "precipitacao", "riscofogo", "frp"]


def standardize(feature, id_prefix):
    """Longitude/latitude from the geometry, date in 'datahora' and a unique 'foco_id'."""
    coords, names = feature.geometry().coordinates(), feature.propertyNames()
    date = ee.Algorithms.If(names.contains("datahora"), feature.get("datahora"),
                            ee.Algorithms.If(names.contains("data_hora_gmt"), feature.get("data_hora_gmt"),
                                             feature.get("data_hora")))
    return feature.set({"foco_id": ee.String(id_prefix).cat(feature.id()), "longitude": coords.get(0),
                        "latitude": coords.get(1), "datahora": date})


def run(cfg, wait=True):
    fs, tasks = gee.gcs(), {}
    for i, (y, m) in enumerate(cfg.months(), 1):
        gee.progress(f"{y}-{m:02d} · enviando tarefa", i, len(cfg.months()))
        asset = f"{cfg.gee_hotspots_asset}/focus_{y}-{m:02d}"
        prefix = f"monitor/fire_origin/{cfg.version}/01_hotspots/hotspots_{ym(y, m)}"
        if not gee.asset_exists(asset):
            print(f"{gee.YELLOW}⚠️ Asset not found: {asset}. Skipping {y}-{m:02d}.{gee.RESET}")
            continue
        if not cfg.overwrite_step1 and fs.exists(f"{cfg.bucket}/{prefix}.csv"):
            print(f"{gee.YELLOW}⏭️ CSV already exists, skipping {y}-{m:02d}{gee.RESET}")
            continue
        id_prefix = f"{ym(y, m)}_"
        fc = ee.FeatureCollection(asset).map(lambda f, p=id_prefix: standardize(f, p))
        task = ee.batch.Export.table.toCloudStorage(
            collection=fc, description=f"export_hotspots_{cfg.version}_{ym(y, m)}", bucket=cfg.bucket,
            fileNamePrefix=prefix, fileFormat="CSV", selectors=SELECTORS)
        task.start()
        tasks[f"{y}-{m:02d}"] = task.id
        print(f"🚀 Task {y}-{m:02d} sent → gs://{cfg.bucket}/{prefix}.csv")
        time.sleep(0.5)
    if wait and tasks:
        print(f"\n⏳ Waiting for {len(tasks)} task(s)...")
        failed = gee.wait_tasks(tasks, cfg.poll_seconds)
        print(f"\n{gee.RED}⚠️ Failed: {', '.join(failed)}{gee.RESET}" if failed else f"\n{gee.GREEN}✅ Step 1 done.{gee.RESET}")
    elif not tasks:
        print(f"\n{gee.YELLOW}ℹ️ Nothing to export.{gee.RESET}")
    return tasks
