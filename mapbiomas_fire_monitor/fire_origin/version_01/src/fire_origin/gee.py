"""Small helpers shared by the steps: Earth Engine assets and tasks, GCS access, list of changed months."""
import json
import re
import time
from datetime import datetime, timezone

import ee
import gcsfs

GREEN, YELLOW, RED, BLUE, RESET = "\033[1;32m", "\033[1;33m", "\033[1;31m", "\033[1;34m", "\033[0m"


PROGRESS = None   # set by the interface: function(text, i, n) that shows what is running
PROBLEMS = []     # names of the months/tasks that failed in the current run


def progress(text, i=None, n=None):
    """Tell the interface what is running now (item i of n). Does nothing outside the interface."""
    if PROGRESS:
        PROGRESS(text, i, n)


def problem(name):
    PROBLEMS.append(name)


def gcs():
    """GCS file system with the Colab credentials."""
    return gcsfs.GCSFileSystem(token="google_default")


def full_asset_name(path):
    """Full name required by ingestion manifests: legacy paths such as 'projects/mapbiomas-workspace/...' need the
    'projects/earthengine-legacy/assets/' prefix; names of cloud projects ('projects/<id>/assets/...') are kept."""
    parts = path.split("/")
    if len(parts) > 3 and parts[0] == "projects" and parts[2] == "assets":
        return path
    return f"projects/earthengine-legacy/assets/{path}"


def _parse_time(t):
    """UTC datetime from a datetime or an ISO text such as '2026-12-02T18:00:00.123456789Z'."""
    if t is None:
        return None
    if isinstance(t, str):
        t = datetime.fromisoformat(re.sub(r"\.\d+", "", t).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def gcs_time(fs, path):
    """When a bucket file was last written (UTC), or None."""
    try:
        info = fs.info(path)
    except FileNotFoundError:
        return None
    return _parse_time(info.get("updated") or info.get("mtime"))


def asset_time(path):
    """When a GEE asset was last updated (UTC), or None if it does not exist."""
    try:
        return _parse_time(ee.data.getAsset(path).get("updateTime"))
    except ee.EEException:
        return None


def up_to_date(out_time, src_time):
    """True when the output was written after its source: a rerun can skip it (e.g. after a lost connection)."""
    return out_time is not None and src_time is not None and out_time >= src_time


def asset_exists(path):
    try:
        ee.data.getAsset(path)
        return True
    except ee.EEException:
        return False


def list_children(parent):
    """Names (last path part) of the assets inside a folder or collection."""
    return {a["name"].split("/")[-1] for a in ee.data.listAssets({"parent": parent}).get("assets", [])}


def latest_hotspot_month(cfg):
    """Last month that has a hotspot asset in GEE (names like focus_2026-11); falls back to cfg.last_month."""
    months = []
    for name in list_children(cfg.gee_hotspots_asset):
        if name.startswith("focus_"):
            try:
                y, m = name[len("focus_"):].split("-")
                months.append((int(y), int(m)))
            except ValueError:
                pass
    return max(months) if months else tuple(cfg.last_month)


def wait_tasks(tasks, poll_seconds=120):
    """Wait for GEE tasks ({name: task id}); returns the names that failed."""
    pending, failed = dict(tasks), []
    while pending:
        done = len(tasks) - len(pending)
        progress(f"aguardando o Earth Engine ({done} de {len(tasks)} tarefas prontas; consulta a cada {max(poll_seconds // 60, 1)} min)", done + 1, len(tasks))
        time.sleep(poll_seconds)
        status = {s["id"]: s for s in ee.data.getTaskStatus(list(pending.values()))}
        for name, tid in list(pending.items()):
            st = status.get(tid, {})
            if st.get("state") in ("COMPLETED", "SUCCEEDED"):
                print(f"{GREEN}✅ {name}: done{RESET}")
                del pending[name]
            elif st.get("state") in ("FAILED", "CANCELLED", "CANCELED"):
                print(f"{RED}❌ {name}: {st.get('state')} – {st.get('error_message', '')}{RESET}")
                failed.append(name)
                problem(name)
                del pending[name]
        if pending:
            print(f"   … running: {', '.join(pending)}")
    return failed


def prepare_gee(cfg):
    """Create the version folder and the output collections in GEE if they do not exist yet."""
    for path, kind in ((cfg.gee_root, "FOLDER"), (cfg.gee_events_folder, "FOLDER"),
                       (cfg.gee_raster_collection, "IMAGE_COLLECTION"), (cfg.gee_product_collection, "IMAGE_COLLECTION")):
        if not asset_exists(path):
            ee.data.createAsset({"type": kind}, path)
            print(f"🆕 Created ({kind}): {path}")
    move_legacy_assets(cfg)


def move_legacy_assets(cfg):
    """One-time move of the images/tables created under the old folder names (events, trajectory_raster,
    fire_origin, fire_trajectory_and_origin) into the new ones. Moving keeps the data, so only what is still pending gets reprocessed.
    Order: tables, rasters, then products, so each product stays newer than the rasters it uses."""
    old = [(f"{cfg.gee_root}/events", cfg.gee_events_folder),
           (f"{cfg.gee_root}/trajectory_raster", cfg.gee_raster_collection),
           (f"{cfg.gee_root}/fire_origin", cfg.gee_product_collection),
           (f"{cfg.gee_root}/fire_trajectory_and_origin", cfg.gee_product_collection)]
    for src, dst in old:
        if not asset_exists(src):
            continue
        have = list_children(dst)
        for name in sorted(list_children(src)):
            if name in have:
                continue
            ee.data.renameAsset(f"{src}/{name}", f"{dst}/{name}")
            print(f"📦 Moved {name}: {src.split('/')[-1]} → {dst.split('/')[-1]}")


def read_changed_months(cfg):
    """Months written or changed by the last run of step 2 (_changed_months.json)."""
    fs = gcs()
    if not fs.exists(cfg.gcs_changed_months):
        return set()
    with fs.open(cfg.gcs_changed_months, "r") as f:
        return {tuple(m) for m in json.load(f)}


def write_changed_months(cfg, months):
    with gcs().open(cfg.gcs_changed_months, "w") as f:
        json.dump([list(m) for m in sorted(months)], f)


def months_to_redo(cfg):
    """Months of the chosen period. Each step then skips a month whose output is newer than its source, so the
    months changed by step 2 are redone when their period is run (the changed-months list is only shown in the status)."""
    return list(cfg.months())
