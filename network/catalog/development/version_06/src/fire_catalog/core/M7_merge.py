"""M7 ft00 from Colab: join the regional classifications into one national image per period.

Same rules as ``src/gee/M7_00_selection_merge.js``:

- regional images live in ``LIBRARY_CLASSIFICATIONS/REGIONAL/{model_id}/...``; an image
  belongs to a region when its name contains the region name, and to a period by the
  last ``YYYY`` (``_MM``) in its name;
- the national candidate starts at 0 and, region by region in alphabetical order (the last
  one wins in overlaps), takes probability (band 0) and dayOfYear (band 1) of the chosen
  model inside the region; pixels with probability 0 are masked;
- the export goes to ``FILTERED/{proposal}/ft00/{period}`` with ``region_models``
  (``region:model,...``) and the other provenance properties.

New in v06: the choice of model per region is a small JSON that M4 (comparison panel) or the
coordinator writes once per proposal, ``region_models.json`` next to the models in GCS, so
choosing the model and building ft00 are no longer two separate sessions in the Code Editor.
"""
import re

try:
    import ee
except ImportError:
    ee = None

from M7_filters import ensure_collection, export_scale, is_yearly, set_time, stage_collection, task_description


def regional_root(campaign):
    return f"{campaign.gee_root}/{campaign.campaign}/LIBRARY_CLASSIFICATIONS/REGIONAL"


def period_from_name(name):
    """Last YYYY (optionally followed by _MM) in an asset name, as in the script."""
    parts = name.split("_")
    for j in range(len(parts) - 1, -1, -1):
        if re.fullmatch(r"\d{4}", parts[j]):
            if j + 1 < len(parts) and re.fullmatch(r"\d{2}", parts[j + 1]):
                return f"{parts[j]}_{parts[j + 1]}"
            return parts[j]
    return None


def region_of(name, region_names):
    """First region name contained in the asset name (script order)."""
    return next((r for r in region_names if r in name), None)


def _list(path):
    try:
        return ee.data.listAssets({"parent": path}).get("assets", [])
    except Exception:
        return []


def available_models(campaign, period, region_names):
    """{region: [{model_id, asset_id}]} of the regional classifications for one period."""
    found = {}
    for col in _list(regional_root(campaign)):
        if col.get("type") != "IMAGE_COLLECTION":
            continue
        model_id = col["id"].split("/")[-1]
        for img in _list(col["id"]):
            if img.get("type", "IMAGE") != "IMAGE":
                continue
            name = img["id"].split("/")[-1]
            region = region_of(name, region_names)
            if region is None or period_from_name(name) != str(period):
                continue
            models = found.setdefault(region, [])
            if all(m["model_id"] != model_id for m in models):
                models.append({"model_id": model_id, "asset_id": img["id"]})
    return found


def regional_periods(campaign):
    """Sorted periods that have at least one regional classification (any model, any region)."""
    periods = set()
    for col in _list(regional_root(campaign)):
        if col.get("type") != "IMAGE_COLLECTION":
            continue
        for img in _list(col["id"]):
            period = period_from_name(img["id"].split("/")[-1])
            if period:
                periods.add(period)
    return sorted(periods)


def compose(choice, available, regions, region_property):
    """National candidate from {region: model_id}. Returns (image, 'region:model,...', regions used)."""
    prob = ee.Image(0).rename("probability")
    doy = ee.Image(0).rename("dayOfYear")
    used, pairs = [], []
    for region in sorted(choice):
        model_id = choice[region]
        model = next((m for m in available.get(region, []) if m["model_id"] == model_id), None)
        if not model_id or model is None:
            continue
        rmask = ee.Image(0).paint(regions.filter(ee.Filter.eq(region_property, region)), 1).eq(1)
        source = ee.Image(model["asset_id"])
        prob = prob.where(rmask, source.select(0))
        doy = doy.where(rmask, source.select(1))
        used.append(region)
        pairs.append(f"{region}:{model_id}")
    return prob.addBands(doy).updateMask(prob.gt(0)), ",".join(pairs), used


def choice_path(campaign, proposal):
    """GCS path of the region -> model choice of a proposal."""
    from M0_auth_config import gcs_models_path
    return f"{gcs_models_path(campaign.campaign)}/region_models/{proposal}.json"


def load_choice(campaign, proposal):
    from M_gcs import exists, read_json
    path = choice_path(campaign, proposal)
    return read_json(path) if exists(path) else {}


def save_choice(campaign, proposal, choice):
    from M_gcs import write_json
    write_json(choice_path(campaign, proposal), {k: v for k, v in sorted(choice.items()) if v})


def export_period(campaign, proposal, period, choice, region_names=None, regions=None, dry_run=False):
    """Build ft00 for one period and start the export. Returns a dict describing what happened."""
    regions = regions if regions is not None else ee.FeatureCollection(campaign.asset_regions)
    if region_names is None:
        region_names = regions.aggregate_array(campaign.region_property).distinct().sort().getInfo()
    available = available_models(campaign, period, region_names)
    image, region_models, used = compose(choice, available, regions, campaign.region_property)
    missing = sorted(r for r in choice if r not in used)
    target = f"{stage_collection(campaign, proposal, 'ft00')}/{period}"
    out = {"period": period, "target": target, "region_models": region_models, "regions": used, "missing": missing,
           "description": task_description(campaign, proposal, "ft00", period)}
    if not used:
        out["status"] = "no_regions"
        return out
    try:
        ee.data.getAsset(target)
        out["status"] = "exists"
        return out
    except Exception:
        pass
    if dry_run:
        out["status"] = "planned"
        return out
    ensure_collection(stage_collection(campaign, proposal, "ft00"))
    image = set_time(image.set({
        "region_models": region_models, "country": campaign.country, "campaign": campaign.campaign,
        "proposal": proposal, "filter_stage": "ft00", "period": str(period),
        "periodicity": "yearly" if is_yearly(period) else "monthly",
    }), period)
    task = ee.batch.Export.image.toAsset(
        image=image.toInt16(), description=out["description"], assetId=target,
        pyramidingPolicy={".default": "mode"}, region=regions.geometry().bounds(),
        scale=export_scale(campaign), maxPixels=1e13)
    task.start()
    out.update(status="started", task_id=task.id)
    return out
