"""M7 post-processing filters (ft01, ft02, ft03) run from Colab.

Same Earth Engine operations as the Code Editor scripts in ``src/gee``:

- ft01 ``M7_01_probability_filter.js``: keep pixels with probability >= max(1, pct x 10).
- ft02 ``M7_02_lulc_filters.js``: mask LULC classes (global or per region), then
  remove patches of ``min_connected_pixels`` pixels or fewer.
- ft03 ``M7_03_temporal_filter.js``: remove pixels already burned in the previous
  ``months_to_look_back`` months (monthly) or ``years_to_look_back`` years (yearly).

Every parameter comes from ``campaign.filters`` (see ``M_campaigns.DEFAULT_FILTERS``).
Collections live in ``{gee_root}/{campaign}/LIBRARY_CLASSIFICATIONS/FILTERED/{proposal}/ftNN``
and each image is named by its period (``2025`` or ``2025_06``), as in the scripts.

The functions that build images take ``ee`` objects and return ``ee`` objects, so they
can be previewed on a map before anything is exported. ``plan_stage`` lists what would
be exported; ``export_stage`` starts the tasks with the user's own Earth Engine account
(MapBiomas Super Accounts is not used by the catalog while it cannot export to GCS).
"""
import math
import re

try:
    import ee
except ImportError:  # the pure helpers below work without Earth Engine
    ee = None

STAGES = ("ft00", "ft01", "ft02", "ft03")
NEXT_STAGE = {"ft01": "ft00", "ft02": "ft01", "ft03": "ft02"}  # output -> input
CONNECTED_MAX_SIZE = 100


# --------------------------------------------------------------------------- periods

def is_yearly(period):
    """'2025' is yearly, '2025_06' is monthly."""
    return "_" not in str(period)


def period_year(period):
    return int(str(period).split("_")[0])


def period_bounds(period):
    """(start, end) as (year, month) tuples; end is exclusive."""
    parts = str(period).split("_")
    year = int(parts[0])
    if len(parts) == 1:
        return (year, 1), (year + 1, 1)
    month = int(parts[1])
    return (year, month), ((year + 1, 1) if month == 12 else (year, month + 1))


def set_time(image, period):
    (y0, m0), (y1, m1) = period_bounds(period)
    return image.set({
        "system:time_start": ee.Date.fromYMD(y0, m0, 1).millis(),
        "system:time_end": ee.Date.fromYMD(y1, m1, 1).millis(),
    })


# --------------------------------------------------------------------------- paths

def filtered_root(campaign):
    return f"{campaign.gee_root}/{campaign.campaign}/LIBRARY_CLASSIFICATIONS/FILTERED"


def stage_collection(campaign, proposal, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    return f"{filtered_root(campaign)}/{proposal}/{stage}"


def export_scale(campaign):
    """10 m for Sentinel-2 campaigns, 30 m for Landsat (same as the scripts)."""
    return 10 if any("sentinel" in s.lower() for s in campaign.sensors) else 30


def task_description(campaign, proposal, stage, period):
    """Same task name as the scripts: M7_ftNN_COUNTRY_CAMPAIGN_proposal_period_TAG (<= 80 chars)."""
    tag = "ANNUAL" if is_yearly(period) else "MONTHLY"
    raw = f"M7_{stage}_{campaign.country.upper()}_{campaign.campaign}_{proposal}_{period}_{tag}"
    return re.sub(r"[^a-zA-Z0-9_]", "_", raw)[:80]


# --------------------------------------------------------------------------- ft01

def threshold_value(pct):
    """Threshold in % -> value of the int16 probability band (0-1000). 0 % keeps probability >= 1."""
    return max(1, int(math.floor(float(pct) * 10 + 0.5)))  # Math.round in the JS script


def probability(image, pct):
    """ft01: keep only pixels with probability >= threshold, in both bands. Values are not binarized."""
    value = threshold_value(pct)
    out = image.updateMask(image.select(0).gte(value))
    return out.copyProperties(image).set({
        "filter_stage": "ft01", "prob_threshold_pct": pct, "prob_threshold_value": value,
    })


# --------------------------------------------------------------------------- ft02

def lulc_band_name(year, last_year):
    """Years after the last LULC year reuse the last one (the scripts copy that band forward)."""
    return f"classification_{min(int(year), int(last_year))}"


def latest_lulc_year(band_names):
    years = [int(m.group(1)) for b in band_names for m in [re.match(r"classification_(\d{4})$", b)] if m]
    if not years:
        raise ValueError("The LULC asset has no classification_YYYY band")
    return max(years)


def lulc_mask(lulc_year_image, classes, classes_by_region=None, regions=None, region_property=None):
    """1 where the pixel is a masked LULC class (per region when classes_by_region is set)."""
    if classes_by_region:
        combined = ee.Image(0)
        for region_id, region_classes in classes_by_region.items():
            key = int(region_id) if re.fullmatch(r"\d+", str(region_id)) else region_id
            region_raster = ee.Image(0).paint(regions.filter(ee.Filter.eq(region_property, key)), 1)
            region_mask = lulc_year_image.eq(list(region_classes)).reduce(ee.Reducer.sum()).gte(1)
            combined = combined.max(region_mask.multiply(region_raster))
        return combined
    return lulc_year_image.eq(list(classes)).reduce(ee.Reducer.sum()).gte(1)


def isolated(image, min_connected_pixels):
    """Remove patches of min_connected_pixels pixels or fewer (4-connected, as in the script)."""
    connections = image.select(0).gt(0).connectedPixelCount(maxSize=CONNECTED_MAX_SIZE, eightConnected=False)
    return image.where(connections.lte(int(min_connected_pixels)), 0).selfMask()


def lulc(image, lulc_year_image, filters, regions=None, region_property=None):
    """ft02: LULC mask, then isolated pixels. Returns (filtered image, combined LULC mask)."""
    mask = lulc_mask(lulc_year_image, filters["lulc_classes_to_mask"],
                     filters.get("lulc_classes_by_region"), regions, region_property)
    masked = image.updateMask(mask.neq(1))
    out = isolated(masked, filters["min_connected_pixels"])
    return out.copyProperties(image).set("filter_stage", "ft02"), mask


# --------------------------------------------------------------------------- ft03

def look_back(period, filters):
    """(amount, unit) of the temporal memory for this period."""
    if is_yearly(period):
        return int(filters["years_to_look_back"]), "year"
    return int(filters["months_to_look_back"]), "month"


def temporal(image, input_collection, period, filters):
    """ft03: drop pixels that were already burned in the previous periods of the same stage."""
    amount, unit = look_back(period, filters)
    current = ee.Date(image.get("system:time_start"))
    past = (input_collection
            .filter(ee.Filter.gte("system:time_start", current.advance(-amount, unit).millis()))
            .filter(ee.Filter.lt("system:time_start", current.millis())))
    past_mask = ee.Image(ee.Algorithms.If(
        past.size().gt(0),
        past.map(lambda img: img.select(0).unmask(0).gt(0)).reduce(ee.Reducer.max()),
        ee.Image(0)))
    out = ee.Image(ee.Algorithms.If(past.size().gt(0), image.updateMask(past_mask.neq(1)).selfMask(), image))
    return out.copyProperties(image).set("filter_stage", "ft03")


def with_period_time(collection):
    """Set system:time_start/end on every image from its system:index (2025 or 2025_06)."""
    def _set(img):
        parts = ee.String(img.get("system:index")).split("_")
        has_month = parts.size().gt(1)
        year = ee.Number.parse(parts.get(0))
        month = ee.Number(ee.Algorithms.If(has_month, ee.Number.parse(parts.get(1)), 1))
        start = ee.Date.fromYMD(year, month, 1)
        end = ee.Date(ee.Algorithms.If(has_month, start.advance(1, "month"), start.advance(1, "year")))
        return img.set({"system:time_start": start.millis(), "system:time_end": end.millis()})
    return collection.map(_set)


# --------------------------------------------------------------------------- stages

def build(stage, campaign, proposal, period, *, lulc_image=None, lulc_last_year=None, regions=None,
          input_collection=None, pct=None):
    """Output image of one stage and period, built from the previous stage's image."""
    filters = campaign.filters
    source_path = f"{stage_collection(campaign, proposal, NEXT_STAGE[stage])}/{period}"
    source = set_time(ee.Image(source_path), period)
    if stage == "ft01":
        out = probability(source, filters["prob_threshold_pct"] if pct is None else pct)
    elif stage == "ft02":
        lulc_image = lulc_image if lulc_image is not None else ee.Image(filters["lulc_asset"])
        last = lulc_last_year or filters.get("lulc_last_year") or latest_lulc_year(lulc_image.bandNames().getInfo())
        regions = regions if regions is not None else ee.FeatureCollection(campaign.asset_regions)
        out, _ = lulc(source, lulc_image.select(lulc_band_name(period_year(period), last)), filters,
                      regions, campaign.region_property)
    elif stage == "ft03":
        if input_collection is None:
            input_collection = with_period_time(ee.ImageCollection(stage_collection(campaign, proposal, "ft02")))
        out = temporal(source, input_collection, period, filters)
    else:
        raise ValueError(f"build() makes ft01-ft03, not {stage!r}")
    return set_time(out, period)


def _asset_ids(path):
    try:
        listing = ee.data.listAssets({"parent": path})
    except Exception:
        return []
    return [a.get("id") or a.get("name", "").replace("projects/earthengine-legacy/assets/", "")
            for a in listing.get("assets", [])]


def plan_stage(campaign, proposal, stage, periods=None):
    """Periods of the input stage that do not exist yet in the output stage.

    Returns a list of dicts {period, source, target, description}.
    """
    source_dir = stage_collection(campaign, proposal, NEXT_STAGE[stage])
    target_dir = stage_collection(campaign, proposal, stage)
    sources = {i.split("/")[-1] for i in _asset_ids(source_dir)}
    done = {i.split("/")[-1] for i in _asset_ids(target_dir)}
    wanted = sorted(sources if periods is None else sources & {str(p) for p in periods})
    return [{"period": p, "source": f"{source_dir}/{p}", "target": f"{target_dir}/{p}",
             "description": task_description(campaign, proposal, stage, p)}
            for p in wanted if p not in done]


def ensure_collection(path):
    """Create the missing folders and the final IMAGE_COLLECTION of an ftNN path."""
    parts = path.split("/")
    for i in range(5, len(parts) + 1):  # after projects/<p>/assets/<x>
        current = "/".join(parts[:i])
        try:
            ee.data.getAsset(current)
        except Exception:
            kind = "IMAGE_COLLECTION" if i == len(parts) and re.fullmatch(r"ft\d\d", parts[-1]) else "FOLDER"
            ee.data.createAsset({"type": kind}, current)


def export_stage(campaign, proposal, stage, periods=None, dry_run=False, **build_kwargs):
    """Start one export task per pending period. Returns the plan (with task ids when started)."""
    plan = plan_stage(campaign, proposal, stage, periods)
    if dry_run or not plan:
        return plan
    ensure_collection(stage_collection(campaign, proposal, stage))
    region = ee.FeatureCollection(campaign.asset_regions).geometry().bounds()
    if stage == "ft02" and "lulc_image" not in build_kwargs:
        build_kwargs["lulc_image"] = ee.Image(campaign.filters["lulc_asset"])
    for item in plan:
        image = build(stage, campaign, proposal, item["period"], **build_kwargs)
        task = ee.batch.Export.image.toAsset(
            image=ee.Image(image).toInt16(), description=item["description"], assetId=item["target"],
            pyramidingPolicy={".default": "mode"}, region=region, scale=export_scale(campaign), maxPixels=1e13)
        task.start()
        item["task_id"] = task.id
    return plan
