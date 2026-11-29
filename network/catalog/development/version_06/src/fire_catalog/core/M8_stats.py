"""M8 statistics from Colab: burned and observed area by region, period, stage and LULC class.

Same calculation as ``src/gee/M8_statistics.js``: for each filtered image
(``FILTERED/{proposal}/ftNN/{period}``) a pixel is "observed" where the image has data and
"burned" where band 0 > 0; areas in hectares are summed by region and by the LULC class
of that year, rounded to 0.1 ha. Only rows with burned area > 0 are kept.

Differences from the script, on purpose:
- parameters come from the campaign file (LULC asset in ``filters``, regions, scale);
- the table can be read straight into the notebook (``to_dataframe``) and summarised by
  stage (``stage_summary``), so comparing ft00 -> ft03 no longer needs Data Studio;
- the CSV goes to GCS by default, next to the catalog (``.../LIBRARY_STATISTICS/``).
"""
import re

try:
    import ee
except ImportError:
    ee = None

from M7_filters import (STAGES, export_scale, filtered_root, latest_lulc_year, lulc_band_name,
                        period_year, stage_collection)

COLUMNS = [
    "period", "year", "month", "country", "collection", "stage", "campaign", "periodicity", "region_name",
    "lulc_id", "lulc_nivel_0", "lulc_nivel_1", "lulc_nivel_2", "area_burned_ha",
]

# MapBiomas LULC legend in three levels (labels as in the M8 script; Spanish, as the Peru legend).
_NATURAL = [3, 4, 5, 6, 11, 51, 82, 12, 13, 66, 70, 23, 92, 52, 61, 68, 33, 34]
_ANTHROPIC = [21, 9, 35, 40, 15, 24, 30, 25, 31]
LULC_LEVEL_0 = {**{c: "Natural" for c in _NATURAL}, **{c: "Antrópico" for c in _ANTHROPIC}, 27: "No Observado"}
LULC_LEVEL_1 = {
    **{c: "Formación boscosa" for c in (3, 4, 5, 6)},
    **{c: "Formación Natural No Boscosa" for c in (11, 51, 82, 12, 13, 66, 70)},
    **{c: "Área Agropecuaria" for c in (21, 9, 35, 40, 15)},
    **{c: "Área Sin Vegetación" for c in (24, 30, 23, 92, 52, 61, 68, 25)},
    **{c: "Cuerpo de Agua" for c in (33, 31, 34)},
    27: "No Observado",
}
LULC_LEVEL_2 = {
    3: "Bosque", 4: "Bosque Seco", 5: "Manglar", 6: "Bosque Inundable",
    11: "Formación Herbácea Inundable", 51: "Herbazal Inundable Tierras Bajas", 82: "Herbazal Inundable Altoandino",
    12: "Formación Herbácea", 13: "Formaciones Arbustivas y Otras", 66: "Matorral y Otros Arbustales",
    70: "Loma Costera (beta)", 21: "Mosaico Agropecuario", 9: "Plantación Forestal", 35: "Palma Aceitera",
    40: "Arroz (beta)", 15: "Pasto (beta)", 24: "Infraestructura Urbana", 30: "Minería", 23: "Playa",
    92: "Superficie Rocosa", 52: "Superficie Salina Costera", 61: "Superficie de Salar",
    68: "Otra Área Natural Sin Veg.", 25: "Otra Área Antrópica Sin Veg.", 33: "Río, Lago u Océano",
    31: "Acuicultura", 34: "Glaciar", 27: "No Observado",
}
LULC_LEVELS = (LULC_LEVEL_0, LULC_LEVEL_1, LULC_LEVEL_2)


def _ee_dict(mapping):
    return ee.Dictionary({str(k): v for k, v in mapping.items()})


def territory_raster(regions, region_property):
    """Raster with region ids 1..n (sorted region names) and the list of names."""
    names = ee.List(regions.aggregate_array(region_property).distinct().sort())
    ids = ee.Dictionary.fromLists(names, ee.List.sequence(1, names.size()))
    with_id = regions.map(lambda f: f.set("territory_id", ids.get(f.get(region_property))))
    return ee.Image(0).paint(with_id, "territory_id").rename("territory"), names


def area_rows(stage_image, territory, lulc_year, geometry, scale):
    """FeatureCollection of (territory_id, lulc_id, area_obs_ha, area_burned_ha, lulc levels)."""
    observed = stage_image.mask().reduce(ee.Reducer.max())
    burned = stage_image.select(0).gt(0)
    fire_status = ee.Image(0).where(observed, 1).where(burned, 2)
    composite = lulc_year.select(0).multiply(100).add(fire_status).rename("class")
    reducer = ee.Reducer.sum().group(1, "class").group(1, "territory")
    reduction = (ee.Image.pixelArea().divide(10000)
                 .addBands(territory).addBands(composite)
                 .reduceRegion(reducer=reducer, geometry=geometry, scale=scale, maxPixels=1e12, tileScale=4))
    levels = [_ee_dict(level) for level in LULC_LEVELS]

    def per_territory(terr):
        terr = ee.Dictionary(terr)
        territory_id = terr.getNumber("territory")

        def per_class(cls):
            cls = ee.Dictionary(cls)
            value = cls.getNumber("class")
            lulc_id = value.divide(100).int()
            status = value.mod(100).int()
            area = ee.Number(cls.get("sum")).multiply(10).round().divide(10)
            key = lulc_id.format()
            return ee.Feature(None, {
                "territory_id": territory_id, "lulc_id": lulc_id,
                "area_obs_ha": status.gte(1).multiply(area), "area_burned_ha": status.eq(2).multiply(area),
                "lulc_nivel_0": levels[0].get(key, "Desconocido"),
                "lulc_nivel_1": levels[1].get(key, "Desconocido"),
                "lulc_nivel_2": levels[2].get(key, "Desconocido"),
            })
        return ee.List(terr.get("groups")).map(per_class)

    return ee.FeatureCollection(ee.List(reduction.get("groups")).map(per_territory).flatten())


def _children(path, kind):
    try:
        assets = ee.data.listAssets({"parent": path}).get("assets", [])
    except Exception:
        return []
    return sorted(a.get("id", a.get("name", "")).split("/")[-1] for a in assets if a.get("type") == kind)


def discover(campaign, proposal, stages=None):
    """{period: [stages]} available for a proposal (only ftNN image collections)."""
    found = {}
    for stage in _children(f"{filtered_root(campaign)}/{proposal}", "IMAGE_COLLECTION"):
        if not re.fullmatch(r"ft\d\d", stage) or (stages and stage not in stages):
            continue
        for period in _children(stage_collection(campaign, proposal, stage), "IMAGE"):
            found.setdefault(period, []).append(stage)
    return dict(sorted(found.items()))


def proposals(campaign):
    return _children(filtered_root(campaign), "FOLDER")


def build_table(campaign, proposal, stages=None, periods=None, lulc_image=None, regions=None):
    """FeatureCollection with one row per region x LULC class x stage x period (burned > 0)."""
    filters = campaign.filters
    lulc_image = lulc_image if lulc_image is not None else ee.Image(filters["lulc_asset"])
    bands = lulc_image.bandNames().getInfo()
    last = filters.get("lulc_last_year") or latest_lulc_year(bands)
    first = min(int(b.split("_")[1]) for b in bands if re.fullmatch(r"classification_\d{4}", b))
    regions = regions if regions is not None else ee.FeatureCollection(campaign.asset_regions)
    territory, names = territory_raster(regions, campaign.region_property)
    geometry, scale = regions.geometry().bounds(), export_scale(campaign)

    tables, skipped = [], []
    for period, period_stages in discover(campaign, proposal, stages).items():
        if periods and period not in periods:
            continue
        year = period_year(period)
        if year < first:
            skipped.append(period)
            continue
        lulc_year = lulc_image.select(lulc_band_name(year, last))
        year_str, _, month = period.partition("_")
        for stage in period_stages:
            image = ee.Image(f"{stage_collection(campaign, proposal, stage)}/{period}")
            rows = area_rows(image, territory, lulc_year, geometry, scale)
            tables.append(rows.map(lambda f, s=stage, p=period, y=year_str, m=month: f.set({
                "period": p, "year": y, "month": m, "country": campaign.country, "collection": proposal,
                "stage": s, "campaign": campaign.campaign, "periodicity": "monthly" if m else "annual",
                "region_name": names.get(ee.Number(f.get("territory_id")).subtract(1)),
            })))
    table = ee.FeatureCollection(tables).flatten().filter(ee.Filter.gt("area_burned_ha", 0))
    return table, skipped


def csv_prefix(campaign, proposal):
    return f"{campaign.gcs_root}/{campaign.campaign}/LIBRARY_STATISTICS/m8_stats_{campaign.country}_{campaign.campaign}_{proposal}"


def export_table(campaign, proposal, table, bucket="mapbiomas-fire", target="GCS", drive_folder="MAPBIOMAS_FIRE_STATISTICS"):
    """Start the CSV export (GCS, DRIVE or BOTH). Returns the started tasks."""
    flag = re.sub(r"[^a-zA-Z0-9_]", "_", f"M8_{campaign.country}_{campaign.campaign}_{proposal}")[:60]
    tasks = []
    if target in ("GCS", "BOTH"):
        tasks.append(ee.batch.Export.table.toCloudStorage(
            collection=table, description=f"{flag}_GCS"[:80], bucket=bucket,
            fileNamePrefix=csv_prefix(campaign, proposal), fileFormat="CSV", selectors=COLUMNS))
    if target in ("DRIVE", "BOTH"):
        tasks.append(ee.batch.Export.table.toDrive(
            collection=table, description=f"{flag}_DRIVE"[:80], folder=drive_folder,
            fileNamePrefix=csv_prefix(campaign, proposal).split("/")[-1], fileFormat="CSV", selectors=COLUMNS))
    for task in tasks:
        task.start()
    return tasks


def to_dataframe(rows):
    """List of feature dicts (from getInfo or a CSV) -> pandas DataFrame with the M8 columns."""
    import pandas as pd
    records = [r.get("properties", r) for r in rows]
    frame = pd.DataFrame.from_records(records)
    for col in COLUMNS:
        if col not in frame:
            frame[col] = None
    return frame[COLUMNS]


def read_csv(campaign, proposal, bucket="mapbiomas-fire"):
    """Read the exported CSV from GCS into a DataFrame (needs gcsfs, already a dependency)."""
    import pandas as pd
    return pd.read_csv(f"gs://{bucket}/{csv_prefix(campaign, proposal)}.csv")


def stage_summary(frame, by=("period",)):
    """Burned area (ha) per stage side by side, plus how much each filter removed from ft00."""
    table = frame.pivot_table(index=list(by), columns="stage", values="area_burned_ha", aggfunc="sum", fill_value=0)
    stages = [s for s in STAGES if s in table.columns] + [s for s in table.columns if s not in STAGES]
    table = table[stages]
    if "ft00" in table.columns:
        for stage in stages[1:]:
            table[f"{stage}_vs_ft00_%"] = (100 * (table[stage] - table["ft00"]) / table["ft00"].where(table["ft00"] > 0)).round(1)
    return table.round(1)
