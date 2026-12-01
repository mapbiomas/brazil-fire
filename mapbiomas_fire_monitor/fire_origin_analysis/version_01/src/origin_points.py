"""Earth Engine side of the fire-origin analysis.

Turns one month of ``fire_monitor_trajetory_v1`` into a small table of
**origin points**: one row per fire origin patch (connected pixels of the same
``fire_cluster_id`` where ``fire_origin_point == 1``), with the land cover
(MapBiomas Collection 11, legend level 1.1), the land-tenure class (7 classes)
and the municipality at that point.

Everything else (state / municipality / month tables, 5 km fishnets,
comparison with previous years) is done in pandas by ``aggregate.py`` from
these tables, so the heavy part runs once per month in Earth Engine and the
rest can be redone in seconds.

Definitions
-----------
* fire = one ``fire_cluster_id`` (> 0) with at least one ``fire_origin_point``
  pixel in the month. When a fire has origin pixels in more than one patch,
  ``aggregate.py`` keeps the patch with most pixels.
* burned pixels without a trajectory (``fire_relative_propagation_lapestime ==
  2``, cluster 0) have no origin and are ignored.
"""

import ee

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
TRAJECTORY = 'projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_monitor_trajetory_v1'
LULC = 'projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_coverage_v3'
MUNICIPALITIES = 'projects/mapbiomas-workspace/AUXILIAR/municipios_2025'
MUNI_CODE_FIELD = 'CD_MUN'      # IBGE 7-digit code; first 2 digits = state code

# MapBiomas Collection 11 class -> legend level 1.1 code (see LULC_11_NAMES).
LULC_11_REMAP = {
    0: 0, 27: 0,
    1: 1, 3: 1, 5: 1, 6: 1, 7: 1,            # Formação Florestal
    4: 2, 49: 2,                             # Formação Savânica
    10: 3, 12: 3, 77: 3, 32: 3, 50: 3, 13: 3, 84: 3,  # Formação Campestre
    11: 4,                                   # Campo Alagado e Área Pantanosa
    15: 5,                                   # Pastagem
    18: 6, 19: 6, 39: 6, 20: 6, 40: 6, 62: 6, 41: 6,
    36: 6, 46: 6, 47: 6, 35: 6, 48: 6,       # Agricultura
    9: 7,                                    # Silvicultura
    21: 8,                                   # Mosaico de Usos
    14: 9,                                   # Agropecuária (não especificada)
    29: 10, 22: 10, 23: 10, 24: 10, 30: 10, 75: 10, 91: 10, 25: 10,
    26: 10, 33: 10, 31: 10,                  # Outros
}

LULC_11_NAMES = {
    0: 'Não observado', 1: 'Formação Florestal', 2: 'Formação Savânica',
    3: 'Formação Campestre', 4: 'Campo Alagado e Área Pantanosa', 5: 'Pastagem',
    6: 'Agricultura', 7: 'Silvicultura', 8: 'Mosaico de Usos',
    9: 'Agropecuária', 10: 'Outros',
}

TENURE_NAMES = {
    1: 'Assentamento', 2: 'Terra Indígena', 3: 'Unidade de Conservação',
    4: 'FPND', 5: 'Outras terras públicas', 6: 'Imóveis rurais', 7: 'Outros',
}

# Land tenure: still to be chosen (2026-12-01). Fill one of the two forms:
#   image: {'asset': '...', 'band': 'b1', 'remap': {source_value: 1..7}}
#   table: {'asset': '...', 'field': 'categoria', 'remap': {'source text': 1..7}}
# Pixels left without a class inside a municipality become 7 (Outros).
# For tables, polygons are painted from low to high priority, so where two
# categories overlap the one listed first in TENURE_PRIORITY wins.
TENURE = {
    'asset': 'projects/ee-ipam/assets/IPAM/FUNDIARIO/Base_Fundiaria_v4_IPAM_semCAR_2026',
    'band': None,     # None = first band
    'remap': None,    # {pixel value: 1..7}: waiting for the legend of the asset (2026-12-01)
}
TENURE_PRIORITY = [2, 3, 1, 4, 5, 6]   # TI, UC, assentamento, FPND, outras públicas, imóveis


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------
def lulc_year_band(year, lulc_asset=LULC):
    """Collection 11 band for ``year``, or the last year available."""
    names = ee.Image(lulc_asset).bandNames().getInfo()
    years = sorted(int(n.split('_')[-1]) for n in names if n.startswith('classification_'))
    use = year if year in years else years[-1]
    return f'classification_{use}', use


def lulc_11(year, lulc_asset=LULC):
    band, used = lulc_year_band(year, lulc_asset)
    src = list(LULC_11_REMAP.keys())
    dst = list(LULC_11_REMAP.values())
    img = ee.Image(lulc_asset).select(band).remap(src, dst, 0).rename('lulc11')
    return img.toByte(), used


def tenure_image(cfg=TENURE, priority=TENURE_PRIORITY):
    """Land tenure as an image with values 1..7 (7 = Outros everywhere else)."""
    if not cfg or not cfg.get('remap'):
        raise ValueError('TENURE is not complete: set the asset and its remap to the 7 classes (origin_points.TENURE).')
    if 'field' not in cfg:
        img = ee.Image(cfg['asset'])
        img = img.select(cfg['band']) if cfg.get('band') else img.select(0)
        src = [k for k in cfg['remap']]
        dst = [cfg['remap'][k] for k in src]
        img = img.remap(src, dst, 7).unmask(7)
    else:
        fc = ee.FeatureCollection(cfg['asset'])
        img = ee.Image.constant(7)
        # paint low priority first, high priority last (wins)
        for code in reversed(priority):
            values = [k for k, v in cfg['remap'].items() if v == code]
            if not values:
                continue
            sub = fc.filter(ee.Filter.inList(cfg['field'], values))
            img = img.paint(sub, code)
    return img.rename('tenure').toByte()


def municipality_image(muni_asset=MUNICIPALITIES, field=MUNI_CODE_FIELD):
    fc = ee.FeatureCollection(muni_asset).map(
        lambda f: f.set('_code', ee.Number.parse(ee.String(f.get(field)))))
    return ee.Image().int32().paint(fc, '_code').rename('muni')


def trajectory_month(year, month, traj_asset=TRAJECTORY):
    col = ee.ImageCollection(traj_asset)
    return ee.Image(col.filter(ee.Filter.eq('system:index', f'{year}_{month:02d}')).first())


# ---------------------------------------------------------------------------
# Origin points
# ---------------------------------------------------------------------------
def origin_points(year, month, region=None, with_tenure=True, scale=30, tile_scale=4):
    """FeatureCollection of origin patches for one month (centroids)."""
    traj = trajectory_month(year, month)
    cluster = traj.select('fire_cluster_id')
    is_origin = traj.select('fire_origin_point').eq(1).And(cluster.gt(0))
    label = cluster.updateMask(is_origin).toInt64().rename('fire_cluster_id')

    if region is None:
        region = ee.FeatureCollection(MUNICIPALITIES).geometry().bounds()

    vectors = label.addBands(is_origin.selfMask().rename('pixels')).reduceToVectors(
        geometry=region, scale=scale, geometryType='centroid', eightConnected=True,
        labelProperty='fire_cluster_id', reducer=ee.Reducer.count(),
        maxPixels=1e13, tileScale=tile_scale, bestEffort=False)

    lulc, lulc_year = lulc_11(year)
    attrs = lulc.addBands(municipality_image())
    if with_tenure:
        attrs = attrs.addBands(tenure_image())

    sampled = attrs.reduceRegions(collection=vectors, reducer=ee.Reducer.first(),
                                  scale=scale, tileScale=tile_scale)

    def finish(f):
        xy = f.geometry().coordinates()
        return ee.Feature(None, f.toDictionary().combine({
            'year': year, 'month': month, 'lulc_year': lulc_year,
            'lon': xy.get(0), 'lat': xy.get(1),
        }))

    return sampled.map(finish)


ASSET_FOLDER = 'projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_origin_points_v1'


def export_month(year, month, to='asset', asset_folder=ASSET_FOLDER, bucket='mapbiomas-fire',
                 prefix='monitor/product_fire_origin/analysis/origin_points_v1',
                 with_tenure=True, drive_folder='fire_origin_analysis', start=True):
    """Export one month of origin points. ``to``: 'asset' (default, works with mbsa),
    'gcs' or 'drive'. With ``start=False`` the task is returned unstarted, for mbsa
    or any other queue to submit it."""
    fc = origin_points(year, month, with_tenure=with_tenure)
    name = f'origin_points_{year}_{month:02d}'
    cols = ['fire_cluster_id', 'pixels', 'lulc11', 'tenure', 'muni', 'year', 'month',
            'lulc_year', 'lon', 'lat']
    if not with_tenure:
        cols.remove('tenure')
    if to == 'asset':
        task = ee.batch.Export.table.toAsset(collection=fc.select(cols), description=name,
                                             assetId=f'{asset_folder}/{name}')
    elif to == 'drive':
        task = ee.batch.Export.table.toDrive(collection=fc, description=name, folder=drive_folder,
                                             fileNamePrefix=name, fileFormat='CSV', selectors=cols)
    else:
        task = ee.batch.Export.table.toCloudStorage(collection=fc, description=name, bucket=bucket,
                                                    fileNamePrefix=f'{prefix}/{name}', fileFormat='CSV',
                                                    selectors=cols)
    if start:
        task.start()
    return task


def read_month_asset(year, month, asset_folder=ASSET_FOLDER):
    """Rows of an exported month as a list of dicts (small tables: a few thousand rows)."""
    fc = ee.FeatureCollection(f'{asset_folder}/origin_points_{year}_{month:02d}')
    cols = fc.first().propertyNames().getInfo()
    cols = [c for c in cols if not c.startswith('system:')]
    data = fc.reduceColumns(ee.Reducer.toList(len(cols)), cols).get('list').getInfo()
    return [dict(zip(cols, r)) for r in data]


def available_months(traj_asset=TRAJECTORY):
    """[(year, month), ...] present in the trajectory collection."""
    ids = ee.ImageCollection(traj_asset).aggregate_array('system:index').getInfo()
    out = []
    for i in ids:
        try:
            y, m = i.split('_')[:2]
            out.append((int(y), int(m)))
        except ValueError:
            pass
    return sorted(out)


def municipality_table(muni_asset=MUNICIPALITIES, field=MUNI_CODE_FIELD,
                       name_field='NM_MUN', uf_field='SIGLA_UF'):
    """Code, name and state of every municipality (no geometry), as a list of dicts."""
    fc = ee.FeatureCollection(muni_asset)
    rows = fc.reduceColumns(ee.Reducer.toList(3), [field, name_field, uf_field]).get('list').getInfo()
    return [{'muni': int(c), 'name': n, 'uf': u} for c, n, u in rows]


def tenure_thumbnail_url(region, dimensions=2048):
    """PNG of the tenure classes over ``region`` in Web Mercator, for the page map."""
    palette = ['c1a476', 'e0a33a', '2f7d4f', '6aa84f', '9bbbd4', 'f2e6c9', 'dddddd']
    img = tenure_image().updateMask(tenure_image().lt(7))
    return img.getThumbURL({'region': region, 'dimensions': dimensions, 'crs': 'EPSG:3857',
                            'min': 1, 'max': 7, 'palette': palette, 'format': 'png'})
