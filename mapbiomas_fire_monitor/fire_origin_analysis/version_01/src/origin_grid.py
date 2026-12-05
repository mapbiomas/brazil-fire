"""Earth Engine, grid route: fires originated per 5 km cell for the whole country.

One ``reduceRegions`` per month over square cells (``coveringGrid`` in Web
Mercator, the same grid as the page fishnet). In each cell the reducer counts
distinct ``fire_cluster_id`` with ``fire_origin_point == 1``, grouped by one key
that joins municipality, land cover (legend 1.1) and land tenure (7 classes):

    key = muni * 1000 + lulc11 * 10 + tenure7

Output table (one row per cell x key with fires): ix, iy, muni, lulc11, tenure,
n, year, month. Summing cells gives the municipality / state tables.

Difference from origin_points.py: a fire whose origin patches fall in two cells
(or two municipalities) counts once in each. Measure it with
``compare_with_points`` on one month before trusting a new region.
"""

import ee

import origin_points as op

CELL_M = 5000
BRAZIL = 'projects/mapbiomas-workspace/AUXILIAR/estados-2017'


def brazil_region():
    return ee.FeatureCollection(BRAZIL).geometry().simplify(2000)


def tenure7_image():
    """Base_Fundiaria_v4 (b1, 25 classes) -> 7 classes; 0/none -> 7 (Outros)."""
    src = [13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 19, 20, 21, 10, 11, 12, 25, 26, 22, 23, 24]
    dst = [1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6]
    return ee.Image(op.TENURE['asset']).select(0).remap(src, dst, 7).unmask(7).rename('tenure')


def grid(region, cell_m=CELL_M):
    """Square cells of ``cell_m`` metres in EPSG:3857 covering ``region``, with ix / iy."""
    proj = ee.Projection('EPSG:3857').atScale(cell_m)
    cells = ee.FeatureCollection(region.coveringGrid(proj))

    def ids(f):
        ring = ee.List(f.geometry().bounds(1, proj.crs()).coordinates().get(0))
        xs = ring.map(lambda p: ee.List(p).get(0))
        ys = ring.map(lambda p: ee.List(p).get(1))
        x, y = ee.Number(xs.reduce(ee.Reducer.min())), ee.Number(ys.reduce(ee.Reducer.min()))
        return f.set({'ix': x.divide(cell_m).round(), 'iy': y.divide(cell_m).round()})

    return cells.map(ids)


def month_table(year, month, region, cell_m=CELL_M, scale=30, tile_scale=4):
    traj = op.trajectory_month(year, month)
    cluster = traj.select('fire_cluster_id')
    origin = traj.select('fire_origin_point').eq(1).And(cluster.gt(0))
    lulc, _ = op.lulc_11(year)
    muni = op.municipality_image().unmask(0)
    key = muni.toInt64().multiply(1000).add(lulc.toInt64().multiply(10)).add(tenure7_image().toInt64()).rename('key')
    img = cluster.toInt64().rename('cluster').addBands(key).updateMask(origin)

    reducer = ee.Reducer.countDistinct().group(groupField=1, groupName='key')
    cells = img.reduceRegions(collection=grid(region, cell_m), reducer=reducer, scale=scale, tileScale=tile_scale)

    def explode(f):
        groups = ee.List(f.get('groups'))

        def row(g):
            g = ee.Dictionary(g)
            k = ee.Number(g.get('key')).toInt64()
            return ee.Feature(None, {
                'ix': f.get('ix'), 'iy': f.get('iy'), 'year': year, 'month': month,
                'muni': k.divide(1000).floor(), 'lulc11': k.mod(1000).divide(10).floor(),
                'tenure': k.mod(10), 'n': g.get('count'),
            })
        return ee.FeatureCollection(groups.map(row))

    return cells.filter(ee.Filter.neq('groups', [])).map(explode).flatten()


def export_month(year, month, region, name_prefix='origin_grid5km_BR', to='drive',
                 drive_folder='fire_origin_analysis', asset_folder=op.ASSET_FOLDER, start=True):
    fc = month_table(year, month, region)
    name = f'{name_prefix}_{year}_{month:02d}'
    cols = ['ix', 'iy', 'muni', 'lulc11', 'tenure', 'n', 'year', 'month']
    if to == 'asset':
        task = ee.batch.Export.table.toAsset(collection=fc.select(cols), description=name,
                                             assetId=f'{asset_folder}/{name}')
    else:
        task = ee.batch.Export.table.toDrive(collection=fc, description=name, folder=drive_folder,
                                             fileNamePrefix=name, fileFormat='CSV', selectors=cols)
    if start:
        task.start()
    return task
