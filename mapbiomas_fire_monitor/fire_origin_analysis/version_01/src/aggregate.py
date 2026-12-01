"""pandas side of the fire-origin analysis.

Reads the monthly origin-point tables made by ``origin_points.py`` and writes
the data files of the page (``app/data/``):

* ``origin_data.json``: counts by state x month and municipality x month, by
  land cover (legend 1.1) and by land tenure (7 classes).
* ``fishnet_<uf>.json``: ~5 km cells of one state with the counts of every
  month available, so the page can compare a month with the same month of the
  previous year and with the mean of all earlier years.

Fishnet: square cells of 5 000 m in Web Mercator (EPSG:3857). In Pará
(0-10 °S) the true side is 4.92-5.00 km. The page rebuilds each cell from its
column/row (``ix``, ``iy``), so no geometry is stored.

Standard library + pandas only.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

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
# Groups of the fishnet sketch (Fishnet 1): Floresta, Pasto/Mosaico, Outras classes.
LULC_GROUPS = {
    'Floresta': [1, 2],
    'Pastagem e Mosaico': [5, 8],
    'Outras classes': [0, 3, 4, 6, 7, 9, 10],
}

UF_BY_CODE = {
    11: 'RO', 12: 'AC', 13: 'AM', 14: 'RR', 15: 'PA', 16: 'AP', 17: 'TO',
    21: 'MA', 22: 'PI', 23: 'CE', 24: 'RN', 25: 'PB', 26: 'PE', 27: 'AL', 28: 'SE', 29: 'BA',
    31: 'MG', 32: 'ES', 33: 'RJ', 35: 'SP', 41: 'PR', 42: 'SC', 43: 'RS',
    50: 'MS', 51: 'MT', 52: 'GO', 53: 'DF',
}

CELL_M = 5000.0
R_EARTH = 6378137.0


def mercator(lon, lat):
    x = R_EARTH * math.radians(lon)
    y = R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    return x, y


def load_grid(frames):
    """Rows of origin_grid.py (ix, iy, muni, lulc11, tenure, n, year, month): already counts."""
    df = pd.concat(list(frames), ignore_index=True)
    for c in ('ix', 'iy', 'muni', 'lulc11', 'tenure', 'n', 'year', 'month'):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)
    df['uf'] = (df['muni'] // 100000).map(UF_BY_CODE).fillna('--')
    return df[df['n'] > 0].reset_index(drop=True)


def load_points(frames):
    """Concatenate monthly tables and keep one row per fire (cluster x month).

    When a fire has several origin patches, the patch with most pixels wins.
    """
    df = pd.concat(list(frames), ignore_index=True)
    if 'tenure' not in df.columns:
        df['tenure'] = pd.NA
    df = df.dropna(subset=['fire_cluster_id', 'lon', 'lat'])
    df['fire_cluster_id'] = df['fire_cluster_id'].astype('int64')
    for c in ('year', 'month'):
        df[c] = df[c].astype(int)
    df['muni'] = pd.to_numeric(df['muni'], errors='coerce').fillna(0).astype(int)
    df['lulc11'] = pd.to_numeric(df['lulc11'], errors='coerce').fillna(0).astype(int)
    df['tenure'] = pd.to_numeric(df['tenure'], errors='coerce').fillna(7).astype(int)
    df = (df.sort_values('pixels', ascending=False)
            .drop_duplicates(['year', 'month', 'fire_cluster_id']))
    df['uf'] = (df['muni'] // 100000).map(UF_BY_CODE).fillna('--')
    df['n'] = 1
    return df.reset_index(drop=True)


def _long(df, keys):
    """Counts by keys x dimension ('l' land cover, 't' tenure) x class."""
    a = df.groupby(keys + ['lulc11'])['n'].sum().reset_index()
    a.insert(len(keys), 'dim', 'l')
    a = a.rename(columns={'lulc11': 'cls'})
    b = df.groupby(keys + ['tenure'])['n'].sum().reset_index()
    b.insert(len(keys), 'dim', 't')
    b = b.rename(columns={'tenure': 'cls'})
    return pd.concat([a, b], ignore_index=True)


def tables(df):
    """State x month and municipality x month tables (long format)."""
    by_state = _long(df, ['uf', 'year', 'month'])
    by_muni = _long(df[df['muni'] > 0], ['muni', 'year', 'month'])
    return by_state, by_muni


def fishnet(df, uf='PA', cell_m=CELL_M):
    """Cells of one state: {(ix, iy): {'YYYY_MM': {'l': {cls: n}, 't': {cls: n}}}}."""
    sub = df[df['uf'] == uf]
    cells = {}
    grid = 'ix' in sub.columns and 'lon' not in sub.columns
    hexes = 'hex_id' in sub.columns
    for r in sub.itertuples(index=False):
        if hexes:
            key = (str(r.hex_id), round(float(r.lon), 5), round(float(r.lat), 5))
        elif grid:
            key = (int(r.ix), int(r.iy))
        else:
            x, y = mercator(r.lon, r.lat)
            key = (int(math.floor(x / cell_m)), int(math.floor(y / cell_m)))
        per = cells.setdefault(key, {}).setdefault(f'{r.year}_{r.month:02d}', {'l': {}, 't': {}})
        per['l'][r.lulc11] = per['l'].get(r.lulc11, 0) + r.n
        per['t'][r.tenure] = per['t'].get(r.tenure, 0) + r.n
    return cells


def write_page_data(df, out_dir, munis=None, fishnet_ufs=None, demo=False, source=None, overlays=None):
    """Write origin_data.json and fishnet_<uf>.json for the page."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if fishnet_ufs is None:
        fishnet_ufs = {'PA': CELL_M}
    elif not isinstance(fishnet_ufs, dict):
        fishnet_ufs = {uf: CELL_M for uf in fishnet_ufs}
    fishnet_ufs = {uf: c for uf, c in fishnet_ufs.items() if (df['uf'] == uf).any()}
    by_state, by_muni = tables(df)
    months = sorted({(int(y), int(m)) for y, m in df[['year', 'month']].itertuples(index=False)})

    muni_names = {}
    if munis is not None:
        used = set(by_muni['muni'].unique().tolist())
        muni_names = {int(m['muni']): [m['name'], m['uf']] for m in munis if int(m['muni']) in used}

    data = {
        'meta': {
            'generated': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
            'demo': demo,
            'source': source or 'projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_monitor_trajetory_v1',
            'months': [f'{y}_{m:02d}' for y, m in months],
            'lulc': LULC_11_NAMES, 'tenure': TENURE_NAMES, 'lulc_groups': LULC_GROUPS,
            'fishnet': {'crs': 'EPSG:3857', 'ufs': list(fishnet_ufs), 'cell_m': fishnet_ufs},
            'tenure_overlays': overlays or {},
            'n_fires': int(df['n'].sum()),
        },
        # rows: [uf, year, month, dim, cls, n]
        'state_month': by_state.values.tolist(),
        # rows: [muni, year, month, dim, cls, n]
        'muni_month': by_muni.values.tolist(),
        'muni_names': muni_names,
    }
    (out / 'origin_data.json').write_text(
        json.dumps(data, ensure_ascii=False, separators=(',', ':'), default=int), encoding='utf-8')

    for uf, cell_m in fishnet_ufs.items():
        cells = fishnet(df, uf, cell_m)
        kind = 'hex' if 'hex_id' in df.columns else 'square'
        rows = [list(k) + [per] for k, per in sorted(cells.items(), key=lambda kv: str(kv[0]))]
        (out / f'fishnet_{uf}.json').write_text(
            json.dumps({'uf': uf, 'cell_m': cell_m, 'kind': kind, 'cells': rows}, separators=(',', ':'), default=int),
            encoding='utf-8')
    return out


def write_csv_tables(df, out_dir, munis=None):
    """Wide CSV tables (one column per class) for spreadsheets."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = {'l': LULC_11_NAMES, 't': TENURE_NAMES}
    by_state, by_muni = tables(df)
    for label, t, keys in (('estado', by_state, ['uf', 'year', 'month']),
                           ('municipio', by_muni, ['muni', 'year', 'month'])):
        for dim, tag in (('l', 'cobertura_1_1'), ('t', 'fundiario_7_classes')):
            w = (t[t['dim'] == dim].pivot_table(index=keys, columns='cls', values='n', fill_value=0)
                 .astype(int).rename(columns=names[dim]))
            w['Total'] = w.sum(axis=1)
            w = w.reset_index()
            if label == 'municipio' and munis is not None:
                lk = pd.DataFrame(munis).rename(columns={'name': 'municipio'})
                w = w.merge(lk, on='muni', how='left')
            w.to_csv(out / f'origem_fogo_{label}_mes_{tag}.csv', index=False, encoding='utf-8')
    return out
