"""Builds app/data/ from origin-point CSVs.

Accepts the tables of origin_points.export_month (columns lulc11 / tenure
already in the page classes) and the raw preliminary tables (columns lulc =
Collection 11 code, tenure_raw = value of the land-tenure asset), which are
remapped here.

    python tools/build_from_csv.py data_raw/origin_points_2026_10_PA.csv [...]

Year and month come from the columns or from the file name (..._YYYY_MM...).
"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'src'))
import aggregate  # noqa: E402

# MapBiomas Collection 11 -> legend 1.1 (same table as src/origin_points.py)
LULC_11_REMAP = {
    0: 0, 27: 0, 1: 1, 3: 1, 5: 1, 6: 1, 7: 1, 4: 2, 49: 2,
    10: 3, 12: 3, 77: 3, 32: 3, 50: 3, 13: 3, 84: 3, 11: 4, 15: 5,
    18: 6, 19: 6, 39: 6, 20: 6, 40: 6, 62: 6, 41: 6, 36: 6, 46: 6, 47: 6, 35: 6, 48: 6,
    9: 7, 21: 8, 14: 9,
    29: 10, 22: 10, 23: 10, 24: 10, 30: 10, 75: 10, 91: 10, 25: 10, 26: 10, 33: 10, 31: 10,
}
# Land-tenure asset value -> 7 classes (1 Assentamento, 2 TI, 3 UC, 4 FPND,
# 5 Outras terras públicas, 6 Imóveis rurais, 7 Outros). Filled from the
# legend in the description of Base_Fundiaria_v4_IPAM_semCAR_2026.
TENURE_REMAP = {
    13: 1, 14: 1, 15: 1, 16: 1,                 # PA diferenciados / outros (fed, est, mun)
    2: 2, 3: 2,                                 # TI homologada / não homologada
    4: 3, 5: 3, 6: 3, 7: 3, 8: 3, 9: 3,          # UC PI e US (fed, est, mun)
    17: 3, 18: 3, 19: 3,                        # APA e ARIE (fed, est, mun)
    20: 4, 21: 4,                               # FPND federais / estaduais
    10: 5, 11: 5, 12: 5, 25: 5, 26: 5,          # área militar, quilombola, glebas
    22: 6, 23: 6, 24: 6,                        # SIGEF privado pequeno / médio / grande
    0: 7,                                       # sem categoria (o asset é semCAR)
}


def read(path):
    df = pd.read_csv(path)
    if 'hex_id' in df.columns or 'ix' in df.columns:
        return df
    if 'year' not in df.columns or 'month' not in df.columns:
        m = re.search(r'(\d{4})_(\d{2})', Path(path).name)
        df['year'], df['month'] = int(m.group(1)), int(m.group(2))
    if 'lulc11' not in df.columns:
        df['lulc11'] = df['lulc'].fillna(0).astype(int).map(LULC_11_REMAP).fillna(0).astype(int)
    if 'tenure' not in df.columns and 'tenure_raw' in df.columns:
        raw = pd.to_numeric(df['tenure_raw'], errors='coerce')
        df['tenure'] = raw.map(lambda v: TENURE_REMAP.get(int(v), 7) if pd.notna(v) else 7)
    if 'pixels' not in df.columns:
        df['pixels'] = 1
    return df


FISHNETS = {'PA': 5000.0, 'DF': 5000.0}   # cell size (m) per state (5 km everywhere, Wallace 2026-12-01)
# Hex grid users/wallacesilva/vetor/sul_america_hex_grid_005km: ~4.41 km2 per hexagon,
# 2 257 m between opposite sides (used to draw the hexagons on the page).
HEX_WIDTH_M = 2257.0


def main(paths, out=HERE / 'app' / 'data', munis_csv=None, note=None, overlays=None):
    frames = [read(p) for p in paths]
    grid = any('hex_id' in f.columns or 'ix' in f.columns for f in frames)
    df = aggregate.load_grid(frames) if grid else aggregate.load_points(frames)
    fishnets = FISHNETS
    if grid and any('hex_id' in f.columns for f in frames):
        fishnets = {uf: HEX_WIDTH_M for uf in sorted(df['uf'].unique()) if uf != '--'}
    munis = None
    if munis_csv and Path(munis_csv).exists():
        munis = pd.read_csv(munis_csv).to_dict('records')
    aggregate.write_page_data(df, out, munis=munis, demo=False, fishnet_ufs=fishnets, overlays=overlays)
    if note:
        import json
        f = Path(out) / 'origin_data.json'
        d = json.loads(f.read_text(encoding='utf-8'))
        d['meta']['note'] = note
        f.write_text(json.dumps(d, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    aggregate.write_csv_tables(df, HERE / 'tables', munis=munis)
    print(f'{len(df)} fires · months {sorted(set(zip(df.year, df.month)))}')


if __name__ == '__main__':
    import os
    import json as _json
    ov = os.environ.get('TENURE_OVERLAYS')   # JSON: {"PA": {"png": "data/tenure_PA.png", "bounds": [[s, w], [n, e]]}}
    main(sys.argv[1:], munis_csv=HERE / 'data_raw' / 'municipios.csv', note=os.environ.get('PAGE_NOTE'),
         overlays=_json.loads(ov) if ov else None)
