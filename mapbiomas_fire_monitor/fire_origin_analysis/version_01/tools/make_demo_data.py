"""Writes FAKE data into app/data/ so the page can be developed before the
real exports exist. The page shows a "dados de exemplo" banner when
meta.demo is true. Run: python tools/make_demo_data.py
"""
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / 'src'))
import aggregate  # noqa: E402

random.seed(42)
UFS = {15: ('PA', (-58.5, -9.5, -47.0, 1.5), 0.45), 51: ('MT', (-60.5, -17.5, -51.0, -8.0), 0.2),
       13: ('AM', (-70.0, -9.0, -57.0, -1.0), 0.15), 21: ('MA', (-48.5, -10.0, -42.0, -2.0), 0.1),
       17: ('TO', (-50.5, -13.0, -46.0, -5.5), 0.1)}
HOT = [(-50.0, -6.5), (-55.5, -4.5), (-49.0, -3.0), (-52.5, -8.5), (-56.5, -7.0)]
SEASON = {1: .1, 2: .05, 3: .05, 4: .05, 5: .1, 6: .3, 7: .6, 8: 1, 9: 1, 10: .8, 11: .5, 12: .2}

rows, cid = [], 0
munis = []
for code, (uf, _, _) in UFS.items():
    for i in range(1, 41):
        munis.append({'muni': code * 100000 + i, 'name': f'Município exemplo {uf}-{i:02d}', 'uf': uf})

for year in range(2019, 2027):
    growth = 1.0 + 0.08 * (year - 2019) + (0.5 if year == 2024 else 0)
    for month in range(1, 13):
        if year == 2026 and month > 11:
            continue
        n = int(900 * SEASON[month] * growth)
        for _ in range(n):
            code = random.choices(list(UFS), [w for _, _, w in UFS.values()])[0]
            uf, (x0, y0, x1, y1), _ = UFS[code]
            if uf == 'PA' and random.random() < .7:
                hx, hy = random.choice(HOT)
                lon, lat = random.gauss(hx, .8), random.gauss(hy, .6)
            else:
                lon, lat = random.uniform(x0, x1), random.uniform(y0, y1)
            cid += 1
            lulc = random.choices([1, 2, 3, 5, 6, 8, 10, 4], [22, 3, 4, 40, 6, 18, 2, 2])[0]
            ten = random.choices([1, 2, 3, 4, 5, 6, 7], [14, 6, 9, 16, 5, 38, 12])[0]
            rows.append({'fire_cluster_id': cid, 'pixels': random.randint(1, 9), 'lulc11': lulc,
                         'tenure': ten, 'muni': code * 100000 + random.randint(1, 40),
                         'year': year, 'month': month, 'lulc_year': min(year, 2025),
                         'lon': lon, 'lat': lat})

df = aggregate.load_points([pd.DataFrame(rows)])
aggregate.write_page_data(df, HERE / 'app' / 'data', munis=munis, demo=True)
print('demo fires:', len(df))
