"""Step 2 on synthetic hotspots: event numbers, Lapsetime of events that cross months, retroactive update."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from fire_origin import gee, step2_events
from fire_origin.config import Config


class LocalFS:
    exists = staticmethod(os.path.exists)

    def open(self, p, mode="r"):
        return open(p, mode, encoding="utf-8")


def hotspot_rows(start, end, step_h, lon0, lat0, tag):
    rows, t, lon = [], pd.Timestamp(start), lon0
    while t < pd.Timestamp(end):
        rows.append({"foco_id": f"{tag}{len(rows)}", "datahora": t.strftime("%Y/%m/%d %H:%M:%S"), "latitude": lat0, "longitude": round(lon, 5),
                     "satelite": "AQUA", "pais": "BR", "estado": "MT", "municipio": "x", "bioma": "Cerrado",
                     "diasemchuva": 1, "precipitacao": 0.0, "riscofogo": 0.5, "frp": 1.0})
        t += pd.Timedelta(hours=step_h)
        lon += 0.004
    return pd.DataFrame(rows)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = Config(start_year=2026, start_month=3, end_year=2026, end_month=6)
    for name in ("gcs_root", "gcs_hotspots", "gcs_events", "gcs_raster", "gcs_changed_months"):
        pass
    root = tmp_path / "fo"
    (root / "01_hotspots").mkdir(parents=True)
    (root / "02_events").mkdir()
    monkeypatch.setattr(Config, "gcs_hotspots", property(lambda self: str(root / "01_hotspots")))
    monkeypatch.setattr(Config, "gcs_events", property(lambda self: str(root / "02_events")))
    monkeypatch.setattr(Config, "gcs_changed_months", property(lambda self: str(root / "02_events" / "_changed_months.json")))
    monkeypatch.setattr(gee, "gcs", lambda: LocalFS())
    # one event that walks for ~3.5 months (30 h between hotspots) plus an isolated hotspot per month
    long = hotspot_rows("2026-03-01 06:00", "2026-06-20", 30, -50.0, -12.0, "L")
    iso = pd.DataFrame([{**long.iloc[0].to_dict(), "foco_id": f"I{m}", "datahora": f"2026/{m:02d}/10 12:00:00", "latitude": -30.0 + m, "longitude": -70.0} for m in (3, 4, 5, 6)])
    df = pd.concat([long, iso], ignore_index=True)
    per = pd.to_datetime(df["datahora"]).dt.to_period("M")
    for p in per.unique():
        df[per == p].to_csv(root / "01_hotspots" / f"hotspots_{p.year}_{p.month:02d}.csv", index=False)
    return cfg, root


def test_event_crossing_months_gets_correct_lapsetime_and_changed_months(setup):
    cfg, root = setup
    step2_events.run(cfg)
    frames = [pd.read_csv(root / "02_events" / f"events_2026_{m:02d}.csv") for m in (3, 4, 5, 6)]
    d = pd.concat(frames, ignore_index=True)
    long = d[d["foco_id"].str.startswith("L")]
    assert long["CLUSTER_ID"].nunique() == 1                      # one event over four months
    first = pd.to_datetime(long["DataHora"]).min()
    expected = ((pd.to_datetime(long["DataHora"]) - first).dt.total_seconds() / 3600).astype(int)
    assert (long["Lapsetime"] == expected).all()                  # measured from the first hotspot, not from the window
    assert long["R_lapsetime"].max() == pytest.approx(1.0) and long["R_lapsetime"].min() == 0.0
    assert not d["foco_id"].str.startswith("I").any()             # isolated hotspots are discarded
    changed = json.load(open(root / "02_events" / "_changed_months.json"))
    assert [2026, 3] in changed and [2026, 6] in changed


def test_assign_event_ids_inherits_and_creates():
    df = pd.DataFrame({"T": [-1, -1, 0, 0, 0, 0], "CLUSTER_ID": [7, 7, np.nan, np.nan, np.nan, np.nan]})
    out = step2_events.assign_event_ids(df, np.array([0, 0, 0, 1, 1, -1]))
    assert list(out[:3]) == [7, 7, 7]          # label 0 contains previous hotspots: keeps number 7
    assert out[3] == out[4] == 8               # new event gets the next number
    assert out[5] == -1                        # noise
