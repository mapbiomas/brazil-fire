import os

from fire_origin import checks, gee, theme
from fire_origin.config import Config


class LocalFS:
    exists = staticmethod(os.path.exists)
    size = staticmethod(os.path.getsize)


def test_status_still_works_when_the_account_cannot_read_gee(tmp_path, monkeypatch):
    (tmp_path / "hotspots_2019_01.csv").write_text("latitude\n1\n")
    (tmp_path / "events_2019_01.csv").write_text("CLUSTER_ID,Lapsetime\n1,0\n")
    monkeypatch.setattr(Config, "gcs_hotspots", property(lambda self: str(tmp_path)))
    monkeypatch.setattr(Config, "gcs_events", property(lambda self: str(tmp_path)))
    monkeypatch.setattr(Config, "gcs_raster", property(lambda self: str(tmp_path)))
    monkeypatch.setattr(gee, "gcs", lambda: LocalFS())

    def no_gee(*a, **k):
        raise RuntimeError("403 PERMISSION_DENIED")
    monkeypatch.setattr(gee, "list_children", no_gee)
    monkeypatch.setattr(gee, "asset_exists", no_gee)
    monkeypatch.setattr(gee, "read_changed_months", no_gee)
    df = checks.status(Config(start_year=2019, start_month=1, end_year=2019, end_month=1))
    row = df.iloc[0]
    assert row["1 hotspots"] == "✅" and row["2 events"] == "✅" and row["3 TIFF"] == "❌"   # Cloud Storage columns still work
    assert row["2.1 table"] == row["3.1 raster"] == row["4 product"] == "?"                 # GEE columns are unknown
    assert "n/d" in theme.matrix_html(df)


def test_steps_that_do_not_use_gee_are_not_asked_to_prepare_it():
    from fire_origin import ui
    assert ui.step2_events.run not in ui.NEEDS_GEE and ui.step3_raster.run not in ui.NEEDS_GEE
    assert ui.step1_hotspots.run in ui.NEEDS_GEE and ui.step4_product.run in ui.NEEDS_GEE
