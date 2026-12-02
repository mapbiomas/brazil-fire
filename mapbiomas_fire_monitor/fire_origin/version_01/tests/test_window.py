from fire_origin import gee
from fire_origin.config import Config


def test_with_window_limits_the_end_to_the_last_month():
    c = Config(last_month=(2026, 11))
    w = c.with_window(2019, 1, 2030, 12)
    assert (w.start_year, w.start_month, w.end_year, w.end_month) == (2019, 1, 2026, 11)
    assert len(w.months()) == 7 * 12 + 11
    assert w.version == c.version and w.gcs_root == c.gcs_root


def test_with_window_keeps_start_before_end():
    w = Config(last_month=(2026, 11)).with_window(2026, 12, 2026, 3)
    assert (w.start_year, w.start_month) <= (w.end_year, w.end_month)


def test_latest_hotspot_month_reads_asset_names(monkeypatch):
    monkeypatch.setattr(gee, "list_children", lambda parent: {"focus_2026-09", "focus_2026-11", "focus_2025-12", "other"})
    assert gee.latest_hotspot_month(Config()) == (2026, 11)
    monkeypatch.setattr(gee, "list_children", lambda parent: set())
    assert gee.latest_hotspot_month(Config(last_month=(2026, 10))) == (2026, 10)
