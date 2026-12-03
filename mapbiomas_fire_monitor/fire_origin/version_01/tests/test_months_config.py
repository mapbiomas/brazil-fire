from fire_origin.config import Config
from fire_origin.months import month_range, shift_month, ym


def test_shift_month_crosses_years():
    assert shift_month(2026, 1, -1) == (2025, 12)
    assert shift_month(2026, 12, 1) == (2027, 1)
    assert shift_month(2026, 3, -14) == (2025, 1)
    assert shift_month(2026, 10, 3) == (2027, 1)


def test_month_range():
    assert month_range(2025, 11, 2026, 2) == [(2025, 11), (2025, 12), (2026, 1), (2026, 2)]
    assert ym(2026, 3) == "2026_03"


def test_config_paths_and_year_window():
    c = Config()
    assert c.gcs_events == "gs://mapbiomas-fire/monitor/fire_origin/v1/02_events"
    assert c.gcs_raster.endswith("/03_trajectory_raster")
    assert c.gee_product_collection == "projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_origin_v1/burned_area_trajectory_and_origin"
    assert c.gcs_changed_months.endswith("02_events/_changed_months.json")
    assert c.for_year(2019).months()[0] == (2019, 1) and len(c.for_year(2019).months()) == 12
    assert c.for_year(2026).months()[-1] == (2026, 11)          # last month with hotspots
    assert Config(version="v3").gcs_root.endswith("/v3")        # the version is written once
    assert c.search_order[:4] == (0, -1, -2, -3)                 # backwards first


def test_legacy_assets_are_moved_to_the_new_folders(monkeypatch):
    from fire_origin import gee
    c = Config()
    kids = {f"{c.gee_root}/events": {"events_2019_01"}, f"{c.gee_root}/trajectory_raster": {"2019_01"},
            f"{c.gee_root}/fire_origin": {"2019_01"}, c.gee_events_folder: set(),
            c.gee_raster_collection: set(), c.gee_product_collection: {"2019_01"}}
    moved = []
    monkeypatch.setattr(gee, "asset_exists", lambda p: p in kids)
    monkeypatch.setattr(gee, "list_children", lambda p: kids[p])
    monkeypatch.setattr(gee.ee.data, "renameAsset", lambda a, b: moved.append((a, b)))
    gee.move_legacy_assets(c)
    assert [m[1] for m in moved] == [f"{c.gee_events_folder}/events_2019_01", f"{c.gee_raster_collection}/2019_01"]
