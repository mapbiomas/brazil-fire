"""M7 filters in Python build the same Earth Engine operations as the Code Editor scripts.

The expected strings mirror src/gee/M7_01_probability_filter.js, M7_02_lulc_filters.js and
M7_03_temporal_filter.js. A real pixel-by-pixel comparison needs Earth Engine and is left
to the parity check in Colab (see PLANO_FULL_COLAB.md).
"""
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import M7_filters as m7
import M_campaigns
from fake_ee import Expr, FakeEE


@pytest.fixture
def fake(monkeypatch):
    def make(assets=None):
        fee = FakeEE(assets)
        monkeypatch.setattr(m7, "ee", fee)
        return fee
    return make


@pytest.fixture
def peru():
    return M_campaigns.load_campaigns(refresh=True)["peru.monitor_01"]


def test_threshold_matches_js_rounding():
    assert m7.threshold_value(0) == 1
    assert m7.threshold_value(30) == 300
    assert m7.threshold_value(12.35) == 124  # Math.round(123.5) = 124, not banker's 124/123
    assert m7.threshold_value(0.04) == 1


def test_periods():
    assert m7.is_yearly("2025") and not m7.is_yearly("2025_06")
    assert m7.period_bounds("2025_12") == ((2025, 12), (2026, 1))
    assert m7.period_bounds("2024") == ((2024, 1), (2025, 1))


def test_paths_and_task_names(peru):
    assert m7.stage_collection(peru, "propuesta_a", "ft01") == \
        "projects/mapbiomas-peru/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_CLASSIFICATIONS/FILTERED/propuesta_a/ft01"
    assert m7.task_description(peru, "propuesta_a", "ft02", "2025_06") == \
        "M7_ft02_PERU_MONITOR_01_propuesta_a_2025_06_MONTHLY"
    assert m7.export_scale(peru) == 10
    with pytest.raises(ValueError):
        m7.stage_collection(peru, "p", "ft09")


def test_ft01_probability(fake):
    fake()
    out = str(m7.probability(Expr("src"), 30))
    assert out.startswith("src.updateMask(src.select(0).gte(300)).copyProperties(src)")
    assert "'prob_threshold_pct': 30" in out and "'prob_threshold_value': 300" in out


def test_ft02_lulc_global_then_isolated(fake):
    fake()
    filters = dict(M_campaigns.DEFAULT_FILTERS, lulc_classes_to_mask=[31, 33, 34], min_connected_pixels=2)
    out, mask = m7.lulc(Expr("src"), Expr("lulc"), filters)
    assert str(mask) == "lulc.eq([31, 33, 34]).reduce(Reducer.sum()).gte(1)"
    text = str(out)
    assert "src.updateMask(lulc.eq([31, 33, 34]).reduce(Reducer.sum()).gte(1).neq(1))" in text
    assert "connectedPixelCount(maxSize=100, eightConnected=False).lte(2), 0).selfMask()" in text
    assert text.endswith(".set('filter_stage', 'ft02')")


def test_ft02_lulc_per_region(fake):
    fake()
    mask = str(m7.lulc_mask(Expr("lulc"), [31], {"1": [24, 33]}, Expr("regions"), "region_nam"))
    assert "regions.filter(Filter.eq('region_nam', 1))" in mask
    assert "lulc.eq([24, 33])" in mask and mask.startswith("Image(0).max(")


def test_lulc_years_after_last_reuse_last():
    assert m7.lulc_band_name(2026, 2025) == "classification_2025"
    assert m7.lulc_band_name(2020, 2025) == "classification_2020"
    assert m7.latest_lulc_year(["classification_2000", "classification_2023", "x"]) == 2023


def test_ft03_temporal_monthly_and_yearly(fake):
    fake()
    filters = dict(M_campaigns.DEFAULT_FILTERS)
    monthly = str(m7.temporal(Expr("src"), Expr("col"), "2025_06", filters))
    assert ".advance(-4, 'month')" in monthly
    assert "col.filter(Filter.gte('system:time_start'" in monthly
    assert "img.select(0).unmask(0).gt(0)" in monthly and "Reducer.max()" in monthly
    assert "src.updateMask(" in monthly and ".neq(1)).selfMask()" in monthly
    yearly = str(m7.temporal(Expr("src"), Expr("col"), "2025", filters))
    assert ".advance(-1, 'year')" in yearly


def test_plan_skips_existing_and_export_starts_tasks(fake, peru):
    base = m7.filtered_root(peru) + "/propuesta_a"
    fee = fake({
        f"{base}/ft00": [f"{base}/ft00/2025_05", f"{base}/ft00/2025_06", f"{base}/ft00/2025_07"],
        f"{base}/ft01": [f"{base}/ft01/2025_05"],
    })
    plan = m7.plan_stage(peru, "propuesta_a", "ft01")
    assert [p["period"] for p in plan] == ["2025_06", "2025_07"]
    assert m7.plan_stage(peru, "propuesta_a", "ft01", periods=["2025_07"])[0]["period"] == "2025_07"

    done = m7.export_stage(peru, "propuesta_a", "ft01")
    assert [d["task_id"] for d in done] == ["T1", "T2"]
    kwargs = fee.started[0].kwargs
    assert kwargs["assetId"] == f"{base}/ft01/2025_06"
    assert kwargs["scale"] == 10 and kwargs["pyramidingPolicy"] == {".default": "mode"}
    assert "gte(1)" in str(kwargs["image"])  # Peru preset: 0 % -> probability >= 1
    assert str(kwargs["image"]).endswith(".toInt16()")


def test_export_dry_run_starts_nothing(fake, peru):
    base = m7.filtered_root(peru) + "/propuesta_a"
    fee = fake({f"{base}/ft02": [f"{base}/ft02/2025_06"]})
    plan = m7.export_stage(peru, "propuesta_a", "ft03", dry_run=True)
    assert [p["period"] for p in plan] == ["2025_06"] and not fee.started


def test_ft02_build_uses_campaign_lulc(fake, peru):
    fake()
    out = str(m7.build("ft02", peru, "propuesta_a", "2026_01"))
    assert "mapbiomas_peru_collection4_coverage_v1').select('classification_2025')" in out
