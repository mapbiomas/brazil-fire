"""M8 statistics in Python: same area calculation as M8_statistics.js, table in the notebook."""
import sys
from pathlib import Path

import pandas as pd
import pytest

CORE = Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import M7_filters as m7
import M8_stats as m8
import M_campaigns
from fake_ee import Expr, FakeEE


@pytest.fixture
def peru():
    return M_campaigns.load_campaigns(refresh=True)["peru.monitor_01"]


@pytest.fixture
def fake(monkeypatch):
    def make(assets=None):
        fee = FakeEE(assets)
        monkeypatch.setattr(m8, "ee", fee)
        monkeypatch.setattr(m7, "ee", fee)
        return fee
    return make


def test_area_rows_match_script(fake):
    fake()
    text = str(m8.area_rows(Expr("img"), Expr("terr"), Expr("lulc"), Expr("geom"), 10))
    assert "Image(0).where(img.mask().reduce(Reducer.max()), 1).where(img.select(0).gt(0), 2)" in text
    assert "lulc.select(0).multiply(100).add(" in text
    assert "Image.pixelArea().divide(10000)" in text
    assert "Reducer.sum().group(1, 'class').group(1, 'territory')" in text
    assert "scale=10, maxPixels=1000000000000.0, tileScale=4" in text


def test_legend_levels_cover_the_same_classes():
    assert set(m8.LULC_LEVEL_0) == set(m8.LULC_LEVEL_1) == set(m8.LULC_LEVEL_2)
    assert m8.LULC_LEVEL_1[33] == "Cuerpo de Agua" and m8.LULC_LEVEL_0[27] == "No Observado"


def test_discover_and_export(fake, peru):
    base = m7.filtered_root(peru) + "/propuesta_a"
    fee = fake({
        m7.filtered_root(peru): [(base, "FOLDER")],
        base: [(f"{base}/ft00", "IMAGE_COLLECTION"), (f"{base}/ft01", "IMAGE_COLLECTION"), (f"{base}/notes", "FOLDER")],
        f"{base}/ft00": [f"{base}/ft00/2025_05", f"{base}/ft00/2025_06"],
        f"{base}/ft01": [f"{base}/ft01/2025_06"],
    })
    assert m8.proposals(peru) == ["propuesta_a"]
    assert m8.discover(peru, "propuesta_a") == {"2025_05": ["ft00"], "2025_06": ["ft00", "ft01"]}
    tasks = m8.export_table(peru, "propuesta_a", Expr("table"), target="BOTH")
    assert [t.kwargs["kind"] for t in fee.started] == ["table.toCloudStorage", "table.toDrive"]
    assert tasks[0].kwargs["fileNamePrefix"] == \
        "sudamerica/peru/CATALOG_01/MONITOR_01/LIBRARY_STATISTICS/m8_stats_peru_MONITOR_01_propuesta_a"
    assert tasks[0].kwargs["selectors"] == m8.COLUMNS


def test_stage_summary_shows_what_each_filter_removed():
    rows = [
        {"period": "2025_06", "stage": "ft00", "area_burned_ha": 100.0},
        {"period": "2025_06", "stage": "ft01", "area_burned_ha": 80.0},
        {"period": "2025_06", "stage": "ft02", "area_burned_ha": 60.0},
        {"period": "2025_07", "stage": "ft00", "area_burned_ha": 50.0},
    ]
    summary = m8.stage_summary(m8.to_dataframe(rows))
    assert summary.loc["2025_06", "ft01_vs_ft00_%"] == -20.0
    assert summary.loc["2025_06", "ft02_vs_ft00_%"] == -40.0
    assert summary.loc["2025_07", "ft01"] == 0
    assert list(m8.to_dataframe(rows).columns) == m8.COLUMNS
