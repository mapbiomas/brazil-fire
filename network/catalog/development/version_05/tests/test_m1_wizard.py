"""M1 in steps: the grid's checks drive the summary, the estimate and the export."""
import sys
from pathlib import Path

import ipywidgets as widgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M1_wizard as m1w


class FakeDispatcher:
    def __init__(self, metas):
        self.chk_dict = {}
        for i, meta in enumerate(metas):
            chk = widgets.Checkbox(value=False)
            chk._meta = meta
            self.chk_dict[i] = chk
        self.loaded = 0

    def _load_tab(self, *args, **kwargs):
        self.loaded += 1


META = [{"period_key": "2025_12", "mosaic": "minnbr", "band": "nbr", "type": "GCS"},
        {"period_key": "2026_01", "mosaic": "minnbr", "band": "nbr", "type": "GCS", "update_pending": True},
        {"period_key": "2026_01", "mosaic": "minnbr_buffer", "band": "nbr", "type": "GCS"}]


def test_estimate_rounds_by_parallel_tasks():
    assert m1w.estimate_seconds(0) == 0
    assert m1w.estimate_seconds(3) == 3 * 60 and m1w.estimate_seconds(4) == 6 * 60


def test_checks_update_summary_estimate_and_button():
    disp = FakeDispatcher(META)
    app = m1w.M1Wizard(disp)
    assert "0" in app.wiz.summary.value and app.wiz.action.layout.display == "none"
    disp.chk_dict[0].value = True
    disp.chk_dict[1].value = True
    assert "2025_12, 2026_01" in app.wiz.summary.value
    app.wiz.go(1)
    assert app.wiz.action.description.endswith("2 mosaics") or "2" in app.wiz.action.description
    assert "update" in app.check.value and "~3 min" in app.check.value


def test_tabs_loaded_later_are_watched():
    disp = FakeDispatcher(META[:1])
    app = m1w.M1Wizard(disp)
    late = widgets.Checkbox(value=False)
    late._meta = META[2]
    disp.chk_dict["late"] = late
    disp._load_tab(0, 0, 0)
    late.value = True
    assert "minnbr_buffer" in app.wiz.summary.value


def test_export_calls_start_and_shows_result():
    disp = FakeDispatcher(META)
    app = m1w.M1Wizard(disp)
    app.wiz.go(1)
    assert app.export(start=lambda d: 1) is False and app.wiz.step == 1  # nothing chosen: stays
    disp.chk_dict[0].value = True
    disp.chk_dict[2].value = True
    calls = []
    app.export(start=lambda d: calls.append(d) or 2)
    assert calls == [disp] and app.sent == 2 and app.wiz.step == 3 and "2" in app.result.value
