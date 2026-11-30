"""M4 in steps: samples and bands drive the summary; the main button trains and moves on."""
import sys
from pathlib import Path

import ipywidgets as widgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M4_wizard as m4w


class FakeTrainer:
    def __init__(self):
        self._selected_samples = set()
        self.band_chk_map = {("sentinel2", "minnbr", "monthly", b): widgets.Checkbox(value=False) for b in ("nbr", "ndvi")}
        self.w_layers = widgets.Text("7, 14, 7, 14, 7")
        self.w_iters = widgets.Text("7000")
        self.w_training_id = widgets.Text("007")
        self.w_shortname = widgets.Text("peru")
        self.samples_area = widgets.VBox()
        self.extraction_area = widgets.VBox()
        self.new_training_tab = widgets.VBox([widgets.HTML()] * 8)
        self.canvas_output = widgets.Output()
        self.canvas_area = widgets.VBox()

    def _refresh_panes(self):
        pass


def test_summary_follows_samples_bands_and_presets():
    t = FakeTrainer()
    app = m4w.M4Wizard(t)
    assert app.preset.value == "7, 14, 7, 14, 7"
    t._selected_samples.add("sample_v3_amazonia_2025_09")
    t._refresh_panes()
    t.band_chk_map[("sentinel2", "minnbr", "monthly", "nbr")].value = True
    assert "nbr" in app.wiz.summary.value and "training_007_peru" in app.wiz.summary.value
    app.preset.value = "7, 14, 7"
    assert t.w_layers.value == "7, 14, 7" and "7, 14, 7" in app.check.value


def test_train_needs_samples_and_bands_then_goes_to_compare():
    t = FakeTrainer()
    app = m4w.M4Wizard(t)
    app.wiz.go(1)
    calls = []
    app.wiz.set_action(1, "Train", lambda: app.train(start=calls.append))
    app.wiz.action.click()
    assert calls == [] and app.wiz.step == 1
    t._selected_samples.add("s")
    t.band_chk_map[("sentinel2", "minnbr", "monthly", "ndvi")].value = True
    app.wiz.set_action(1, "Train", lambda: app.train(start=calls.append))
    app.wiz.action.click()
    assert calls == [t] and app.wiz.step == 3
