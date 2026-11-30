"""M4 in steps: samples → bands and network → train (live panel) → compare.

Reuses ``M4_ui.ModelTrainerUI`` (sample panes, band matrix, hyperparameters, live panel,
model hub) and ``start_training``, inside the shared ``M_wizard.Wizard`` shell. One cell
replaces the old "interface" + "trigger" pair.
"""
import contextlib
import io
from unittest import mock

import ipywidgets as widgets

from M_lang import L
from M_wizard import Wizard, estimate_html
from M4_bands import STANDARDS, BandPicker, band_rank

# Hidden layer presets; the text field next to them takes any other network.
NETWORK_PRESETS = [("Light", "7, 14, 7"), ("Medium", "7, 14, 7, 14, 7"), ("Deep", "14, 28, 14, 28, 14")]


def selected_bands(trainer):
    return sorted({key[3] for key, chk in trainer.band_chk_map.items() if chk.value}, key=band_rank)


def selected_mosaics(trainer):
    return sorted({key[1] for key, chk in trainer.band_chk_map.items() if chk.value})


def model_name(trainer):
    short = (trainer.w_shortname.value or "").strip()
    return f"training_{trainer.w_training_id.value}" + (f"_{short}" if short else "")


def summary_parts(trainer):
    samples = sorted(trainer._selected_samples)
    bands = selected_bands(trainer)
    layers = trainer.w_layers.value
    mosaics = selected_mosaics(trainer)
    return [(L.W_SAMPLES, str(len(samples))), (L.W_MOSAIC, ", ".join(mosaics) or L.W_NONE),
            (L.W_BANDS, f"{len(bands)}" + (f" ({', '.join(bands[:6])})" if bands else "")),
            (L.W_NETWORK, layers), (L.W_MODEL, model_name(trainer))]


def check_html(trainer):
    samples, bands = sorted(trainer._selected_samples), selected_bands(trainer)
    if not samples or not bands:
        return estimate_html(L.M4W_NEED, tone="warn")
    return estimate_html("🧠 " + L.M4W_EST_HEAD.format(name=model_name(trainer)),
                         L.M4W_EST_LINE.format(s=len(samples), b=len(bands), layers=trainer.w_layers.value,
                                               iters=trainer.w_iters.value),
                         L.M4W_EST_DETAIL)


def build_trainer():
    """ModelTrainerUI with its widgets built but not shown (the wizard shows them)."""
    from M4_ui import ModelTrainerUI
    import M_ui_components
    trainer = ModelTrainerUI()
    with mock.patch.object(M_ui_components, "display", lambda *a, **k: None):
        trainer.display()
    return trainer


class M4Wizard:
    def __init__(self, trainer, wizard=None):
        self.t = trainer
        self.wiz = wizard or Wizard(L.M4_HEADER_TITLE, L.CANVAS_TITLE,
                                    [L.W_STEP_SAMPLES, L.W_STEP_BANDS_NET, L.W_STEP_TRAIN, L.W_STEP_COMPARE])
        children = list(getattr(trainer, "new_training_tab", widgets.VBox()).children)
        samples = getattr(trainer, "samples_area", None)
        bands = getattr(trainer, "extraction_area", None)
        hp = children[5] if len(children) > 5 else widgets.VBox()
        dest = children[7] if len(children) > 7 else widgets.VBox()

        self.preset = widgets.ToggleButtons(options=[(name, value) for name, value in NETWORK_PRESETS] + [(L.M4B_NET_CUSTOM, "")],
                                            value=self._preset_value(), description=L.W_NETWORK)
        self.preset.observe(self._on_preset, names="value")
        self.t.w_layers.observe(lambda _c: self._sync_preset(), names="value")
        self.standard = widgets.ToggleButtons(options=[(L.M4B_STD_ANNUAL, "annual"), (L.M4B_STD_MONTHLY, "monthly"),
                                                       (L.M4B_STD_FREE, "free")],
                                              value="free", description=L.M4B_STANDARD, style={"button_width": "auto"})
        self.standard.observe(self._on_standard, names="value")
        self.standard_note = widgets.HTML()
        self.bands = BandPicker(trainer, on_change=lambda: self.refresh() if hasattr(self, "check") else None)
        self._applying = True
        self.standard.value = self._recipe_now()
        self._applying = False
        advanced = widgets.Accordion(children=[widgets.VBox([hp, widgets.HTML(f"<b>{L.M4B_MATRIX}</b>"),
                                                             *(w for w in (bands,) if w is not None)])])
        advanced.set_title(0, L.M4W_ADVANCED)
        advanced.selected_index = None
        self.check = widgets.HTML()
        self.status = widgets.HTML()

        self.wiz.set_page(0, *(w for w in (samples,) if w is not None))
        network = widgets.HBox([self.preset, self.t.w_layers], layout=widgets.Layout(flex_flow="row wrap", align_items="center"))
        self.wiz.set_page(1, self.standard, self.standard_note, self.bands.box, network, advanced, dest, self.check)
        self.wiz.set_page(2, self.status, trainer.canvas_output)
        self.wiz.set_page(3, trainer.canvas_area if hasattr(trainer, "canvas_area") else widgets.VBox())
        self.wiz.on_enter(1, self.refresh)
        self.wiz.set_action(1, L.M4W_ACTION.format(name=model_name(trainer)), self.train)
        self._watch()
        self.refresh()

    def _preset_value(self):
        current = self.t.w_layers.value.replace(" ", "")
        return next((v for _n, v in NETWORK_PRESETS if v.replace(" ", "") == current), "")

    def _sync_preset(self):
        value = self._preset_value()
        if self.preset.value != value:
            self.preset.value = value

    def _recipe_now(self):
        return next((k for k, r in STANDARDS.items() if r["period"] == self.bands.period and self.bands.matches(r)
                     and self.t.w_layers.value.replace(" ", "") == r["layers"].replace(" ", "")), "free")

    def _on_standard(self, change):
        recipe = STANDARDS.get(change["new"])
        if recipe and not self._applying:
            self._applying = True
            try:
                self.t.w_layers.value = recipe["layers"]
                self.bands.set_state(**recipe)
            finally:
                self._applying = False
        self._standard_note()

    def _standard_note(self):
        recipe = STANDARDS.get(self.standard.value)
        if recipe and self.bands.period and recipe["period"] != self.bands.period:
            self.standard_note.value = (f"<div style='font-size:12px;color:#9a5b00'>⚠ "
                                        f"{L.M4B_STD_PERIOD}</div>")
        else:
            self.standard_note.value = ""

    def _follow_hand_changes(self):
        """A change by hand that leaves the recipe turns the standard into Free."""
        if self._applying or not hasattr(self, "standard"):
            return
        recipe = STANDARDS.get(self.standard.value)
        if recipe and not (self.bands.matches(recipe)
                           and self.t.w_layers.value.replace(" ", "") == recipe["layers"].replace(" ", "")):
            self._applying = True
            self.standard.value = "free"
            self._applying = False
            self._standard_note()

    _applying = False

    def _on_preset(self, change):
        if change["new"]:
            self.t.w_layers.value = change["new"]

    def _watch(self):
        original = self.t._refresh_panes

        def refresh_panes(*args, **kwargs):
            out = original(*args, **kwargs)
            self.refresh()
            return out
        self.t._refresh_panes = refresh_panes
        for chk in self.t.band_chk_map.values():
            chk.observe(lambda _c: self.refresh(), names="value")
        for w in (self.t.w_layers, self.t.w_iters, self.t.w_training_id, self.t.w_shortname):
            w.observe(lambda _c: self.refresh(), names="value")

    def refresh(self):
        self._follow_hand_changes()
        self.wiz.set_summary(summary_parts(self.t))
        self.check.value = check_html(self.t)
        self.wiz.set_action(1, L.M4W_ACTION.format(name=model_name(self.t)), self.train)

    def train(self, start=None):
        if not self.t._selected_samples or not selected_bands(self.t):
            self.check.value = check_html(self.t)
            return False
        if start is None:
            from M4_ui import start_training as start
        self.wiz.go(2)
        buffer = io.StringIO()
        with self.wiz.details, contextlib.redirect_stdout(buffer):
            start(self.t)
        self.wiz.log(buffer.getvalue())
        self.status.value = estimate_html("✓ " + L.M4W_DONE)
        return True  # move on to Compare


    def run(self):
        """Start the heavy step from its own notebook cell (``ui_m4.run()``)."""
        return self.wiz.run()


def run_m4():
    """M4 in one cell: samples, bands and network, live training, comparison."""
    app = M4Wizard(build_trainer())
    app.wiz.run_in_cell("ui_m4.run()")
    app.wiz.display()
    return app
