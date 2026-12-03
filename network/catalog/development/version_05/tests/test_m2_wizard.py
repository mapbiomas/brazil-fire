"""M2 in steps: the grid's checks drive the summary and the estimate; the result reads the assembler summary."""
import sys
from pathlib import Path

import ipywidgets as widgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M2_wizard as m2w

GIB = 1024 ** 3
RESOURCES = (8, 32 * GIB, 24 * GIB, 100 * GIB)  # cpu, total RAM, available RAM, free disk


class FakeAssembler:
    def __init__(self, metas):
        self.chk_dict = {}
        for i, meta in enumerate(metas):
            chk = widgets.Checkbox(value=False)
            chk._meta = meta
            self.chk_dict[i] = chk

    def _load_tab(self, *args, **kwargs):
        chk = widgets.Checkbox(value=False)
        chk._meta = {"period_key": "2026_02", "mosaic": "minnbr", "band": "red"}
        self.chk_dict["new"] = chk


META = [{"period_key": "2025_12", "mosaic": "minnbr", "band": "nbr"},
        {"period_key": "2026_01", "mosaic": "minnbr", "band": "swir1"}]


def test_parse_summary():
    assert m2w.parse_summary("x\n[SUMMARY] Assembly completed: 3 succeeded, 1 failed, 2 skipped, 0 manifest") == (3, 1, 2)
    assert m2w.parse_summary("nothing") is None


def test_checks_update_summary_and_estimate_with_machine_resources():
    asm = FakeAssembler(META)
    app = m2w.M2Wizard(asm, resources=RESOURCES)
    asm.chk_dict[0].value = True
    asm.chk_dict[1].value = True
    assert "nbr, swir1" in app.wiz.summary.value and "2026_01" in app.wiz.summary.value
    app.wiz.go(1)
    assert "8 CPUs" in app.check.value and "100 GB" in app.check.value
    assert app.wiz.action.description.startswith("Assemble 2")
    asm._load_tab(1, 0, 0)                     # a tab loaded later is watched too
    asm.chk_dict["new"].value = True
    assert "red" in app.wiz.summary.value


def test_assemble_needs_a_choice_then_shows_the_result():
    asm = FakeAssembler(META)
    app = m2w.M2Wizard(asm, resources=RESOURCES)
    calls = []

    def start(ui):
        calls.append(ui)
        print("[SUMMARY] Assembly completed: 1 succeeded, 0 failed, 0 skipped, 0 manifest unconfirmed.")
    app.wiz.go(1)
    app.wiz.set_action(1, "Assemble", lambda: app.assemble(start=start))
    app.wiz.action.click()
    assert calls == [] and app.wiz.step == 1
    asm.chk_dict[0].value = True
    app.wiz.set_action(1, "Assemble", lambda: app.assemble(start=start))
    app.wiz.action.click()
    assert calls == [asm] and app.outcome == (1, 0, 0) and app.wiz.step == 3 and "1 of 1" in app.result.value


class RebuildingAssembler:
    """Like MosaicAssemblerUI: every _build_ui (Sync, new period) makes new widgets."""
    def __init__(self, years=None):
        self.requested_years = years or [2025]
        self.main_area = widgets.VBox()
        self.builds = 0

    def _load_tab(self, *args, **kwargs):
        pass

    def _build_ui(self):
        self.builds += 1
        self.chk_dict = {}
        metas = [{"period_key": "2025_01", "band": "red", "has_cog": True, "country_update": True},   # UPDATE
                 {"period_key": "2025_02", "band": "red", "has_cog": False, "has_chunks": True},      # READY
                 {"period_key": "2025_03", "band": "red", "has_cog": True}]                           # OK (edit mode)
        for i, meta in enumerate(metas):
            chk = widgets.Checkbox(value=False)
            chk._meta = meta
            self.chk_dict[i] = chk
        self._load_tab()
        sync = widgets.Button(description="sync")
        sync.on_click(lambda _b: self._build_ui())
        self.btn_refresh = sync
        pick = widgets.Button(description="pending")
        pick.on_click(lambda _b: __import__("M2_mosaic_ui").MosaicAssemblerUI._on_select_all(self, None))
        self.main_area.children = [widgets.VBox(list(self.chk_dict.values())), widgets.HBox([pick, sync])]


def _shown(app):
    return [w for w in app.wiz.pages[0].children]


def test_sync_puts_the_new_grid_on_screen_and_select_pending_picks_update_and_ready():
    from unittest.mock import patch
    import M2_mosaic_ui
    with patch.object(M2_mosaic_ui, "MosaicAssemblerUI", RebuildingAssembler),          patch.object(m2w, "Wizard", lambda *a, **k: _FakeWizard()):
        app = m2w.run_m2([2025])
    asm = app.assembler
    for _ in range(2):  # before and after Sync
        footer = _shown(app)[-1]
        grid = _shown(app)[-2]
        assert list(grid.children) == list(asm.chk_dict.values())  # what is shown is what is selected
        footer.children[0].click()                                   # Select pending
        assert [c.value for c in asm.chk_dict.values()] == [True, True, False]
        assert "2025_01" in app.wiz.summary_text and "2025_02" in app.wiz.summary_text
        bar = _shown(app)[0 if not hasattr(_shown(app)[0], "value") else 1]
        assert bar is app.years.widget and bar.children[-1] is asm.btn_refresh  # Sync sits in the period bar
        assert asm.btn_refresh not in footer.children
        asm.btn_refresh.click()                                      # Sync
    assert asm.builds == 3  # first build + 2 Syncs


class _FakeWizard:
    def __init__(self):
        self.pages = {}
        self.step = 0
        self.summary_text = ""
        self.details = widgets.Output()

    def set_page(self, i, *children):
        self.pages[i] = widgets.VBox(list(children))

    def set_summary(self, parts):
        self.summary_text = str(parts)

    def on_enter(self, *a):
        pass

    def set_action(self, *a):
        pass

    def run_in_cell(self, *a):
        pass

    def display(self):
        pass
