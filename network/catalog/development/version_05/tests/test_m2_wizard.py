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
