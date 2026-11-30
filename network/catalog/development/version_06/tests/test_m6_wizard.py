"""M6 in steps: checked cards drive the summary; the main button publishes them and moves on."""
import sys
from pathlib import Path

import ipywidgets as widgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M6_wizard as m6w

G1 = ("training_007", "r1", "2026_01", "MONITOR_01")
G2 = ("training_007", "r2", "2026_01", "MONITOR_01")


class FakeUI:
    def __init__(self):
        self._publish_checks = {}
        self._mosaics, self._stats_done, self._gee_assets = {G1}, set(), set()
        self.tab_to_publish = widgets.VBox()
        self.tab_finished, self.tab_analytics, self.tab_coverage = widgets.VBox(), widgets.VBox(), widgets.VBox()
        self.btn_sync = widgets.Button()
        self.refreshed = 0
        self._render_to_publish()

    def _render_to_publish(self):
        self._publish_checks = {g: widgets.Checkbox(value=False) for g in (G1, G2)}
        self.tab_to_publish.children = [widgets.VBox(list(self._publish_checks.values()))]

    def _refresh_all(self, force=False):
        self.refreshed += 1


def test_summary_follows_checked_cards_also_after_rerender():
    ui = FakeUI()
    app = m6w.M6Wizard(ui)
    ui._publish_checks[G1].value = True
    assert m6w.selected_groups(ui) == [G1] and "r1" in app.wiz.summary.value
    ui._render_to_publish()
    ui._publish_checks[G2].value = True
    assert "r2" in app.wiz.summary.value and "r1" not in app.wiz.summary.value
    assert "Mosaic" in app.check.value


def test_publish_needs_a_card_then_runs_selection_and_moves_on():
    ui = FakeUI()
    app = m6w.M6Wizard(ui)
    calls = []

    def run(upload_gee=True, groups=None, ui=None):
        calls.append((upload_gee, groups))
    app.wiz.go(1)
    app.wiz.set_action(1, "Publish", lambda: app.publish(run=run))
    app.wiz.action.click()
    assert calls == [] and app.wiz.step == 1
    ui._publish_checks[G2].value = True
    app.upload_gee.value = False
    app.wiz.set_action(1, "Publish", lambda: app.publish(run=run))
    app.wiz.action.click()
    assert calls == [(False, [G2])] and ui.refreshed == 1 and app.wiz.step == 3
