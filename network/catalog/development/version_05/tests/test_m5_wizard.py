"""M5 in steps: the summary counts the pending jobs; the main button classifies and moves on."""
import sys
from pathlib import Path

import ipywidgets as widgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M5_wizard as m5w


class FakeUI:
    def __init__(self):
        self.plan = []
        self.tabs = widgets.Tab(children=[widgets.VBox() for _ in range(4)])
        self.progress = []

    def _refresh_ui(self):
        pass

    def _on_tile_progress(self, *args):
        self.progress.append(args)


def job(region, status="PENDING", campaign="peru.monitor", **extra):
    return dict(model="training_007", region=region, period="2026_01", status=status, campaign=campaign, **extra)


def test_summary_counts_pending_jobs_of_the_campaign():
    ui = FakeUI()
    app = m5w.M5Wizard(ui, workers=4, campaign="peru.monitor")
    assert "0" in app.wiz.summary.value
    ui.plan = [job("r1"), job("r2", status="COMPLETED"), job("r3", campaign="other"), job("r4", enabled=False),
               job("r5", status="RUNNING")]
    ui._refresh_ui()
    assert [j["region"] for j in app.jobs()] == ["r1", "r5"]
    assert "r1, r5" in app.wiz.summary.value and "4" in app.plan_card.value


def test_classify_needs_jobs_then_runs_and_moves_on():
    ui = FakeUI()
    app = m5w.M5Wizard(ui, workers=2)
    calls = []

    def run(progress_callback=None, n_workers=None):
        calls.append(n_workers)
        progress_callback("tile", "done")
        print("classified")
    app.wiz.go(1)
    app.wiz.set_action(1, "Classify", lambda: app.classify(run=run))
    app.wiz.action.click()
    assert calls == [] and app.wiz.step == 1
    ui.plan = [job("r1")]
    app.wiz.set_action(1, "Classify", lambda: app.classify(run=run))
    app.wiz.action.click()
    assert calls == [2] and ui.progress == [("tile", "done")] and app.wiz.step == 3
