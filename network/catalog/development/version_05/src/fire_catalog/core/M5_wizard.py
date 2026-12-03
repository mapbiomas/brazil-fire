"""M5 in steps: choose (model, regions, periods) → plan → classify (live map) → next.

Reuses ``M5_classifier_ui.M5WorkplanUI`` (form, plan cards, tile map) and
``M5_classifier.run_m5_workplan`` inside the shared ``M_wizard.Wizard`` shell. The plan is
still saved in GCS, so scheduling and running can be done by different people.
"""
import contextlib
import io
from unittest import mock

import ipywidgets as widgets

from M_lang import L
from M_wizard import Wizard, estimate_html


def pending_jobs(plan, campaign=None):
    return [j for j in plan if j.get("status") in ("PENDING", "RUNNING") and j.get("enabled", True)
            and (not campaign or j.get("campaign", "") == campaign)]


def summary_parts(jobs):
    def short(values):
        values = sorted({str(v) for v in values if v})
        if not values:
            return L.W_NONE
        return ", ".join(values[:3]) + (f" +{len(values) - 3}" if len(values) > 3 else "")
    return [(L.W_JOBS, str(len(jobs))), (L.W_MODELS, short(j.get("model") for j in jobs)),
            (L.W_REGIONS, short(j.get("region") for j in jobs)), (L.W_PERIODS, short(j.get("period") for j in jobs))]


def plan_html(jobs, workers):
    if not jobs:
        return estimate_html(L.M5W_EMPTY, tone="warn")
    return estimate_html("⚙️ " + L.M5W_EST_HEAD.format(n=len(jobs), w=workers), L.M5W_EST_LINE, L.M5W_EST_DETAIL,
                         tone="warn" if len(jobs) > 40 else "ok")


def build_ui(years=None, periodicity_active=None):
    """M5WorkplanUI with its tabs built but not shown (the wizard shows the pieces)."""
    import M5_classifier_ui
    ui = M5_classifier_ui.M5WorkplanUI(years=years, periodicity_active=periodicity_active)
    with mock.patch.object(M5_classifier_ui, "display", lambda *a, **k: None):
        ui.display()
    return ui


class M5Wizard:
    def __init__(self, ui, workers=None, campaign=None, wizard=None):
        self.ui = ui
        self.workers = workers or 1
        self.campaign = campaign
        self.wiz = wizard or Wizard(getattr(L, "M5_HEADER_TITLE", "M5"), getattr(L, "M5_HEADER_SUBTITLE", ""),
                                    [L.W_STEP_CHOOSE, L.W_STEP_PLAN, L.W_STEP_CLASSIFY, L.W_STEP_NEXT_MODULE])
        tabs = list(getattr(ui, "tabs", widgets.Tab()).children)
        form = tabs[1] if len(tabs) > 1 else widgets.VBox()
        pending = tabs[2] if len(tabs) > 2 else widgets.VBox()
        tile_map = tabs[3] if len(tabs) > 3 else widgets.VBox()
        self.plan_card = widgets.HTML()
        self.run_out = widgets.Output()
        self.done = widgets.HTML()
        from M_wizard import YearRange
        self.years = YearRange(sorted(getattr(ui, "years", []) or []),
                               on_change=getattr(ui, "set_years", None))
        self.wiz.set_page(0, self.years.widget, form)
        sync = getattr(ui, "btn_sync", None)
        self.wiz.set_page(1, *(w for w in (sync, self.plan_card, pending) if w is not None))
        self.wiz.set_page(2, tile_map, self.run_out)
        self.wiz.set_page(3, self.done)
        self.wiz.on_enter(1, self.refresh)
        original = ui._refresh_ui

        def refresh_ui(*args, **kwargs):
            out = original(*args, **kwargs)
            self.refresh()
            return out
        ui._refresh_ui = refresh_ui
        self.refresh()

    def jobs(self):
        return pending_jobs(getattr(self.ui, "plan", []), self.campaign)

    def refresh(self):
        jobs = self.jobs()
        self.wiz.set_summary(summary_parts(jobs))
        self.plan_card.value = plan_html(jobs, self.workers)
        self.wiz.set_action(1, L.M5W_ACTION.format(n=len(jobs)), self.classify)

    def classify(self, run=None):
        if not self.jobs():
            self.refresh()
            return False
        if run is None:
            from M5_classifier import run_m5_workplan as run
        self.wiz.go(2)
        buffer = io.StringIO()
        with self.run_out, contextlib.redirect_stdout(buffer):
            run(progress_callback=getattr(self.ui, "_on_tile_progress", None), n_workers=self.workers)
        self.wiz.log(buffer.getvalue())
        self.done.value = estimate_html("✓ " + L.M5W_DONE)
        return True


    def run(self):
        """Start the heavy step from its own notebook cell (``ui_m5.run()``)."""
        return self.wiz.run()


def run_m5(years=None, periodicity_active=None, n_workers=None):
    """M5 in one cell: choose, check the plan, classify with the live map."""
    from M0_auth_config import CONFIG
    from M5_classifier import _auto_workers
    app = M5Wizard(build_ui(years, periodicity_active), workers=n_workers or _auto_workers(),
                   campaign=CONFIG.get("campaign"))
    app.wiz.run_in_cell("ui_m5.run()")
    app.wiz.display()
    return app
