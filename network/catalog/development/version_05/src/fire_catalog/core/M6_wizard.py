"""M6 in steps: what is ready → check → publish → dashboard.

Reuses ``M6_ui.M6WorkplanUI`` (cards to publish, finished, analytics, coverage) and
``M6_publisher.run_m6_publish`` inside the shared ``M_wizard.Wizard`` shell. One cell
replaces the old "interface" + "publish" pair.
"""
import contextlib
import io
from unittest import mock

import ipywidgets as widgets

from M_lang import L
from M_wizard import Wizard, chip_html, estimate_html, fmt_minutes

# Mosaic + stats + Earth Engine upload of one (model, region, period) group.
MINUTES_PER_GROUP = 2.0


def selected_groups(ui):
    return sorted(g for g, cb in getattr(ui, "_publish_checks", {}).items() if cb.value)


def summary_parts(groups):
    def short(values):
        values = sorted({str(v) for v in values if v})
        if not values:
            return L.W_NONE
        return ", ".join(values[:3]) + (f" +{len(values) - 3}" if len(values) > 3 else "")
    return [(L.W_GROUPS, str(len(groups))), (L.W_MODELS, short(g[0] for g in groups)),
            (L.W_REGIONS, short(g[1] for g in groups)), (L.W_PERIODS, short(g[2] for g in groups))]


def check_html(ui, groups, upload_gee=True):
    if not groups:
        return estimate_html(L.M6W_EMPTY, tone="warn")
    head = estimate_html("⏱️ " + L.M6W_EST_HEAD.format(time=fmt_minutes(len(groups) * MINUTES_PER_GROUP * 60), n=len(groups)),
                         L.M6W_EST_LINE if upload_gee else L.M6W_EST_LINE_NO_GEE, L.M6W_EST_DETAIL)
    steps = (("_mosaics", L.M6_BADGE_MOSAIC), ("_stats_done", L.M6_BADGE_STATS), ("_gee_assets", L.M6_BADGE_GEE))

    def chips(g):
        return " ".join(chip_html(label, "ok" if g in getattr(ui, attr, set()) else "new") for attr, label in steps)
    rows = "".join(f"<tr><td style='padding:2px 10px 2px 0'>{m}</td><td style='padding:2px 10px 2px 0'>{r}</td>"
                   f"<td style='padding:2px 10px 2px 0'>{p}</td><td>{chips((m, r, p, c))}</td></tr>"
                   for m, r, p, c in groups[:60])
    more = f"<div style='font-size:12px'>+{len(groups) - 60}</div>" if len(groups) > 60 else ""
    return (head + f"<div style='overflow-x:auto;margin-top:8px'><table style='font-size:12px;border-collapse:collapse'>"
            f"{rows}</table>{more}</div>")


def build_ui():
    """M6WorkplanUI with its tabs built but not shown (the wizard shows the pieces)."""
    import M6_ui
    ui = M6_ui.M6WorkplanUI()
    with mock.patch.object(M6_ui, "display", lambda *a, **k: None):
        ui.display()
    return ui


class M6Wizard:
    def __init__(self, ui, wizard=None):
        self.ui = ui
        self.wiz = wizard or Wizard(L.M6_HEADER_TITLE, getattr(L, "M6_HEADER_SUBTITLE", ""),
                                    [L.W_STEP_READY, L.W_STEP_CHECK, L.W_STEP_PUBLISH, L.W_STEP_DASHBOARD])
        self.upload_gee = widgets.Checkbox(value=True, description=L.M6W_GEE, indent=False)
        self.check = widgets.HTML()
        self.status = widgets.HTML()
        self.run_out = widgets.Output()
        dashboard = widgets.Tab(children=[ui.tab_finished, ui.tab_analytics, ui.tab_coverage])
        for i, title in enumerate((L.TAB_DONE, L.TAB_ANALYTICS, L.TAB_M6_COVERAGE)):
            dashboard.set_title(i, title)
        sync = getattr(ui, "btn_sync", None)
        self.wiz.set_page(0, *(w for w in (sync, ui.tab_to_publish) if w is not None))
        self.wiz.set_page(1, self.upload_gee, self.check)
        self.wiz.set_page(2, self.status, self.run_out)
        self.wiz.set_page(3, dashboard)
        self.wiz.on_enter(1, self.refresh)
        self.upload_gee.observe(lambda _c: self.refresh(), names="value")
        self._watch()
        self.refresh()

    def _watch(self):
        """Refresh when a card is (un)checked, also after the filters rebuild the cards."""
        original = self.ui._render_to_publish

        def render_and_watch(*args, **kwargs):
            out = original(*args, **kwargs)
            self._observe()
            return out
        self.ui._render_to_publish = render_and_watch
        self._observe()

    def _observe(self):
        for box in self.ui.tab_to_publish.children:
            if isinstance(box, widgets.Box) and not getattr(box, "_wizard_watched", False):
                box.observe(lambda _c: self._observe(), names="children")
                box._wizard_watched = True
        for cb in getattr(self.ui, "_publish_checks", {}).values():
            if not getattr(cb, "_wizard_watched", False):
                cb.observe(lambda _c: self.refresh(), names="value")
                cb._wizard_watched = True
        self.refresh()

    def refresh(self):
        groups = selected_groups(self.ui)
        self.wiz.set_summary(summary_parts(groups))
        self.check.value = check_html(self.ui, groups, self.upload_gee.value)
        self.wiz.set_action(1, L.M6W_ACTION.format(n=len(groups)), self.publish)
        return groups

    def publish(self, run=None):
        groups = selected_groups(self.ui)
        if not groups:
            self.refresh()
            return False
        if run is None:
            from M6_publisher import run_m6_publish as run
        self.wiz.go(2)
        self.status.value = estimate_html("⚙️ " + L.M6W_RUNNING.format(n=len(groups)))
        buffer = io.StringIO()
        with self.run_out, contextlib.redirect_stdout(buffer):
            run(upload_gee=self.upload_gee.value, groups=groups, ui=self.ui)
        self.wiz.log(buffer.getvalue())
        with contextlib.suppress(Exception), self.wiz.details:
            self.ui._refresh_all(force=True)  # the published groups move to the dashboard
        self.status.value = estimate_html("✓ " + L.M6W_DONE.format(n=len(groups)))
        return True  # move on to the dashboard


    def run(self):
        """Start the heavy step from its own notebook cell (``ui_m6.run()``)."""
        return self.wiz.run()


def run_m6():
    """M6 in one cell: choose what is ready, check, publish, see the dashboard."""
    app = M6Wizard(build_ui())
    app.wiz.run_in_cell("ui_m6.run()")
    app.wiz.display()
    return app
