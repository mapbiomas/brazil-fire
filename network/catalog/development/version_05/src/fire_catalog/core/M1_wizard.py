"""M1 in steps: choose months → check → export → result.

Uses the existing dispatcher (``M1_export_ui.ExportDispatcherUI``) for the month grid and
``start_export`` for the exports, inside the shared ``M_wizard.Wizard`` shell. One cell
replaces the old "interface" + "trigger" pair.
"""
import contextlib
import io

import ipywidgets as widgets

from M_lang import L
from M_wizard import Wizard, chip_html, estimate_html, fmt_minutes

# Earth Engine runs several export tasks at once; one Sentinel-2 monthly mosaic takes a
# few minutes. Average used for the estimate until real timings are recorded.
MINUTES_PER_TASK = 3.0
PARALLEL_TASKS = 3


def selected_items(dispatcher):
    """Metadata of the checked rows of the month grid."""
    return [chk._meta for chk in dispatcher.chk_dict.values() if chk.value and hasattr(chk, "_meta")]


def summary_parts(items):
    def short(values):
        values = sorted(set(values))
        if not values:
            return L.W_NONE
        return ", ".join(values[:4]) + (f" +{len(values) - 4}" if len(values) > 4 else "")
    periods = [str(m.get("period_key") or m.get("period") or "") for m in items]
    mosaics = [str(m.get("mosaic", "")) for m in items]
    return [(L.W_MONTHS, short(periods)), (L.W_MOSAICS, short(mosaics)), (L.W_TASKS, str(len(items)))]


def estimate_seconds(n_tasks):
    rounds = -(-n_tasks // PARALLEL_TASKS) if n_tasks else 0
    return rounds * MINUTES_PER_TASK * 60


def check_html(items):
    if not items:
        return estimate_html(L.W_NOTHING_CHOSEN, tone="warn")
    head = estimate_html("⏱️ " + L.M1W_EST_HEAD.format(time=fmt_minutes(estimate_seconds(len(items))), n=len(items)),
                         L.M1W_EST_LINE, L.M1W_EST_DETAIL)
    rows = "".join(
        f"<tr><td>{m.get('period_key') or m.get('period')}</td><td>{m.get('mosaic')}</td><td>{m.get('band')}</td>"
        f"<td>{m.get('type')}</td><td>{chip_html('update' if m.get('update_pending') else 'new', 'run' if m.get('update_pending') else 'new')}</td></tr>"
        for m in items[:60])
    more = f"<div style='font-size:12px'>+{len(items) - 60}</div>" if len(items) > 60 else ""
    table = (f"<div style='overflow-x:auto;margin-top:8px'><table style='font-size:12px;border-collapse:collapse'>"
             f"<tr><th style='text-align:left;padding:2px 10px 2px 0'>{L.M1W_PERIOD}</th><th style='text-align:left;padding:2px 10px 2px 0'>Mosaic</th>"
             f"<th style='text-align:left;padding:2px 10px 2px 0'>{L.M1W_BAND}</th><th style='text-align:left;padding:2px 10px 2px 0'>{L.M1W_DESTINATION}</th><th></th></tr>"
             f"{rows}</table>{more}</div>")
    return head + table


class M1Wizard:
    def __init__(self, dispatcher, wizard=None):
        self.dispatcher = dispatcher
        self.wiz = wizard or Wizard(L.M1_HEADER_TITLE, L.M1_HEADER_SUBTITLE,
                                    [L.W_STEP_CHOOSE_MONTHS, L.W_STEP_CHECK, L.W_STEP_EXPORT, L.W_STEP_RESULT])
        self.check = widgets.HTML()
        self.progress = widgets.HTML()
        self.result = widgets.HTML()
        self.sent = None
        self.wiz.set_page(1, self.check)
        self.wiz.set_page(2, self.progress)
        self.wiz.set_page(3, self.result)
        self.wiz.on_enter(1, self.refresh)
        self.wiz.on_enter(2, self.refresh)
        self.wiz.set_action(1, L.M1W_ACTION.format(n=0), self.export)
        self._watch_grid()

    def _watch_grid(self):
        """Update the summary when a month is (un)checked, also in tabs loaded later."""
        original = self.dispatcher._load_tab

        def load_and_watch(*args, **kwargs):
            out = original(*args, **kwargs)
            self._observe_checks()
            return out
        self.dispatcher._load_tab = load_and_watch
        self._observe_checks()

    def _observe_checks(self):
        for chk in self.dispatcher.chk_dict.values():
            if not getattr(chk, "_wizard_watched", False):
                chk.observe(lambda _c: self.refresh(), names="value")
                chk._wizard_watched = True
        self.refresh()

    def refresh(self):
        items = selected_items(self.dispatcher)
        self.wiz.set_summary(summary_parts(items))
        self.check.value = check_html(items)
        self.wiz.set_action(1, L.M1W_ACTION.format(n=len(items)), self.export)
        return items

    def export(self, start=None):
        items = selected_items(self.dispatcher)
        if not items:
            self.check.value = check_html(items)
            return False
        if start is None:
            from M1_export_ui import start_export as start
        buffer = io.StringIO()
        with self.wiz.details, contextlib.redirect_stdout(buffer):
            sent = start(self.dispatcher)
        self.wiz.log(buffer.getvalue())
        self.sent = int(sent or 0)
        tone = "ok" if self.sent == len(items) else "warn"
        self.result.value = estimate_html("✓ " + L.M1W_RESULT.format(ok=self.sent, n=len(items)), L.M1W_NEXT_HINT, tone=tone)
        self.wiz.go(3)
        return False  # already moved to the result


    def run(self):
        """Start the heavy step from its own notebook cell (``ui_m1.run()``)."""
        return self.wiz.run()


def grid_children(dispatcher):
    """The dispatcher's tabs and footer, without its own header (the wizard has one)."""
    return [c for c in dispatcher.main_area.children
            if c is not None and not (isinstance(c, widgets.HTML) and "border-left:4px" in (c.value or "")[:600])]


def _drop(widget, target):
    """Take ``target`` out of every box under ``widget``."""
    kids = getattr(widget, "children", None)
    if not kids:
        return
    if target in kids:
        widget.children = tuple(c for c in kids if c is not target)
    for child in widget.children:
        _drop(child, target)


def period_bar(years, ui):
    """The From / to / All years bar with the UI's Sync button at its end (out of the footer)."""
    if not hasattr(years, "_base"):
        years._base = tuple(years.widget.children)
    button = getattr(ui, "btn_refresh", None)
    if button is None:
        return years.widget
    for child in ui.main_area.children:
        _drop(child, button)
    button.layout.margin = "0 0 0 auto"  # right end of the bar
    years.widget.children = years._base + (button,)
    return years.widget


def follow_rebuilds(ui, show):
    """Show the grid again each time the UI rebuilds itself (Sync, a new period).

    ``_build_ui`` makes new tabs, buttons and checkboxes; without this the wizard
    keeps showing the old ones, which no longer drive the selection.
    """
    original = ui._build_ui

    def rebuild(*args, **kwargs):
        out = original(*args, **kwargs)
        show()
        return out
    ui._build_ui = rebuild


def run_m1(years=None):
    """M1 in one cell: choose the period and months, check the estimate, export, see the result.

    ``years`` is only the period it opens with (default: the campaign's years); the
    From / to / All years bar above the grid changes it.
    """
    from M1_export_ui import ExportDispatcherUI
    from M_ui_components import PipelineStepUI
    from M_wizard import YearRange, default_years
    dispatcher = ExportDispatcherUI(years=default_years(years))
    dispatcher._build_ui()
    app = M1Wizard(dispatcher)

    def show_grid():
        app.wiz.set_page(0, PipelineStepUI.get_status_css(), period_bar(app.years, dispatcher),
                         *grid_children(dispatcher), dispatcher.log_output)
        app._observe_checks()

    def change_years(chosen):
        dispatcher.requested_years = chosen
        dispatcher._build_ui()

    app.years = YearRange(dispatcher.requested_years, on_change=change_years)
    follow_rebuilds(dispatcher, show_grid)
    show_grid()
    app.wiz.run_in_cell("ui_m1.run()")
    app.wiz.display()
    return app
