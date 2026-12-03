"""M2 in steps: choose mosaics → check → assemble → result.

Uses the existing assembler (``M2_mosaic_ui.MosaicAssemblerUI``) for the period × band
grid and ``start_mosaic_assembly`` for the COGs, inside the shared ``M_wizard.Wizard``
shell. One cell replaces the old "interface" + "trigger" pair.
"""
import contextlib
import io
import re

import ipywidgets as widgets

from M_lang import L
from M_wizard import Wizard, estimate_html, fmt_minutes
from M1_wizard import selected_items

# Rough minutes to download the chunks of one band, build the COG and upload it.
MINUTES_PER_BAND = 2.0
_SUMMARY = re.compile(r"Assembly completed: (\d+) succeeded, (\d+) failed, (\d+) skipped")


def summary_parts(items):
    def short(values, n=4):
        values = sorted({str(v) for v in values if v})
        if not values:
            return L.W_NONE
        return ", ".join(values[:n]) + (f" +{len(values) - n}" if len(values) > n else "")
    return [(L.W_MONTHS, short(m.get("period_key") for m in items)), (L.W_MOSAICS, short(m.get("mosaic") for m in items)),
            (L.W_BANDS, short([m.get("band") for m in items], 6)), (L.W_COGS, str(len(items)))]


def resources_line(resources, workers):
    cpu, _total, available, disk = resources
    gib = 1024 ** 3

    def g(value):
        return f"{value / gib:.0f} GB".replace(".", ",") if value is not None else "?"
    return L.M2W_RESOURCES.format(cpu=cpu or "?", ram=g(available), disk=g(disk), w=workers)


def check_html(items, resources=None, workers=1):
    if not items:
        return estimate_html(L.W_NOTHING_CHOSEN, tone="warn")
    seconds = -(-len(items) // max(1, workers)) * MINUTES_PER_BAND * 60
    detail = resources_line(resources, workers) if resources else ""
    return estimate_html("⏱️ " + L.M2W_EST_HEAD.format(time=fmt_minutes(seconds), n=len(items)), L.M2W_EST_LINE, detail)


def parse_summary(text):
    """(succeeded, failed, skipped) from the assembler's summary line, or None."""
    match = _SUMMARY.search(text or "")
    return tuple(int(x) for x in match.groups()) if match else None


class M2Wizard:
    def __init__(self, assembler, wizard=None, resources=None):
        self.assembler = assembler
        self.wiz = wizard or Wizard(L.M2_HEADER_TITLE, L.M2_HEADER_SUBTITLE,
                                    [L.W_STEP_CHOOSE_MOSAICS, L.W_STEP_CHECK, L.W_STEP_ASSEMBLE, L.W_STEP_RESULT],
                                    brand=False)  # no logo footer in M2
        self._resources = resources
        self.check = widgets.HTML()
        self.status = widgets.HTML()
        self.result = widgets.HTML()
        self.outcome = None
        self.wiz.set_page(1, self.check)
        self.wiz.set_page(2, self.status)
        self.wiz.set_page(3, self.result)
        self.wiz.on_enter(1, self.refresh)
        self.wiz.set_action(1, L.M2W_ACTION.format(n=0), self.assemble)
        self._watch_grid()

    def resources(self):
        if self._resources is None:
            from M2_mosaic_ui import detect_m2_resources
            self._resources = detect_m2_resources()
        return self._resources

    def workers(self, n):
        from M2_mosaic_ui import choose_m2_workers
        return choose_m2_workers(n, *self.resources()) if n else 1

    def _watch_grid(self):
        """Update the summary when a band is (un)checked, also in tabs loaded later."""
        original = self.assembler._load_tab

        def load_and_watch(*args, **kwargs):
            out = original(*args, **kwargs)
            self._observe_checks()
            return out
        self.assembler._load_tab = load_and_watch
        self._observe_checks()

    def _observe_checks(self):
        for chk in self.assembler.chk_dict.values():
            if not getattr(chk, "_wizard_watched", False):
                chk.observe(lambda _c: self.refresh(), names="value")
                chk._wizard_watched = True
        self.refresh()

    def refresh(self):
        items = selected_items(self.assembler)
        self.wiz.set_summary(summary_parts(items))
        if self.wiz.step == 1:  # resources are read only when the check is shown
            self.check.value = check_html(items, self.resources(), self.workers(len(items)))
        else:
            self.check.value = check_html(items)
        self.wiz.set_action(1, L.M2W_ACTION.format(n=len(items)), self.assemble)
        return items

    def assemble(self, start=None):
        items = selected_items(self.assembler)
        if not items:
            self.check.value = check_html(items)
            return False
        if start is None:
            from M2_mosaic_ui import start_mosaic_assembly as start
        self.wiz.go(2)
        self.status.value = estimate_html("⚙️ " + L.M2W_RUNNING.format(n=len(items)))
        buffer = io.StringIO()
        with self.wiz.details, contextlib.redirect_stdout(buffer):
            start(self.assembler)
        text = buffer.getvalue()
        self.wiz.log(text)
        self.outcome = parse_summary(text)
        ok, failed, skipped = self.outcome or (0, 0, 0)
        tone = "ok" if self.outcome and not failed and not skipped else ("warn" if self.outcome else "error")
        head = (L.M2W_RESULT.format(ok=ok, n=len(items), failed=failed, skipped=skipped) if self.outcome
                else L.M2W_NO_SUMMARY)
        self.result.value = estimate_html(("✓ " if tone == "ok" else "⚠ ") + head, L.M2W_NEXT_HINT, tone=tone)
        self.wiz.go(3)
        return False  # already moved to the result


    def run(self):
        """Start the heavy step from its own notebook cell (``ui_m2.run()``)."""
        return self.wiz.run()


def run_m2(years=None):
    """M2 in one cell: choose mosaics, check the estimate, assemble the COGs, see the result."""
    from M2_mosaic_ui import MosaicAssemblerUI
    from M_ui_components import PipelineStepUI
    from M_wizard import YearRange, default_years
    assembler = MosaicAssemblerUI(years=default_years(years))
    assembler._build_ui()
    app = M2Wizard(assembler)

    def show_grid():
        keep = [c for c in assembler.main_area.children
                if c is not None and not (isinstance(c, widgets.HTML) and "border-left:4px" in (c.value or "")[:600])]
        app.wiz.set_page(0, PipelineStepUI.get_status_css(), app.years.widget, *keep)

    def change_years(chosen):
        assembler.requested_years = chosen
        assembler._build_ui()
        show_grid()
        app._observe_checks()

    app.years = YearRange(assembler.requested_years, on_change=change_years)
    show_grid()
    app.wiz.run_in_cell("ui_m2.run()")
    app.wiz.display()
    return app
