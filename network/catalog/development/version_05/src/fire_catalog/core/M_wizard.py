"""Step-by-step shell shared by the module interfaces (M1, M4, M5, M6).

Same pattern as the GIF Factory: numbered steps with Back / Next, a one-line summary
that is always visible, an estimate card before anything runs, one main button per step
(verb + number) and results as cards, with technical logs folded under "Details".

A module builds one ``Wizard`` and gives it one page per step::

    wiz = Wizard("M1 · Export images", "Sentinel-2 mosaics to GCS", ["Choose", "Check", "Run", "Result"])
    wiz.set_page(0, widgets.VBox([...]))
    wiz.on_enter(1, refresh_estimate)          # called every time step 1 opens
    wiz.set_action(1, "Export 10 mosaics", start_export)   # main button of step 1
    wiz.set_summary([("Months:", "2025_12, 2026_01"), ("Tasks:", "10")])
    wiz.display()

Only presentation lives here; the modules keep their own logic.
"""
import html

import ipywidgets as widgets

from M_lang import L
from M_theme import TOKENS, module_header_html, style_widget

_CSS = """
.fc-root .fc-steps { display: flex; flex-wrap: wrap; border: 1px solid var(--line); border-radius: 10px;
  overflow: hidden; background: var(--surface); }
.fc-root .fc-steps .widget-toggle-button { flex: 1 1 auto; border: 0 !important; border-right: 1px solid var(--line) !important;
  border-radius: 0 !important; background: transparent !important; color: var(--muted) !important; margin: 0 !important; }
.fc-root .fc-steps .widget-toggle-button.mod-active { background: var(--accent-soft) !important; color: var(--accent-ink) !important;
  font-weight: 650; }
.fc-root .fc-summary { border-left: 4px solid var(--green); background: var(--surface); border-radius: 0 10px 10px 0;
  padding: 6px 12px; font-size: 13px; box-shadow: 0 1px 3px var(--shadow); }
.fc-root .fc-card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; }
.fc-root .fc-card.fc-on { border-color: var(--green); box-shadow: 0 0 0 2px var(--green-soft); }
.fc-root .fc-nav { border-top: 1px solid var(--line); padding-top: 8px; margin-top: 6px; }
.fc-root .fc-cellhint { background: var(--green-soft); color: var(--green-ink); border: 1px solid var(--green);
  border-radius: 8px; padding: 6px 12px; font-size: 13px; font-weight: 600; }
.fc-root .fc-cellhint code { background: transparent; color: inherit; font-weight: 700; }
.fc-root .fc-hover { position: relative; display: block; cursor: help; }
.fc-root .fc-hover .fc-tip { display: none; position: absolute; right: 0; bottom: calc(100% + 8px); z-index: 10; width: 300px;
  background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: 10px; padding: 8px 12px;
  box-shadow: 0 4px 14px var(--shadow); font-size: 12px; line-height: 1.45; text-align: left; }
.fc-root .fc-hover:hover .fc-tip, .fc-root .fc-hover:focus .fc-tip { display: block; }
.fc-root .fc-tip ul { margin: 4px 0 0; padding-left: 16px; }
"""


def fmt_minutes(seconds):
    """'~35 min', '~1 h 20 min', '< 1 min'."""
    seconds = max(0, float(seconds or 0))
    if seconds < 60:
        return "< 1 min"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"~{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"~{hours} h" + (f" {rest} min" if rest else "")


def fmt_size(mb):
    mb = max(0, float(mb or 0))
    if mb >= 1024:
        return f"~{mb / 1024:.1f} GB".replace(".", ",")
    return f"~{mb:.0f} MB"


def chip_html(text, tone="pend"):
    """Status chip. tone: ok, run, queued, new, pend, fail (same names as the platform states)."""
    colors = {
        "ok": (TOKENS["green-soft"], TOKENS["green-ink"]), "run": (TOKENS["warn-soft"], TOKENS["warn"]),
        "queued": (TOKENS["sky-soft"], "#3f5d6b"), "new": (TOKENS["accent-soft"], TOKENS["accent-ink"]),
        "fail": (TOKENS["danger-soft"], TOKENS["danger"]), "pend": (TOKENS["surface"], TOKENS["muted"]),
    }
    bg, fg = colors.get(tone, colors["pend"])
    return (f"<span style='display:inline-flex;align-items:center;gap:5px;padding:1px 8px;border-radius:999px;"
            f"font-size:11px;font-weight:700;white-space:nowrap;background:{bg};color:{fg};border:1px solid {TOKENS['line']}'>"
            f"<span style='width:6px;height:6px;border-radius:50%;background:{fg}'></span>{html.escape(str(text))}</span>")


def summary_html(parts):
    """One line: [('Months:', '2025_12, 2026_01'), ('Tasks:', '10')]. Values are escaped."""
    if not parts:
        return ""
    body = " &nbsp;·&nbsp; ".join(f"<b>{html.escape(str(k))}</b> {html.escape(str(v))}" for k, v in parts)
    return f"<div class='fc-summary'>{body}</div>"


def estimate_html(headline, line="", detail="", tone="ok"):
    """Estimate card shown before running: headline (time), one sentence, small detail (volume, skipped)."""
    border = {"ok": TOKENS["green"], "warn": TOKENS["warn"], "error": TOKENS["danger"]}.get(tone, TOKENS["green"])
    bg = {"ok": TOKENS["green-soft"], "warn": TOKENS["warn-soft"], "error": TOKENS["danger-soft"]}.get(tone, TOKENS["green-soft"])
    return (f"<div style='border-left:4px solid {border};background:{bg};border-radius:0 10px 10px 0;padding:8px 12px;"
            f"color:{TOKENS['ink']}'><div style='font-size:15px;font-weight:700'>{html.escape(headline)}</div>"
            + (f"<div>{html.escape(line)}</div>" if line else "")
            + (f"<div style='font-size:12px;color:{TOKENS['muted']}'>{html.escape(detail)}</div>" if detail else "")
            + "</div>")


# Shared logos live in utils/_base/logos (single source); Colab reads them from main.
LOGO_BASE = "https://raw.githubusercontent.com/mapbiomas/brazil-fire/main/utils/_base/logos/"
FIRE_SITE = "https://fogo.mapbiomas.org/"
IPAM_SITE = "https://ipam.org.br/"
IPAM_LOGO = "variacoes/IPAM_Amazonia_30anos_white.png"  # white, shown on the IPAM green
IPAM_GREEN = "#00a653"


# Supporters shown after MapBiomas Fogo and IPAM: (file under LOGO_BASE, name, site or None, badge color or None, height px,
# name of an L string shown on hover or None). A supporter without a logo file is drawn as a wordmark:
# ("wordmark:<color>", name, site, ...), e.g. IAMap, whose logo is its name in bold dark green.
# A logo made for dark backgrounds sits on a small dark badge so it reads on the light theme.
SUPPORTERS = [
    ("wordmark:#09371b", "IAMap", "https://iamap.org.br/", None, 17, "BRAND_IAMAP_TITLE"),
    ("partners/EcoStage_for_dark_bg.png", "EcoStage", "https://ecostage.com.br/", "#33373a", 18, None),
    ("partners/Google.png", "Google", None, None, 20, "BRAND_GOOGLE_TOOLS"),
]


def _logo(file, name, site=None, badge=None, height=20, hover=None):
    if file.startswith("wordmark:"):
        color = file.split(":", 1)[1]
        title = getattr(L, hover, name) if hover else name  # a wordmark's hover is a plain tooltip
        img = (f"<span style='display:block;font:800 {height}px/1 Nunito,Montserrat,\"Segoe UI\",system-ui,sans-serif;"
               f"letter-spacing:-.01em;color:{color};opacity:.9'>{html.escape(name)}</span>")
        if site:
            return f"<a href='{site}' target='_blank' rel='noopener' title='{html.escape(title)}' style='text-decoration:none'>{img}</a>"
        return f"<span title='{html.escape(title)}'>{img}</span>"
    img = f"<img src='{LOGO_BASE}{html.escape(file)}' alt='{html.escape(name)}' style='height:{height}px;display:block;opacity:.85'>"
    if badge:
        img = f"<span style='display:block;background:{badge};border-radius:6px;padding:4px 8px'>{img}</span>"
    if site:
        return f"<a href='{site}' target='_blank' rel='noopener' title='{html.escape(name)}'>{img}</a>"
    if hover:
        head, _, items = str(getattr(L, hover, name)).partition(": ")
        tip = (f"<b>{html.escape(head)}</b><ul>"
               + "".join(f"<li>{html.escape(x.strip())}</li>" for x in items.split(" · ") if x.strip()) + "</ul>")
        return f"<span class='fc-hover' tabindex='0' aria-label='{html.escape(name)}'>{img}<span class='fc-tip'>{tip}</span></span>"
    return f"<span title='{html.escape(name)}'>{img}</span>"


def brand_footer_html():
    """Small footer: IPAM and the MapBiomas Fire logo (UI language), linking to their sites, then the supporters."""
    logo = getattr(L, "BRAND_LOGO_FILE", "MapBiomas_Fire_EN.png")
    name = getattr(L, "BRAND_FIRE_NAME", "MapBiomas Fire")
    ipam = getattr(L, "BRAND_IPAM_TITLE", "IPAM")
    sep = f"<span style='width:1px;height:18px;background:{TOKENS['line']}'></span>"
    support = "".join(_logo(*s) for s in SUPPORTERS)
    return (f"<div class='fc-brand' style='display:flex;justify-content:flex-end;align-items:center;flex-wrap:wrap;"
            f"gap:14px;margin-top:6px'>"
            + _logo(IPAM_LOGO, ipam, IPAM_SITE, IPAM_GREEN, 20) + sep
            + _logo(logo, name, FIRE_SITE, None, 26)
            + (sep + f"<span style='font-size:11px;color:{TOKENS['muted']}'>{html.escape(getattr(L, 'BRAND_SUPPORT', 'Support'))}</span>"
               + support if support else "")
            + "</div>")


def card_html(title, body="", chip=None, selected=False):
    """Result or choice card (title, optional chip, small body text)."""
    top = f"<b>{html.escape(str(title))}</b>" + (f" {chip}" if chip else "")
    cls = "fc-card fc-on" if selected else "fc-card"
    small = f"<div style='font-size:12px;color:{TOKENS['muted']}'>{body}</div>" if body else ""
    return f"<div class='{cls}'>{top}{small}</div>"


def cell_hint_html(label, call):
    """'▶ Run the next cell: ui_m2.run()' next to Back, where the button used to be."""
    text = getattr(L, "W_RUN_IN_CELL", "To {action}, run the next cell").format(action=label[:1].lower() + label[1:])
    return (f"<div class='fc-cellhint'>▶ {html.escape(text)}: <code>{html.escape(call)}</code></div>")


def sensor_year_bounds(sensors=None, now=None):
    """(first, last) year the campaign's sensors cover: Landsat 1985, Sentinel-2 2019… up to this year."""
    import datetime
    from M0_auth_config import GLOBAL_OPTS, get_sensor_start_year
    if sensors is None:
        sensors = (GLOBAL_OPTS or {}).get("SENSOR") or ["landsat"]
    if isinstance(sensors, str):
        sensors = [sensors]
    try:
        first = min(get_sensor_start_year(str(s).lower()) for s in sensors)
    except ValueError:  # sensor without a known start year
        first = 1985
    return first, (now or datetime.datetime.now()).year


def default_years(years=None, bounds=None):
    """Years a module opens with: the ones given in the cell, else the campaign's, else the last two."""
    first, last = bounds or sensor_year_bounds()
    if years:
        from M0_auth_config import resolve_years
        return sorted(resolve_years(years))
    try:
        from M0_auth_config import CONFIG
        campaign = list((CONFIG or {}).get("campaign_years") or [])
    except Exception:
        campaign = []
    chosen = [y for y in campaign if first <= y <= last] or list(range(max(first, last - 1), last + 1))
    return sorted(chosen)


_YEARS_CSS = """
.fc-root .fc-years { display:flex; align-items:center; gap:8px; flex-wrap:wrap; background:var(--surface);
  border:1px solid var(--line); border-radius:10px; padding:8px 12px; margin:4px 0 8px; }
.fc-root .fc-years .fc-years-label { font-size:11px; font-weight:700; letter-spacing:.06em; color:var(--muted);
  text-transform:uppercase; margin-right:6px; }
.fc-root .fc-years select { border-radius:8px !important; }
"""


class YearRange:
    """'Years  From [2019] to [2026]  [All years]' — the period a module shows.

    ``on_change(years)`` receives the ascending list of years each time the range changes.
    The range is the sensor's (Landsat 1985…, Sentinel-2 2019…) up to the current year.
    """

    def __init__(self, years, on_change=None, bounds=None):
        self.first, self.last = bounds or sensor_year_bounds()
        years = sorted(years) or [self.last]
        options = list(range(self.last, self.first - 1, -1))
        layout = widgets.Layout(width="96px")
        self.start = widgets.Dropdown(options=options, value=min(max(years[0], self.first), self.last), layout=layout)
        self.end = widgets.Dropdown(options=options, value=min(max(years[-1], self.first), self.last), layout=layout)
        self.all = widgets.Button(description=getattr(L, "W_YEARS_ALL", "All years"), layout=widgets.Layout(width="auto"))
        self.info = widgets.HTML()
        self._on_change = on_change
        self._busy = False
        self.start.observe(lambda _c: self._changed("start"), names="value")
        self.end.observe(lambda _c: self._changed("end"), names="value")
        self.all.on_click(lambda _b: self.set_range(self.first, self.last))
        label = lambda text: widgets.HTML(f"<b>{html.escape(text)}</b>")
        self.widget = widgets.HBox([
            widgets.HTML(f"<style>{_YEARS_CSS}</style><span class='fc-years-label'>"
                         f"{html.escape(getattr(L, 'W_YEARS', 'Years'))}</span>"),
            label(getattr(L, "W_YEARS_FROM", "From")), self.start,
            label(getattr(L, "W_YEARS_TO", "to")), self.end, self.all, self.info])
        self.widget.add_class("fc-years")
        self._show_info()

    @property
    def years(self):
        return list(range(self.start.value, self.end.value + 1))

    def set_range(self, start, end):
        self._busy = True
        try:
            self.start.value, self.end.value = start, end
        finally:
            self._busy = False
        self._changed(None)

    def _changed(self, which):
        if self._busy:
            return
        if self.start.value > self.end.value:  # keep From <= To, moving the other end
            self._busy = True
            try:
                if which == "start":
                    self.end.value = self.start.value
                else:
                    self.start.value = self.end.value
            finally:
                self._busy = False
        self._show_info()
        if self._on_change:
            self._on_change(self.years)

    def _show_info(self):
        n = len(self.years)
        text = getattr(L, "W_YEARS_COUNT", "{n} year(s) · sensor range {first}–{last}")
        self.info.value = (f"<span style='font-size:12px;color:{TOKENS['muted']}'>"
                           f"{html.escape(text.format(n=n, first=self.first, last=self.last))}</span>")


class Wizard:
    """Header, step bar, live summary, one page per step and Back / Next / main action."""

    def __init__(self, title, subtitle, steps, badge_label=None, badge_value=None, brand=True):
        """``brand=False`` hides the logo footer (IPAM, MapBiomas Fire, supporters)."""
        from M_theme import campaign_label
        self.steps = list(steps)
        self.pages = [widgets.VBox() for _ in self.steps]
        self._enter = {}
        self._actions = {}
        self.header = widgets.HTML(module_header_html(title, subtitle, badge_label or L.LABEL_PROJECT,
                                                      badge_value or campaign_label()))
        self.stepper = widgets.ToggleButtons(options=[(f"{i + 1} · {s}", i) for i, s in enumerate(self.steps)],
                                             value=0, style={"button_width": "auto"})
        self.stepper.add_class("fc-steps")
        self.summary = widgets.HTML()
        self.back = widgets.Button(description=L.BACK, icon="arrow-left")
        self.next = widgets.Button(icon="arrow-right", button_style="primary", layout=widgets.Layout(width="auto"))
        self.action = widgets.Button(button_style="success", layout=widgets.Layout(width="auto"))
        # Heavy work runs from its own notebook cell (``app.run()``): a widget callback does not
        # keep Colab busy, loses its output and the runtime goes idle after hours.
        self.cell_hint = widgets.HTML()
        self.cell_call = None
        self.details = widgets.Output()
        self.details_box = widgets.Accordion(children=[self.details])
        self.details_box.set_title(0, getattr(L, "DETAILS", "Details"))
        self.details_box.selected_index = None
        nav = widgets.HBox([self.back, widgets.HTML(layout=widgets.Layout(flex="1")), self.cell_hint, self.action, self.next])
        nav.add_class("fc-nav")
        self.root = widgets.VBox([style_widget(), widgets.HTML(f"<style>{_CSS}</style>"), self.header, self.stepper,
                                  self.summary, *self.pages, nav, self.details_box,
                                  *([widgets.HTML(brand_footer_html())] if brand else [])])
        self.root.add_class("fc-root")
        self.stepper.observe(lambda _c: self._show(), names="value")
        self.back.on_click(lambda _b: self.go(self.stepper.value - 1))
        self.next.on_click(lambda _b: self.go(self.stepper.value + 1))
        self.action.on_click(lambda _b: self._run_action())
        self._show()

    # configuration
    def set_page(self, index, *children):
        self.pages[index].children = tuple(children)

    def on_enter(self, index, callback):
        self._enter[index] = callback

    def set_action(self, index, label, callback, then_next=True):
        """Main action of a step (verb + number). ``then_next`` moves on after it runs.

        With ``run_in_cell(call)`` set, the step shows which cell to run instead of a button.
        """
        self._actions[index] = (label, callback, then_next)
        if index == self.stepper.value:
            self._show(run_enter=False)

    def run_in_cell(self, call):
        """Heavy actions start from the next notebook cell (``call``, e.g. ``ui_m2.run()``)."""
        self.cell_call = call
        self._show(run_enter=False)

    def run(self):
        """Run the main action from a notebook cell, so Colab stays busy while it works."""
        if not self._actions:
            print(getattr(L, "W_RUN_NOTHING", "Nothing to run here."))
            return None
        index = min(self._actions)
        label, callback, then_next = self._actions[index]
        print(f"▶ {label}")
        self.action.disabled = True
        try:
            result = callback()
        finally:
            self.action.disabled = False
        if result is False:
            print("⚠ " + getattr(L, "W_RUN_EMPTY", "Nothing selected: choose in the interface above, then run this cell again."))
            self.go(index)
            return result
        if then_next:
            self.go(index + 1)
        print("✓ " + getattr(L, "W_RUN_DONE", "Done. The result is in the interface above."))
        return result

    def set_summary(self, parts):
        self.summary.value = summary_html(parts)

    def log(self, message):
        """Technical line, folded under Details."""
        with self.details:
            print(message)

    # navigation
    @property
    def step(self):
        return self.stepper.value

    def go(self, index):
        if 0 <= index < len(self.steps):
            self.stepper.value = index

    def _show(self, run_enter=True):
        index = self.stepper.value
        for i, page in enumerate(self.pages):
            page.layout.display = "" if i == index else "none"
        self.back.disabled = index == 0
        last = index == len(self.steps) - 1
        action = self._actions.get(index)
        by_cell = bool(action and self.cell_call)
        self.action.layout.display = "" if action and not by_cell else "none"
        self.cell_hint.layout.display = "" if by_cell else "none"
        if action:
            self.action.description = action[0]
        if by_cell:
            self.cell_hint.value = cell_hint_html(action[0], self.cell_call)
        self.next.layout.display = "none" if (last or action) else ""
        if not last:
            self.next.description = f"{getattr(L, 'NEXT', 'Next')}: {self.steps[index + 1]}"
        if run_enter and index in self._enter:
            self._enter[index]()

    def _run_action(self):
        label, callback, then_next = self._actions[self.stepper.value]
        self.action.disabled = True
        try:
            result = callback()
        finally:
            self.action.disabled = False
        if then_next and result is not False:
            self.go(self.stepper.value + 1)

    def display(self):
        from IPython.display import display
        display(self.root)
        return self
