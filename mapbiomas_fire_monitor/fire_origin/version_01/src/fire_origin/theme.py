"""Earthy light theme of the interface: same palette as the MapBiomas Fire catalog interfaces
(terracotta = main action, sage = done, mustard = waiting, sand = background and secondary buttons)."""
import ipywidgets as widgets

TOKENS = {
    "bg": "#f6f1e7", "surface": "#fffbf4", "ink": "#3b3228", "muted": "#7a6c5c", "line": "#e6dccb",
    "accent": "#c0643f", "accent-soft": "#f5e2d5", "accent-ink": "#9c4a2b",
    "green": "#5f8160", "green-soft": "#e2eadb", "green-ink": "#3f5c40",
    "warn": "#96702a", "warn-soft": "#f3e6c6", "sel": "#f0e7d8", "sky-soft": "#e3ebee", "shadow": "rgba(92, 70, 45, .12)",
}

_BUTTON = ".fo-root .jupyter-button, .fo-root .widget-button"

_CSS = """
.fo-root { %(vars)s
  background: var(--bg); color: var(--ink); padding: 12px 16px 14px; border-radius: 14px; border: 1px solid var(--line);
  box-shadow: 0 1px 3px var(--shadow); font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; box-sizing: border-box; }
.fo-root .widget-html, .fo-root .widget-label, .fo-root .widget-html-content { color: var(--ink); }
%(button)s { background: var(--sel) !important; color: var(--ink) !important; border: 1px solid var(--line) !important;
  border-radius: 8px !important; box-shadow: none !important; font-weight: 600; }
.fo-root .jupyter-button:hover:enabled { box-shadow: 0 1px 4px var(--shadow) !important; border-color: var(--muted) !important; }
.fo-root .jupyter-button.mod-success { background: var(--accent) !important; color: #fff !important; border-color: var(--accent) !important; }
.fo-root .jupyter-button.mod-info { background: var(--sky-soft) !important; }
.fo-root .jupyter-button:disabled { opacity: .55; }
.fo-root select { background: var(--surface) !important; color: var(--ink) !important; border: 1px solid var(--line) !important; border-radius: 7px !important; }
.fo-root select:focus { border-color: var(--accent) !important; outline: none; box-shadow: 0 0 0 2px var(--accent-soft); }
.fo-root .fo-log { font-family: ui-monospace, Consolas, monospace; font-size: 12px; }
.fo-root table.fo-matrix { border-collapse: separate; border-spacing: 3px; width: 100%%; }
.fo-root .fo-matrix th { font-size: 11px; font-weight: 700; color: var(--muted); text-align: center; padding: 2px 4px; }
.fo-root .fo-matrix td { text-align: center; font-size: 12.5px; padding: 6px 8px; border-radius: 8px; }
.fo-root .fo-matrix td.m { text-align: left; font-family: ui-monospace, Consolas, monospace; font-size: 13px; background: none; white-space: nowrap; }
.fo-root .fo-matrix .ok { background: var(--green-soft); border: 1px solid #c7d6c0; color: var(--green-ink); font-weight: 700; }
.fo-root .fo-matrix .wait { background: var(--warn-soft); border: 1px solid #e6d3a2; color: var(--warn); }
.fo-root .fo-matrix .none { background: var(--surface); border: 1px solid var(--line); color: #b3a690; }
.fo-root .fo-matrix .chg { display: inline-block; margin-left: 6px; padding: 0 8px; border-radius: 8px; background: var(--sel); color: var(--accent-ink); font-size: 11px; }
"""


def css():
    variables = " ".join(f"--{k}: {v};" for k, v in TOKENS.items())
    return _CSS % {"vars": variables, "button": _BUTTON}


def style_widget():
    return widgets.HTML(f"<style>{css()}</style>", layout=widgets.Layout(height="0px", margin="0"))


def header_html(title, badge):
    t = TOKENS
    return (f"<div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;width:100%;"
            f"padding:6px 2px 8px;border-bottom:1px solid {t['line']};margin-bottom:10px'>"
            f"<span style='font-weight:650;font-size:16px;padding-left:10px;border-left:4px solid {t['accent']}'>{title}</span>"
            f"<span style='padding:3px 12px;background:{t['accent-soft']};border:1px solid {t['accent']};border-radius:999px;"
            f"color:{t['accent-ink']};font-weight:700;font-size:12px'>{badge}</span></div>")


COLUMNS = [("1 hotspots", "1 · Focos"), ("2 events", "2 · Eventos"), ("2.1 table", "2.1 · Upload eventos"),
           ("3 TIFF", "3 · Trajetória"), ("3.1 raster", "3.1 · Upload trajetória"), ("4 product", "4 · Área queimada")]


def matrix_html(df):
    """Status grid: one row per month, one colored cell per step (green = OK, mustard = waiting, white = missing)."""
    head = "<th>mês</th>" + "".join(f"<th>{label}</th>" for _, label in COLUMNS)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for key, _label in COLUMNS:
            v = str(r.get(key, ""))
            if v.startswith("✅"):
                extra = v.replace("✅", "").strip()
                cells.append(f"<td class='ok'>OK{' · ' + extra if extra else ''}</td>")
            elif v == "?":
                cells.append("<td class='none' title='esta conta não lê o GEE'>n/d</td>")
            elif v.startswith("⏳"):
                cells.append("<td class='wait'>aguarda área queimada</td>")
            else:
                cells.append("<td class='none'>—</td>")
        chg = "<span class='chg'>alterado</span>" if r.get("changed") else ""
        rows.append(f"<tr><td class='m'>{r['month']}{chg}</td>{''.join(cells)}</tr>")
    return f"<table class='fo-matrix'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
