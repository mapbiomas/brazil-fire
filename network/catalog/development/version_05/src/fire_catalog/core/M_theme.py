"""Earthy light theme for the catalog interfaces.

Same palette as the GIF Factory, the showcase and the repository map. Colors are
CSS variables on ``.fc-root``; each one has a role:
terracotta = main action and current step, sage = done/selected, mustard =
attention (update, running), sand = background and secondary buttons, sky = info.
"""
import ipywidgets as widgets

TOKENS = {
    "bg": "#f6f1e7", "surface": "#fffbf4", "ink": "#3b3228", "muted": "#7a6c5c", "line": "#e6dccb",
    "accent": "#c0643f", "accent-soft": "#f5e2d5", "accent-ink": "#9c4a2b",
    "green": "#5f8160", "green-soft": "#e2eadb", "green-ink": "#3f5c40",
    "warn": "#96702a", "warn-soft": "#f3e6c6",
    "danger": "#a33b2b", "danger-soft": "#f6dcd5",
    "sel": "#f0e7d8", "sky": "#7f9cab", "sky-soft": "#e3ebee",
    "shadow": "rgba(92, 70, 45, .12)",
}

# Colors for text written by code (logs, inline HTML), by message type.
LOG_COLORS = {
    "ERROR": TOKENS["danger"],
    "WARNING": TOKENS["warn"],
    "SUCCESS": TOKENS["green"],
    "INFO": "#4f6f7d",
    "DEFAULT": TOKENS["ink"],
}

_BUTTON = ".fc-root .jupyter-button, .fc-root .widget-button, .fc-root .widget-toggle-button"

_CSS = """
.fc-root { %(vars)s
  background: var(--bg); color: var(--ink); padding: 12px 16px 14px; border-radius: 14px;
  border: 1px solid var(--line); box-shadow: 0 1px 3px var(--shadow);
  font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; box-sizing: border-box; }
.fc-root .widget-html, .fc-root .widget-label, .fc-root .widget-html-content, .fc-root .widget-label-basic
  { color: var(--ink); }
.fc-root h2, .fc-root h3, .fc-root h4 { color: var(--ink); font-weight: 650; letter-spacing: .1px; }
.fc-root .fc-title h3 { margin: 2px 0 0; padding-left: 10px; border-left: 4px solid var(--accent); font-size: 17px; }
.fc-root .fc-desc p { color: var(--muted); margin: 4px 0 8px; }

%(button)s { background: var(--sel) !important; color: var(--ink) !important; border: 1px solid var(--line) !important;
  border-radius: 8px !important; box-shadow: none !important; }
.fc-root .jupyter-button:hover:enabled, .fc-root .widget-toggle-button:hover:enabled
  { box-shadow: 0 1px 4px var(--shadow) !important; border-color: var(--muted) !important; }
.fc-root .jupyter-button.mod-success { background: var(--accent) !important; color: #fff !important;
  border-color: var(--accent) !important; font-weight: 600; }
.fc-root .jupyter-button.mod-primary { background: var(--green) !important; color: #fff !important;
  border-color: var(--green) !important; font-weight: 600; }
.fc-root .jupyter-button.mod-info { background: var(--sky-soft) !important; color: var(--ink) !important;
  border-color: var(--sky) !important; }
.fc-root .jupyter-button.mod-warning { background: var(--warn-soft) !important; color: var(--ink) !important;
  border-color: var(--warn) !important; }
.fc-root .jupyter-button.mod-danger { background: var(--danger) !important; color: #fff !important;
  border-color: var(--danger) !important; }
.fc-root .widget-toggle-button.mod-active { background: var(--green-soft) !important;
  border-color: var(--green) !important; color: var(--ink) !important; font-weight: 600; }
.fc-root .jupyter-button:disabled { opacity: .55; }

.fc-root input, .fc-root select, .fc-root textarea { background: var(--surface) !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; border-radius: 7px !important; }
.fc-root input:focus, .fc-root select:focus, .fc-root textarea:focus { border-color: var(--accent) !important;
  outline: none; box-shadow: 0 0 0 2px var(--accent-soft); }
.fc-root .progress-bar, .fc-root .widget-progress .progress-bar { background-color: var(--accent) !important; }
.fc-root .progress, .fc-root .widget-progress .progress { background: var(--sel) !important; border-radius: 6px; }
.fc-root .lm-TabBar-tab, .fc-root .p-TabBar-tab { background: var(--bg) !important; color: var(--ink) !important;
  border-color: var(--line) !important; }
.fc-root .lm-TabBar-tab.lm-mod-current, .fc-root .p-TabBar-tab.p-mod-current { background: var(--surface) !important;
  border-top: 2px solid var(--accent) !important; color: var(--accent-ink) !important; }
.fc-root code { background: var(--sel); border-radius: 4px; padding: 0 4px; }
.fc-root details summary { cursor: pointer; }

/* Status matrix (M1, M2, M5, M6) */
.fc-root .mfm-ok     { background: var(--green-soft) !important; border: 1px solid #c7d6c0 !important; }
.fc-root .mfm-run    { background: var(--warn-soft) !important; border: 1px solid #e6d3a2 !important; }
.fc-root .mfm-update { background: var(--warn-soft) !important; border: 1px solid #e6d3a2 !important; }
.fc-root .mfm-update span { color: var(--warn) !important; }
.fc-root .mfm-null   { background: var(--surface) !important; border: 1px solid var(--line) !important; }
.fc-root .mfm-hdr    { font-size: 11px; font-weight: 700; color: var(--muted); text-align: center; }
"""


def css():
    variables = " ".join(f"--{key}: {value};" for key, value in TOKENS.items())
    return _CSS % {"vars": variables, "button": _BUTTON}


def style_widget():
    """Invisible <style> block to place inside the interface root."""
    return widgets.HTML(f"<style>{css()}</style>", layout=widgets.Layout(height="0px", margin="0"))


def note_html(title, text="", tone="info"):
    """Card with a colored left border (tone: info, ok, warn, error)."""
    color = {"ok": TOKENS["green"], "warn": TOKENS["warn"], "error": TOKENS["danger"]}.get(tone, TOKENS["sky"])
    body = f"<div style='font-size:13px;color:{TOKENS['muted']};margin-top:2px'>{text}</div>" if text else ""
    return (f"<div style='border-left:4px solid {color};padding:6px 12px;margin:4px 0;"
            f"background:{TOKENS['surface']};border-radius:0 8px 8px 0;font-size:14px;color:{TOKENS['ink']}'>"
            f"<b>{title}</b>{body}</div>")


def campaign_label():
    """Short name of the active campaign (country · campaign) for module headers."""
    try:
        from M0_auth_config import CONFIG
        country, campaign = CONFIG.get("country"), CONFIG.get("campaign")
    except Exception:
        country = campaign = None
    parts = [str(p).replace("_", " ").title() if i == 0 else str(p) for i, p in enumerate([country, campaign]) if p]
    return " · ".join(parts) or "MapBiomas Fogo"


def module_header_html(title, subtitle="", badge_label="", badge_value=""):
    """Header shared by the module interfaces: title, subtitle and the campaign badge."""
    t = TOKENS
    sub = (f"<span style='color:{t['muted']};font-size:12px'>{subtitle}</span>") if subtitle else ""
    badge = ""
    if badge_value:
        badge = (f"<div style='display:flex;align-items:center;gap:8px;padding:3px 12px;background:{t['accent-soft']};"
                 f"border:1px solid {t['accent']};border-radius:999px'>"
                 f"<span style='color:{t['accent-ink']};font-size:10px;font-weight:700;text-transform:uppercase;"
                 f"letter-spacing:.4px'>{badge_label}</span>"
                 f"<span style='color:{t['accent-ink']};font-weight:700;font-size:12px'>{badge_value}</span></div>")
    return (f"<div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;"
            f"width:100%;padding:6px 2px 8px;border-bottom:1px solid {t['line']};margin-bottom:10px'>"
            f"<div style='display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;padding-left:10px;"
            f"border-left:4px solid {t['accent']}'>"
            f"<span style='font-weight:650;font-size:16px;color:{t['ink']}'>{title}</span>{sub}</div>{badge}</div>")
