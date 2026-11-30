"""Pieces shared by the M7, M8 and M9 notebook interfaces (v06).

Each interface reads the active campaign from M0 (``CONFIG['campaign_id']``), uses the
module header and tokens of ``M_theme`` and writes its log under the controls. Nothing
here touches Earth Engine on import.
"""
import html

import ipywidgets as widgets

from M_lang import L
from M_theme import TOKENS, module_header_html, note_html, style_widget

DEFAULT_PROPOSAL = "propuesta_a"  # same default as the Code Editor scripts


def active_campaign():
    """Campaign object of the session started by cell 0."""
    from M0_auth_config import CONFIG
    from M_campaigns import get_campaign
    campaign_id = CONFIG.get("campaign_id")
    if not campaign_id:
        raise RuntimeError("Run cell 0 (Install, then Connect) first.")
    return get_campaign(campaign_id)


def campaign_badge(campaign):
    return f"{campaign.country.replace('_', ' ').title()} · {campaign.campaign}"


class PostUI:
    """Root box with header, controls area and log, in the catalog theme."""

    def __init__(self, title, subtitle, campaign):
        self.campaign = campaign
        self.header = widgets.HTML(module_header_html(title, subtitle, L.LABEL_PROJECT, campaign_badge(campaign)))
        self.body = widgets.VBox()
        self.output = widgets.Output()
        self.notes = []  # (title, text, tone) of every note shown, newest last
        self.root = widgets.VBox([style_widget(), self.header, self.body, self.output])
        self.root.add_class("fc-root")

    def note(self, title, text="", tone="info"):
        self.notes.append((title, text, tone))
        with self.output:
            from IPython.display import HTML, display
            display(HTML(note_html(html.escape(str(title)), html.escape(str(text)), tone)))

    def clear(self):
        self.output.clear_output()
        self.notes = []

    def display(self):
        from IPython.display import display
        display(self.root)
        return self


def proposal_box(value=DEFAULT_PROPOSAL, options=None):
    """Text box (new proposal) or dropdown (existing ones) for the proposal name."""
    layout = widgets.Layout(width="260px")
    if options:
        return widgets.Dropdown(options=options, value=value if value in options else options[0],
                                description=L.PP_PROPOSAL, layout=layout)
    return widgets.Text(value=value, description=L.PP_PROPOSAL, layout=layout)


def filters_html(filters):
    """Small table with the filter parameters taken from the campaign file."""
    rows = "".join(
        f"<tr><td style='padding:1px 10px 1px 0;color:{TOKENS['muted']}'>{html.escape(k)}</td>"
        f"<td><code>{html.escape(str(v))}</code></td></tr>" for k, v in filters.items())
    return (f"<details><summary style='color:{TOKENS['muted']};font-size:12px'>{L.M7F_FILTERS_USED}</summary>"
            f"<table style='font-size:12px;margin:4px 0 6px'>{rows}</table></details>")


def results_html(items, keys):
    """List of dicts as a compact table (plan or results)."""
    if not items:
        return ""
    head = "".join(f"<th style='text-align:left;padding:2px 10px 2px 0'>{html.escape(k)}</th>" for k in keys)
    body = "".join("<tr>" + "".join(f"<td style='padding:1px 10px 1px 0'>{html.escape(str(i.get(k, '')))}</td>"
                                    for k in keys) + "</tr>" for i in items)
    return f"<table style='font-size:12px;color:{TOKENS['ink']}'><tr>{head}</tr>{body}</table>"
