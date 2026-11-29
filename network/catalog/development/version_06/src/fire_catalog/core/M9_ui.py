"""M9 in the notebook: promote one filtered image per period to PRE_PUBLIC.

One row per period with a dropdown of the (proposal, stage) images that exist. Periods
already promoted show where their copy came from and can be unpromoted. Promoting and
unpromoting ask for confirmation in place (Back / OK) before touching Earth Engine.
"""
import ipywidgets as widgets

from M_lang import L
from M_post_ui import PostUI, active_campaign
from M_theme import TOKENS
from M_ui_components import inline_confirm
import M9_promote as promote_mod


def option_label(proposal, stage):
    return f"{proposal} / {stage}"


class M9UI(PostUI):
    def __init__(self, campaign, grid=None, done=None):
        super().__init__(L.M9P_TITLE, L.M9P_SUBTITLE, campaign)
        self.rows_box = widgets.VBox()
        self.promote_btn = widgets.Button(description=L.M9P_PROMOTE, icon="upload", button_style="success")
        self.unpromote = widgets.SelectMultiple(options=[], description=L.M9P_UNPROMOTE,
                                                layout=widgets.Layout(width="300px", height="90px"))
        self.unpromote_btn = widgets.Button(description=L.M9P_UNPROMOTE, icon="trash", button_style="danger")
        self.actions = widgets.HBox([self.promote_btn, self.unpromote, self.unpromote_btn],
                                    layout=widgets.Layout(align_items="flex-start"))
        self.body.children = [self.rows_box, self.actions]
        self.choices = {}
        self.promote_btn.on_click(lambda b: inline_confirm(b, self.promote, container=self.actions))
        self.unpromote_btn.on_click(lambda b: inline_confirm(b, self.unpromote_selected, container=self.actions))
        if grid is not None:
            self.render(grid, done or {})

    def refresh(self):
        grid = promote_mod.candidates(self.campaign)
        done = promote_mod.promoted(self.campaign)
        self.render(grid, done)

    def render(self, grid, done):
        self.grid, self.done = grid, done
        self.choices, rows = {}, []
        for period, options in grid.items():
            if period in done:
                origin = done[period]
                rows.append(widgets.HTML(
                    f"<div style='padding:3px 0'><b>{period}</b> · <span style='color:{TOKENS['green-ink']}'>"
                    f"{L.M9P_PROMOTED}</span> <code>{option_label(origin.get('proposal'), origin.get('stage'))}</code></div>"))
                continue
            box = widgets.Dropdown(options=[(L.M9P_KEEP, None)] + [(option_label(*o), o) for o in options],
                                   value=None, description=period, layout=widgets.Layout(width="420px"))
            self.choices[period] = box
            rows.append(box)
        if not grid:
            rows = [widgets.HTML(f"<i>{L.M9P_NO_CANDIDATES}</i>")]
        self.rows_box.children = rows
        self.unpromote.options = sorted(done)
        warnings = promote_mod.sync_warnings(self.campaign, grid, done)
        if warnings:
            self.note(L.M9P_SYNC_WARN, ", ".join(warnings), "warn")

    def selections(self):
        return [(box.value[0], box.value[1], period) for period, box in sorted(self.choices.items()) if box.value]

    def _restore_actions(self):
        self.actions.children = (self.promote_btn, self.unpromote, self.unpromote_btn)

    def promote(self):
        self.clear()
        result = promote_mod.promote(self.campaign, self.selections())
        self.note(f"{sum(v == 'promoted' for v in result.values())} {L.M9P_PROMOTED}",
                  ", ".join(f"{k}: {v}" for k, v in sorted(result.items())), "ok")
        self._restore_actions()
        self.refresh()
        return result

    def unpromote_selected(self):
        self.clear()
        removed = promote_mod.unpromote(self.campaign, list(self.unpromote.value))
        self.note(L.M9P_UNPROMOTE, ", ".join(removed), "ok")
        self._restore_actions()
        self.refresh()
        return removed


def run_m9_ui(campaign=None):
    """Show the M9 interface for the active campaign (cell 0 must have run)."""
    ui = M9UI(campaign or active_campaign())
    ui.refresh()
    return ui.display()
