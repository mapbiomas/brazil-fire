"""M8 in the notebook: export the burned-area table and compare the filter stages.

Pick the proposal and the stages, start the CSV export (GCS by default) and, once the
task is done, read the CSV back and see per period how much each filter removed from ft00.
"""
import ipywidgets as widgets

from M_lang import L
from M_post_ui import DEFAULT_PROPOSAL, PostUI, active_campaign, proposal_box
import M7_filters as filters_mod
import M8_stats as stats


class M8UI(PostUI):
    def __init__(self, campaign, proposals=None):
        super().__init__(L.M8S_TITLE, L.M8S_SUBTITLE, campaign)
        proposals = list(proposals or [])
        self.proposal = proposal_box(proposals[0] if proposals else DEFAULT_PROPOSAL, proposals or None)
        self.stages = widgets.SelectMultiple(options=list(filters_mod.STAGES), value=tuple(filters_mod.STAGES),
                                             description=L.M8S_STAGES, layout=widgets.Layout(width="260px", height="90px"))
        self.target = widgets.ToggleButtons(options=["GCS", "DRIVE", "BOTH"], value="GCS", description=L.M8S_TARGET)
        self.export_btn = widgets.Button(description=L.M8S_EXPORT, icon="play", button_style="success")
        self.compare_btn = widgets.Button(description=L.M8S_COMPARE, icon="table", button_style="info")
        if not proposals:
            self.note(L.PP_NO_PROPOSALS, tone="warn")
        self.body.children = [
            widgets.HBox([self.proposal, self.stages]),
            self.target,
            widgets.HBox([self.export_btn, self.compare_btn]),
        ]
        self.export_btn.on_click(lambda _: self.export())
        self.compare_btn.on_click(lambda _: self.compare())

    def export(self):
        self.clear()
        table, skipped = stats.build_table(self.campaign, self.proposal.value, stages=list(self.stages.value))
        tasks = stats.export_table(self.campaign, self.proposal.value, table, target=self.target.value)
        self.note(f"{len(tasks)} {L.PP_STARTED}", stats.csv_prefix(self.campaign, self.proposal.value) + ".csv", "ok")
        if skipped:
            self.note(L.M8S_SKIPPED, ", ".join(skipped), "warn")
        return tasks

    def compare(self):
        self.clear()
        try:
            frame = stats.read_csv(self.campaign, self.proposal.value)
        except FileNotFoundError:
            self.note(L.M8S_NO_CSV, tone="warn")
            return None
        summary = stats.stage_summary(frame)
        with self.output:
            from IPython.display import display
            display(summary)
        return summary


def run_m8_ui(campaign=None):
    """Show the M8 interface for the active campaign (cell 0 must have run)."""
    campaign = campaign or active_campaign()
    return M8UI(campaign, stats.proposals(campaign)).display()
