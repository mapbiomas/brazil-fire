"""M7 in the notebook: choose the model per region (ft00) and run the filters ft01-ft03.

Two tabs over the same proposal:

- **ft00 · Model per region**: one dropdown per region with the regional models that M6
  uploaded for the chosen period. The choice is saved once per proposal in GCS
  (``M7_merge.save_choice``) and "Build ft00" applies it to one period or to all of them.
- **ft01-ft03 · Filters**: pick the stage, see which periods of the previous stage are
  still missing and start one export per period. Parameters come from the campaign file.

Every action can run as a plan only (nothing is started), so a first look is safe.
"""
import ipywidgets as widgets

from M_lang import L
from M_post_ui import PostUI, active_campaign, filters_html, proposal_box, results_html
import M7_filters as filters_mod
import M7_merge as merge


class M7UI(PostUI):
    def __init__(self, campaign):
        super().__init__(L.M7F_TITLE, L.M7F_SUBTITLE, campaign)
        self.region_names = None
        self.available = {}
        self.region_boxes = {}

        self.proposal = proposal_box()
        self.dry_run = widgets.Checkbox(value=True, description=L.PP_DRY_RUN, indent=False)

        # ft00
        self.period = widgets.Dropdown(options=[], description=L.PP_PERIOD, layout=widgets.Layout(width="220px"))
        self.load_btn = widgets.Button(description=L.PP_LOAD, icon="refresh", button_style="info")
        self.regions_box = widgets.VBox()
        self.all_periods = widgets.Checkbox(value=False, description=L.M7F_ALL_PERIODS, indent=False)
        self.save_btn = widgets.Button(description=L.M7F_SAVE_CHOICE, icon="save")
        self.build_btn = widgets.Button(description=L.M7F_BUILD_FT00, icon="play", button_style="success")
        merge_tab = widgets.VBox([
            widgets.HBox([self.period, self.load_btn]),
            self.regions_box,
            widgets.HBox([self.save_btn, self.build_btn, self.all_periods]),
        ])

        # ft01-ft03
        self.stage = widgets.ToggleButtons(options=["ft01", "ft02", "ft03"], value="ft01", description=L.M7F_STAGE)
        self.plan_btn = widgets.Button(description=L.PP_LOAD, icon="refresh", button_style="info")
        self.pending = widgets.SelectMultiple(options=[], description=L.M7F_PENDING,
                                              layout=widgets.Layout(width="360px", height="140px"))
        self.export_btn = widgets.Button(description=L.M7F_EXPORT, icon="play", button_style="success")
        filter_tab = widgets.VBox([
            widgets.HBox([self.stage, self.plan_btn]),
            widgets.HTML(filters_html(campaign.filters)),
            self.pending, self.export_btn,
        ])

        self.tabs = widgets.Tab(children=[merge_tab, filter_tab])
        self.tabs.set_title(0, L.M7F_TAB_MERGE)
        self.tabs.set_title(1, L.M7F_TAB_FILTERS)
        self.body.children = [widgets.HBox([self.proposal, self.dry_run]), self.tabs]

        self.load_btn.on_click(lambda _: self.load_models())
        self.period.observe(lambda change: self.load_models() if change["name"] == "value" else None, names="value")
        self.save_btn.on_click(lambda _: self.save())
        self.build_btn.on_click(lambda _: self.build_ft00())
        self.plan_btn.on_click(lambda _: self.load_plan())
        self.stage.observe(lambda _: self.load_plan(), names="value")
        self.export_btn.on_click(lambda _: self.export())

    # ── ft00 ────────────────────────────────────────────────
    def _regions(self):
        if self.region_names is None:
            import ee
            fc = ee.FeatureCollection(self.campaign.asset_regions)
            self.region_names = fc.aggregate_array(self.campaign.region_property).distinct().sort().getInfo()
        return self.region_names

    def load_periods(self):
        periods = merge.regional_periods(self.campaign)
        self.period.unobserve_all("value")
        self.period.options = periods
        self.period.value = periods[-1] if periods else None
        self.period.observe(lambda change: self.load_models(), names="value")
        return periods

    def choice(self):
        return {region: box.value for region, box in self.region_boxes.items() if box.value}

    def load_models(self):
        self.clear()
        if not self.period.value:
            self.regions_box.children = [widgets.HTML(f"<i>{L.M7F_NO_REGIONAL}</i>")]
            return {}
        saved = merge.load_choice(self.campaign, self.proposal.value)
        self.available = merge.available_models(self.campaign, self.period.value, self._regions())
        self.region_boxes, rows = {}, []
        for region in self._regions():
            options = [(L.M7F_NO_MODEL, "")] + [(m["model_id"], m["model_id"]) for m in self.available.get(region, [])]
            values = [v for _, v in options]
            box = widgets.Dropdown(options=options, value=saved.get(region) if saved.get(region) in values else "",
                                   description=region, style={"description_width": "160px"},
                                   layout=widgets.Layout(width="480px"))
            self.region_boxes[region] = box
            rows.append(box)
        if not self.available:
            rows.insert(0, widgets.HTML(f"<i>{L.M7F_NO_REGIONAL}</i>"))
        self.regions_box.children = rows
        return self.available

    def save(self):
        merge.save_choice(self.campaign, self.proposal.value, self.choice())
        self.note(f"{L.M7F_CHOICE_SAVED} {self.proposal.value}", ", ".join(f"{k}:{v}" for k, v in sorted(self.choice().items())), "ok")

    def build_ft00(self):
        self.clear()
        choice = self.choice()
        periods = list(self.period.options) if self.all_periods.value else [self.period.value]
        results = [merge.export_period(self.campaign, self.proposal.value, p, choice,
                                       region_names=self._regions(), dry_run=self.dry_run.value)
                   for p in periods if p]
        started = sum(r["status"] == "started" for r in results)
        self.note(L.PP_PLANNED if self.dry_run.value else f"{started} {L.PP_STARTED}",
                  tone="info" if self.dry_run.value else "ok")
        with self.output:
            from IPython.display import HTML, display
            display(HTML(results_html(results, ["period", "status", "region_models", "missing"])))
        return results

    # ── ft01-ft03 ───────────────────────────────────────────
    def load_plan(self):
        self.clear()
        plan = filters_mod.plan_stage(self.campaign, self.proposal.value, self.stage.value)
        self.pending.options = [p["period"] for p in plan]
        self.pending.value = tuple(self.pending.options)
        self.export_btn.description = f"{L.M7F_EXPORT} ({len(plan)})"
        if not plan:
            self.note(L.M7F_NOTHING)
        return plan

    def export(self):
        self.clear()
        periods = list(self.pending.value)
        if not periods:
            self.note(L.M7F_NOTHING)
            return []
        plan = filters_mod.export_stage(self.campaign, self.proposal.value, self.stage.value,
                                        periods=periods, dry_run=self.dry_run.value)
        started = sum("task_id" in p for p in plan)
        self.note(L.PP_PLANNED if self.dry_run.value else f"{started} {L.PP_STARTED}",
                  tone="info" if self.dry_run.value else "ok")
        with self.output:
            from IPython.display import HTML, display
            display(HTML(results_html(plan, ["period", "target", "task_id"])))
        return plan


def run_m7_ui(campaign=None, load=True):
    """Show the M7 interface for the active campaign (cell 0 must have run)."""
    ui = M7UI(campaign or active_campaign())
    if load:
        ui.load_periods()
    return ui.display()
