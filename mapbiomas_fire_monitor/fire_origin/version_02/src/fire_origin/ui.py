"""Colab interface: pick the year, run a step with one click and see the status of every month."""
from . import checks, gee, step1_hotspots, step2_1_table, step2_events, step3_1_ingest, step3_raster, step4_product

STEPS = [
    ("1 · Hotspots", "Export the monthly hotspots (GEE → bucket)", step1_hotspots.run),
    ("2 · Events", "ST-DBSCAN, event numbers, Lapsetime and R", step2_events.run),
    ("2.1 · Table", "Clustered hotspots as a table in GEE", step2_1_table.run),
    ("3 · Raster", "Hotspots into 0.001° pixels, fill and interpolation", step3_raster.run),
    ("3.1 · Ingest", "GeoTIFF → image in the trajectory collection", step3_1_ingest.run),
    ("4 · Product", "30 m product inside the monthly scar", step4_product.run),
]


def run_ui(cfg):
    """Show the interface. `cfg` is a fire_origin.Config; the year selector changes its window."""
    import ipywidgets as w
    from IPython.display import clear_output, display

    years = list(range(2019, cfg.last_month[0] + 1))
    year = w.Dropdown(options=years, value=cfg.start_year if cfg.start_year in years else years[-1], description="Year", layout=w.Layout(width="160px"))
    custom = w.Checkbox(value=False, description="Use the window of the config instead (month range)", indent=False)
    out = w.Output()
    status_out = w.Output()
    state = {"cfg": cfg}

    def current():
        return state["cfg"] if custom.value else cfg.for_year(year.value)

    def show_status(_=None, detailed=False):
        with status_out:
            clear_output(wait=True)
            c = current()
            print(f"Window: {c.start_year}-{c.start_month:02d} to {c.end_year}-{c.end_month:02d}")
            try:
                display(checks.status(c, detailed=detailed))
            except Exception as e:
                print(f"Could not read the status: {e}")

    def run_step(button, fn, label):
        with out:
            clear_output()
            c = current()
            print(f"▶ {label} · {c.start_year}-{c.start_month:02d} to {c.end_year}-{c.end_month:02d}")
            for b in buttons + [refresh, detail]:
                b.disabled = True
            try:
                gee.prepare_gee(c)
                fn(c)
            except Exception as e:
                print(f"{gee.RED}❌ {type(e).__name__}: {e}{gee.RESET}")
            finally:
                for b in buttons + [refresh, detail]:
                    b.disabled = False
        show_status()

    buttons = []
    rows = []
    for label, tip, fn in STEPS:
        b = w.Button(description=label, tooltip=tip, layout=w.Layout(width="150px"), button_style="")
        b.on_click(lambda btn, fn=fn, label=label: run_step(btn, fn, label))
        buttons.append(b)
        rows.append(w.HBox([b, w.HTML(f"<span style='color:#7a6c5c;font-size:13px'>{tip}</span>")]))
    refresh = w.Button(description="Refresh status", icon="refresh", layout=w.Layout(width="150px"))
    detail = w.Button(description="Detailed status", tooltip="Reads the CSVs: hotspots, events, longest event", layout=w.Layout(width="150px"))
    refresh.on_click(show_status)
    detail.on_click(lambda _: show_status(detailed=True))
    year.observe(lambda _: show_status(), names="value")
    custom.observe(lambda _: show_status(), names="value")

    display(w.VBox([w.HTML("<h3>Fire trajectory and origin</h3>"), w.HBox([year, custom]), *rows, w.HBox([refresh, detail]), out, status_out]))
    show_status()
