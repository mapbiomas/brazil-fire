"""Colab interface (in Portuguese, like the team's notebooks): pick the year, run a step with one click and see the status of every month."""
from . import checks, gee, step1_hotspots, step2_1_table, step2_events, step3_1_ingest, step3_raster, step4_product

# Accounts: the "normal" account is enough for light work; the "service" account has Colab Pro (more memory) but
# allows only one GEE task at a time; the "super" account has free Colab but allows up to 40 GEE tasks.
NORMAL, SERVICE, SUPER = "conta normal", "conta de serviços (Colab Pro)", "super conta (até 40 tarefas no GEE)"

NEEDS_GEE = {step1_hotspots.run, step2_1_table.run, step3_1_ingest.run, step4_product.run}  # steps 2 and 3 only use Cloud Storage

STEPS = [  # (button, description, suggested account, why, function)
    ("1 · Focos (CSV)", "Exporta os focos mensais (GEE → bucket)", SUPER, "envia uma tarefa por mês ao GEE", step1_hotspots.run),
    ("2 · Eventos (CSV)", "ST-DBSCAN, número do evento, Lapsetime e R", SERVICE, "muita memória e processamento no Colab; só usa o Cloud Storage (não precisa de acesso ao GEE)", step2_events.run),
    ("2.1 · Upload GEE: eventos", "Sobe os eventos como tabela no GEE", SUPER, "envia uma ingestão por mês", step2_1_table.run),
    ("3 · Trajetória (GeoTIFF)", "Focos em pixels de 0,001°, preenchimento e interpolação", SERVICE, "processamento pesado no Colab; só usa o Cloud Storage (não precisa de acesso ao GEE)", step3_raster.run),
    ("3.1 · Upload GEE: trajetória", "Sobe o GeoTIFF como imagem no GEE", SUPER, "envia uma ingestão por mês", step3_1_ingest.run),
    ("4 · Área queimada do mês", "Área queimada de 30 m com a trajetória e a origem (produto final)", SUPER, "envia uma exportação por mês afetado", step4_product.run),
]


MONTH_NAMES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def run_ui(cfg):
    """Show the interface. Pick the first and the last month (any period, e.g. 2019-01 to 2019-12) and run each step."""
    import ipywidgets as w
    from IPython.display import clear_output, display

    from . import theme

    try:
        cfg.last_month = gee.latest_hotspot_month(cfg)
    except Exception:
        pass  # keep the configured last month
    years = list(range(2019, cfg.last_month[0] + 1))
    months = [(f"{n} ({i + 1:02d})", i + 1) for i, n in enumerate(MONTH_NAMES)]
    year_box, month_box = w.Layout(width="110px"), w.Layout(width="140px")
    y0 = w.Dropdown(options=years, value=2019, layout=year_box)
    m0 = w.Dropdown(options=months, value=1, layout=month_box)
    y1 = w.Dropdown(options=years, value=2019, layout=year_box)
    m1 = w.Dropdown(options=months, value=12, layout=month_box)
    header = w.HTML()
    status_html = w.HTML()
    detail_out = w.Output()
    out = w.Output(layout=w.Layout(max_height="320px", overflow="auto"))
    out.add_class("fo-log")

    def current():
        return cfg.with_window(y0.value, m0.value, y1.value, m1.value)

    def show_status(_=None, detailed=False):
        c = current()
        header.value = theme.header_html("Trajetória e origem do fogo",
                                         f"{c.start_year}-{c.start_month:02d} → {c.end_year}-{c.end_month:02d} · {len(c.months())} meses · último mês com focos {cfg.last_month[0]}-{cfg.last_month[1]:02d}")
        try:
            df = checks.status(c, detailed=detailed)
            status_html.value = theme.matrix_html(df)
        except Exception as e:
            status_html.value = f"<div style='color:#a33b2b'>Não foi possível ler o status: {e}</div>"
            df = None
        with detail_out:
            clear_output(wait=True)
            if detailed and df is not None:
                display(df.drop(columns=[c for c in df.columns if c[0].isdigit() or c == "changed"], errors="ignore").set_index("month"))

    def run_step(button, fn, label):
        with out:
            clear_output()
            c = current()
            print(f"▶ {label} · {c.start_year}-{c.start_month:02d} a {c.end_year}-{c.end_month:02d}")
            for b in buttons + [refresh, detail]:
                b.disabled = True
            try:
                if fn in NEEDS_GEE:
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
    for label, tip, account, why, fn in STEPS:
        b = w.Button(description=label, tooltip=tip, layout=w.Layout(width="230px"))
        b.on_click(lambda btn, fn=fn, label=label: run_step(btn, fn, label))
        buttons.append(b)
        rows.append(w.HBox([b, w.HTML(f"<span style='color:#7a6c5c;font-size:13px'>{tip}</span>"
                                      f"<span style='color:#a89a88;font-size:11.5px;margin-left:10px' title='{why}'>💡 {account}</span>")],
                           layout=w.Layout(align_items="center", gap="8px")))
    refresh = w.Button(description="Atualizar status", icon="refresh", layout=w.Layout(width="150px"))
    detail = w.Button(description="Status detalhado", tooltip="Lê os CSVs: focos, eventos, maior evento", layout=w.Layout(width="150px"))
    refresh.on_click(show_status)
    detail.on_click(lambda _: show_status(detailed=True))
    for d in (y0, m0, y1, m1):
        d.observe(lambda _: show_status(), names="value")
    label = lambda t: w.HTML(f"<b style='color:#7a6c5c'>{t}</b>", layout=w.Layout(width="auto"))
    period = w.HBox([label("De"), y0, m0, label("até"), y1, m1], layout=w.Layout(align_items="center", gap="8px", margin="4px 0 10px"))

    root = w.VBox([theme.style_widget(), header, period, *rows, w.HBox([refresh, detail], layout=w.Layout(gap="8px", margin="10px 0 6px")),
                   out, status_html, detail_out])
    root.add_class("fo-root")
    display(root)
    show_status()
