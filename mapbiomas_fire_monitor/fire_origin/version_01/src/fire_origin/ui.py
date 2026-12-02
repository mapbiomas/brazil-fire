"""Colab interface (in Portuguese, like the team's notebooks): pick the year, run a step with one click and see the status of every month."""
from . import checks, gee, step1_hotspots, step2_1_table, step2_events, step3_1_ingest, step3_raster, step4_product

# Accounts: the "normal" account is enough for light work; the "service" account has Colab Pro (more memory) but
# allows only one GEE task at a time; the "super" account has free Colab but allows up to 40 GEE tasks.
NORMAL, SERVICE, SUPER = "conta normal", "conta de serviços (Colab Pro)", "super conta (até 40 tarefas no GEE)"

STEPS = [  # (button, description, suggested account, why, function)
    ("1 · Focos", "Exporta os focos mensais (GEE → bucket)", SUPER, "envia uma tarefa por mês ao GEE", step1_hotspots.run),
    ("2 · Eventos", "ST-DBSCAN, número do evento, Lapsetime e R", SERVICE, "muita memória e processamento no Colab; não envia tarefas ao GEE", step2_events.run),
    ("2.1 · Tabela", "Focos agrupados como tabela no GEE", SUPER, "envia uma ingestão por mês", step2_1_table.run),
    ("3 · Raster", "Focos em pixels de 0,001°, preenchimento e interpolação", SERVICE, "processamento pesado no Colab; não envia tarefas ao GEE", step3_raster.run),
    ("3.1 · Ingestão", "GeoTIFF → imagem na coleção de trajetória", SUPER, "envia uma ingestão por mês", step3_1_ingest.run),
    ("4 · Produto", "Produto de 30 m dentro da cicatriz mensal", SUPER, "envia uma exportação por mês afetado", step4_product.run),
]


MONTH_NAMES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def run_ui(cfg):
    """Show the interface. Pick the first and the last month (any period, e.g. 2019-01 to 2019-12) and run each step."""
    import ipywidgets as w
    from IPython.display import clear_output, display

    try:
        cfg.last_month = gee.latest_hotspot_month(cfg)
    except Exception:
        pass  # keep the configured last month
    years = list(range(2019, cfg.last_month[0] + 1))
    months = [(f"{n} ({i + 1:02d})", i + 1) for i, n in enumerate(MONTH_NAMES)]
    narrow = w.Layout(width="130px")
    y0 = w.Dropdown(options=years, value=2019, description="De", layout=narrow)
    m0 = w.Dropdown(options=months, value=1, layout=narrow)
    y1 = w.Dropdown(options=years, value=2019, description="até", layout=narrow)
    m1 = w.Dropdown(options=months, value=12, layout=narrow)
    out = w.Output()
    status_out = w.Output()

    def current():
        return cfg.with_window(y0.value, m0.value, y1.value, m1.value)

    def show_status(_=None, detailed=False):
        with status_out:
            clear_output(wait=True)
            c = current()
            n = len(c.months())
            print(f"Período: {c.start_year}-{c.start_month:02d} a {c.end_year}-{c.end_month:02d} ({n} meses) · último mês com focos: {cfg.last_month[0]}-{cfg.last_month[1]:02d}")
            try:
                display(checks.status(c, detailed=detailed))
            except Exception as e:
                print(f"Não foi possível ler o status: {e}")

    def run_step(button, fn, label):
        with out:
            clear_output()
            c = current()
            print(f"▶ {label} · {c.start_year}-{c.start_month:02d} a {c.end_year}-{c.end_month:02d}")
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
    for label, tip, account, why, fn in STEPS:
        b = w.Button(description=label, tooltip=tip, layout=w.Layout(width="150px"), button_style="")
        b.on_click(lambda btn, fn=fn, label=label: run_step(btn, fn, label))
        buttons.append(b)
        rows.append(w.HBox([b, w.HTML(f"<span style='color:#7a6c5c;font-size:13px'>{tip}</span>"
                                      f"<span style='color:#a89a88;font-size:11.5px;margin-left:10px' title='{why}'>💡 {account}</span>")]))
    refresh = w.Button(description="Atualizar status", icon="refresh", layout=w.Layout(width="150px"))
    detail = w.Button(description="Status detalhado", tooltip="Lê os CSVs: focos, eventos, maior evento", layout=w.Layout(width="150px"))
    refresh.on_click(show_status)
    detail.on_click(lambda _: show_status(detailed=True))
    for d in (y0, m0, y1, m1):
        d.observe(lambda _: show_status(), names="value")

    display(w.VBox([w.HTML("<h3>Trajetória e origem do fogo</h3>"), w.HBox([y0, m0, y1, m1]), *rows, w.HBox([refresh, detail]), out, status_out]))
    show_status()
