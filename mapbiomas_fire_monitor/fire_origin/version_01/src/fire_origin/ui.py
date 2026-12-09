"""Colab interface (in Portuguese, like the team's notebooks): a tab for the period and the month summary, and one tab per step."""
from . import checks, gee, step1_hotspots, step2_1_table, step2_events, step3_1_ingest, step3_raster, step4_product

# Accounts: the "normal" account is enough for light work; the "service" account has Colab Pro (more memory) but
# allows only one GEE task at a time; the "super" account has free Colab but allows up to 40 GEE tasks.
NORMAL, SERVICE, SUPER = "conta normal", "conta de serviços (Colab Pro)", "super conta (até 40 tarefas no GEE)"

NEEDS_GEE = {step1_hotspots.run, step2_1_table.run, step3_1_ingest.run, step4_product.run}  # steps 2 and 3 only use Cloud Storage

# no step waits for the GEE tasks by default; tick the box to wait
WAIT_DEFAULT = set()
NEXT_NEEDS = {step1_hotspots.run: "da Etapa 2", step3_1_ingest.run: "da Etapa 4"}

STEPS = [  # (button, description, suggested account, why, function)
    ("1 · Focos (CSV)", "Exporta os focos mensais (GEE → bucket)", SUPER, "envia uma tarefa por mês ao GEE", step1_hotspots.run),
    ("2 · Eventos (CSV)", "ST-DBSCAN, número do evento, Lapsetime e R", SERVICE, "muita memória e processamento no Colab; só usa o Cloud Storage (não precisa de acesso ao GEE)", step2_events.run),
    ("2.1 · Upload GEE: eventos", "Sobe os eventos como tabela no GEE", SUPER, "envia uma ingestão por mês", step2_1_table.run),
    ("3 · Trajetória (GeoTIFF)", "Focos em pixels de 0,001°, preenchimento e interpolação", SERVICE, "processamento pesado no Colab; só usa o Cloud Storage (não precisa de acesso ao GEE)", step3_raster.run),
    ("3.1 · Upload GEE: trajetória", "Sobe o GeoTIFF como imagem no GEE", SUPER, "envia uma ingestão por mês", step3_1_ingest.run),
    ("4 · Área queimada do mês", "Área queimada de 30 m com a trajetória e a origem (produto final)", SUPER, "envia uma exportação por mês afetado", step4_product.run),
]


MONTH_NAMES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


TAB_TITLES = ["Período e resumo", "1 · Focos", "2 · Eventos", "2.1 · Upload", "3 · Trajetória", "3.1 · Upload", "4 · Área"]


def run_ui(cfg):
    """Show the interface: a tab to pick the period and see the month summary, and one tab per step."""
    import time

    import ipywidgets as w
    from IPython.display import clear_output, display

    from . import theme

    try:
        cfg.last_month = gee.latest_hotspot_month(cfg)
    except Exception:
        pass  # keep the configured last month
    years = list(range(2019, cfg.last_month[0] + 1))
    default_year = years[-1]            # latest year (2026)
    months = [(f"{n} ({i + 1:02d})", i + 1) for i, n in enumerate(MONTH_NAMES)]
    year_box, month_box = w.Layout(width="110px"), w.Layout(width="140px")
    y0 = w.Dropdown(options=years, value=default_year, layout=year_box)
    m0 = w.Dropdown(options=months, value=1, layout=month_box)
    y1 = w.Dropdown(options=years, value=default_year, layout=year_box)
    m1 = w.Dropdown(options=months, value=12, layout=month_box)
    header = w.HTML()
    sync = w.HTML()          # state of the month summary
    status_html = w.HTML()
    detail_out = w.Output()
    run_buttons, period_notes = [], []

    def current():
        return cfg.with_window(y0.value, m0.value, y1.value, m1.value)

    def period_text(c):
        return f"{c.start_year}-{c.start_month:02d} a {c.end_year}-{c.end_month:02d} ({len(c.months())} meses)"

    def set_header():
        c = current()
        header.value = theme.header_html("Trajetória e Origem do Fogo",
                                         f"{c.start_year}-{c.start_month:02d} → {c.end_year}-{c.end_month:02d} · último mês com focos {cfg.last_month[0]}-{cfg.last_month[1]:02d}")
        for note in period_notes:
            note.value = f"<div style='font-size:13px'>Vai rodar: <b>{period_text(c)}</b> <span style='color:#a89a88'>· mude o período na primeira aba</span></div>"

    def lock(flag):
        for b in run_buttons + [refresh, detail, y0, m0, y1, m1]:
            b.disabled = flag

    def show_status(_=None, detailed=False):
        set_header()
        c = current()
        start = time.time()
        gee.PROGRESS = lambda text, i=None, n=None: setattr(sync, "value", theme.banner_html(
            "sync", "Sincronizando o status…", f"lendo {text} · {theme.elapsed(time.time() - start)}", i, n))
        gee.progress("o bucket e o Earth Engine")
        lock(True)
        try:
            df = checks.status(c, detailed=detailed)
            status_html.value = theme.summary_html(df) + f"<div class='fo-scroll'>{theme.matrix_html(df)}</div>"
            sync.value = theme.banner_html("ok", "Status atualizado", f"{len(df)} meses lidos em {theme.elapsed(time.time() - start)}")
        except Exception as e:
            df = None
            status_html.value = ""
            sync.value = theme.banner_html("error", "Não foi possível ler o status", str(e))
        finally:
            gee.PROGRESS = None
            lock(False)
        with detail_out:
            clear_output(wait=True)
            if detailed and df is not None:
                display(df.drop(columns=[c for c in df.columns if c[0].isdigit() or c == "changed"], errors="ignore").set_index("month"))

    def run_step(button, fn, label, activity, out, wait_box=None):
        c = current()
        text_period = period_text(c)
        start = time.time()
        last = {"i": None, "n": None}

        def update(text, i=None, n=None):
            if i and n:
                last.update(i=i, n=n)
            activity.value = theme.banner_html("run", f"Rodando: {label}", f"{text} · tempo decorrido {theme.elapsed(time.time() - start)}",
                                               last["i"], last["n"])

        lock(True)
        wait = wait_box.value if wait_box else True
        sent = None
        gee.PROBLEMS.clear()
        gee.PROGRESS = update
        update(f"começando ({text_period})")
        error = None
        with out:
            clear_output()
            print(f"▶ {label} · {text_period}")
            try:
                if fn in NEEDS_GEE:
                    gee.prepare_gee(c)
                sent = fn(c, wait=wait) if wait_box else fn(c)
            except KeyboardInterrupt:
                error = "interrompida"
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                print(f"{gee.RED}❌ {error}{gee.RESET}")
        gee.PROGRESS = None
        took = theme.elapsed(time.time() - start)
        if error:
            activity.value = theme.banner_html("error", f"Parou com erro: {label}", f"{error} · depois de {took}")
        elif gee.PROBLEMS:
            activity.value = theme.banner_html("warn", f"Terminou com {len(gee.PROBLEMS)} falha(s): {label}",
                                               f"{', '.join(gee.PROBLEMS[:8])} · {took}. Veja os detalhes abaixo.")
        elif wait_box and not wait:
            before = f" Espere terminarem antes {NEXT_NEEDS[fn]}." if fn in NEXT_NEEDS else ""
            activity.value = theme.banner_html("ok", f"{len(sent or {})} tarefa(s) enviada(s): {label}",
                                               f"{text_period} · {took}. Elas continuam no Earth Engine: acompanhe em code.earthengine.google.com/tasks.{before}")
        else:
            activity.value = theme.banner_html("ok", f"Etapa terminada: {label}", f"{text_period} · {took}. Veja o resumo na primeira aba.")
        show_status()

    def card(title, *children):
        box = w.VBox([w.HTML(theme.title_html(title)), *children])
        box.add_class("fo-card")
        return box

    # ---------------- first tab: period and summary
    refresh = w.Button(description="Atualizar status", icon="refresh", layout=w.Layout(width="170px"))
    detail = w.Button(description="Status detalhado", tooltip="Lê os CSVs: focos, eventos, maior evento", layout=w.Layout(width="170px"))
    refresh.on_click(show_status)
    detail.on_click(lambda _: show_status(detailed=True))
    label = lambda t: w.HTML(f"<b style='color:#7a6c5c'>{t}</b>", layout=w.Layout(width="auto"))
    period = w.HBox([label("De"), y0, m0, label("até"), y1, m1], layout=w.Layout(align_items="center", gap="8px"))
    summary_tab = w.VBox([card("Período", period),
                          card("Resumo dos meses", w.HBox([refresh, detail], layout=w.Layout(gap="8px", margin="0 0 8px")), sync, status_html, detail_out)])

    # ---------------- one tab per step
    step_tabs = []
    for name, tip, account, why, fn in STEPS:
        activity = w.HTML(theme.banner_html("idle", "Pronto para rodar", "Clique no botão acima."))
        out = w.Output(layout=w.Layout(max_height="320px", overflow="auto"))
        out.add_class("fo-log")
        note = w.HTML()
        period_notes.append(note)
        button = w.Button(description=f"▶ Rodar {name}", button_style="success", layout=w.Layout(width="320px"))
        wait_box = None
        if fn in NEEDS_GEE:
            wait_box = w.Checkbox(value=fn in WAIT_DEFAULT, indent=False, description="Esperar as tarefas do GEE terminarem",
                                  layout=w.Layout(width="auto", margin="6px 0 0"))
        button.on_click(lambda btn, fn=fn, name=name, activity=activity, out=out, box=wait_box: run_step(btn, fn, name, activity, out, box))
        run_buttons.append(button)
        info = w.HTML(f"<div style='font-size:14px'>{tip}</div>"
                      f"<div style='color:#a89a88;font-size:11.5px;margin-top:2px'>💡 {account} · {why}</div>")
        controls = [info, note] + ([wait_box] if wait_box else []) + [button]
        if wait_box:
            run_buttons.append(wait_box)  # locked while something runs, like the buttons
        step_tabs.append(w.VBox([card(name, *controls), activity, card("Detalhes", out)]))

    def period_changed(_):
        if (y0.value, m0.value) > (y1.value, m1.value):  # the end follows the start (changing it calls this again)
            if y0.value > y1.value:
                y1.value, m1.value = y0.value, 12
            else:
                m1.value = m0.value
            return
        set_header()
        status_html.value = ""
        with detail_out:
            clear_output()
        sync.value = theme.banner_html("idle", "Período alterado", "Clique em “Atualizar status” para ver o resumo dos meses.")

    for d in (y0, m0, y1, m1):
        d.observe(period_changed, names="value")

    tabs = w.Tab(children=[summary_tab, *step_tabs])
    for i, title in enumerate(TAB_TITLES):
        tabs.set_title(i, title)
    root = w.VBox([theme.style_widget(), header, tabs])
    root.add_class("fo-root")
    set_header()
    display(root)
    show_status()
