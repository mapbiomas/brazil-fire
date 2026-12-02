"""Campaign panel: what already exists for the campaign, stage by stage, and what comes next.

Every pipeline notebook shows this panel right after cell 0. It reads only
listings (GCS object names and Earth Engine asset ids), never pixels, so it is quick
and safe to run any time. Each stage points to the library notebook that produces it.
"""
from html import escape

import M_campaigns

# (key, notebook that produces it). Order = order of the pipeline.
STAGES = (
    ("images", "01_preparar"),
    ("samples", "01_preparar"),
    ("models", "02_mapear"),
    ("tiles", "02_mapear"),
    ("regional", "02_mapear"),
    ("filtered", "03_revisar_publicar"),
)

TEXTS = {
    "pt": {
        "title": "Painel da campanha", "subtitle": "o que já existe e o que vem depois",
        "stage": "Etapa", "found": "Encontrado", "notebook": "Notebook",
        "images": "Mosaicos COG (M1–M2)", "samples": "Amostras (M3)", "models": "Modelos treinados (M4)",
        "tiles": "Tiles classificados (M5)", "regional": "Mosaicos regionais (M6)",
        "filtered": "Imagens filtradas no GEE (M7)",
        "next": "Próximo passo: a primeira etapa sem resultado está no notebook {notebook}.",
        "done": "Todas as etapas têm resultados. Confira as estatísticas e a promoção em 03_revisar_publicar.",
        "unknown": "não consegui ler",
        "access_ok": "Acesso ok: Earth Engine e bucket gs://{bucket}.",
        "access_gee": "Sem acesso ao Earth Engine no projeto {project}.",
        "access_gcs": "Sem acesso ao bucket gs://{bucket}.",
        "access_hint": "Peça para entrar no grupo {group}. O grupo é quem dá acesso ao bucket e ao Earth Engine.",
    },
    "en": {
        "title": "Campaign panel", "subtitle": "what already exists and what comes next",
        "stage": "Stage", "found": "Found", "notebook": "Notebook",
        "images": "COG mosaics (M1–M2)", "samples": "Samples (M3)", "models": "Trained models (M4)",
        "tiles": "Classified tiles (M5)", "regional": "Regional mosaics (M6)",
        "filtered": "Filtered images in GEE (M7)",
        "next": "Next step: the first stage without results is in the notebook {notebook}.",
        "done": "Every stage has results. Check statistics and promotion in 03_revisar_publicar.",
        "unknown": "could not read",
        "access_ok": "Access ok: Earth Engine and bucket gs://{bucket}.",
        "access_gee": "No access to Earth Engine in project {project}.",
        "access_gcs": "No access to bucket gs://{bucket}.",
        "access_hint": "Ask to join the group {group}. The group grants access to the bucket and to Earth Engine.",
    },
    "es": {
        "title": "Panel de la campaña", "subtitle": "lo que ya existe y lo que sigue",
        "stage": "Etapa", "found": "Encontrado", "notebook": "Notebook",
        "images": "Mosaicos COG (M1–M2)", "samples": "Muestras (M3)", "models": "Modelos entrenados (M4)",
        "tiles": "Tiles clasificados (M5)", "regional": "Mosaicos regionales (M6)",
        "filtered": "Imágenes filtradas en GEE (M7)",
        "next": "Próximo paso: la primera etapa sin resultados está en el notebook {notebook}.",
        "done": "Todas las etapas tienen resultados. Revise estadísticas y promoción en 03_revisar_publicar.",
        "unknown": "no pude leer",
        "access_ok": "Acceso ok: Earth Engine y bucket gs://{bucket}.",
        "access_gee": "Sin acceso a Earth Engine en el proyecto {project}.",
        "access_gcs": "Sin acceso al bucket gs://{bucket}.",
        "access_hint": "Pida ingresar al grupo {group}. El grupo da acceso al bucket y a Earth Engine.",
    },
}


def _t(lang, key, **values):
    return TEXTS.get(lang, TEXTS["en"])[key].format(**values)


def _images_match(path, campaign):
    low = path.lower()
    return (path.endswith(".tif") and "/cog/" in low
            and any(f"/{s.lower()}/" in low for s in campaign.sensors)
            and f"/{campaign.periodicity.lower()}/" in low)


def stage_counts(campaign, list_files=None, ls=None, list_assets=None):
    """{stage: int | None} for the campaign (None = the listing failed).

    The listing functions are injectable for tests; by default they are M_gcs and
    Earth Engine.
    """
    if list_files is None or ls is None:
        import M_gcs
        list_files = list_files or M_gcs.list_files
        ls = ls or M_gcs.ls
    if list_assets is None:
        def list_assets(parent):
            import ee
            return [a["id"] for a in ee.data.listAssets({"parent": parent}).get("assets", [])]

    paths = M_campaigns.campaign_paths(campaign)
    gee = M_campaigns.campaign_gee_paths(campaign)

    def safe(fn):
        try:
            return fn()
        except Exception:
            return None

    classified = None

    def classifications():
        nonlocal classified
        if classified is None:
            classified = list_files(paths["classifications"], ".tif")
        return classified

    return {
        "images": safe(lambda: sum(_images_match(p, campaign) for p in list_files(paths["images"], ".tif"))),
        "samples": safe(lambda: len(list_files(paths["samples"], ".csv"))),
        "models": safe(lambda: len(ls(paths["models"]))),
        "tiles": safe(lambda: sum("/CLASSIFIED_TILES/" in p for p in classifications())),
        "regional": safe(lambda: sum("/CLASSIFIED_REGION/" in p for p in classifications())),
        "filtered": safe(lambda: len(list_assets(f"{gee['classifications']}/FILTERED"))),
    }


def next_stage(counts):
    """First stage with nothing yet (None when every stage has results)."""
    return next((key for key, _notebook in STAGES if not counts.get(key)), None)


def next_step(counts):
    """Notebook of the first stage with nothing yet (None when every stage has results)."""
    return dict(STAGES).get(next_stage(counts))


def access_html(lang, check, project, bucket, group):
    from M_theme import note_html
    check = check or {}
    if check.get("gee", True) and check.get("gcs", True):
        return note_html("✓ " + escape(_t(lang, "access_ok", bucket=bucket)), tone="ok")
    problems = []
    if not check.get("gee", True):
        problems.append(_t(lang, "access_gee", project=project))
    if not check.get("gcs", True):
        problems.append(_t(lang, "access_gcs", bucket=bucket))
    return note_html(escape(" ".join(problems)), escape(_t(lang, "access_hint", group=group)), tone="warn")


def panel_html(counts, lang="en", notebook_url=None):
    """Table of stages with counts and the notebook of each one, plus the next step."""
    from M_theme import TOKENS, note_html
    t = TOKENS
    url = notebook_url or (lambda name: None)
    nxt = next_step(counts)
    nxt_key = next_stage(counts)
    rows = []
    for key, notebook in STAGES:
        value = counts.get(key)
        shown = _t(lang, "unknown") if value is None else f"{value:,}".replace(",", ".")
        mark = "✓" if value else ("?" if value is None else "·")
        color = t["green"] if value else (t["warn"] if value is None else t["muted"])
        link = url(notebook)
        name = f"<a href='{escape(link)}' target='_blank'>{notebook}</a>" if link else notebook
        weight = "700" if key == nxt_key else "400"
        rows.append(
            f"<tr style='font-weight:{weight}'><td style='color:{color};padding:4px 8px'>{mark}</td>"
            f"<td style='padding:4px 8px'>{escape(_t(lang, key))}</td>"
            f"<td style='padding:4px 8px;text-align:right'>{shown}</td>"
            f"<td style='padding:4px 8px'>{name}</td></tr>")
    head = (f"<tr style='color:{t['muted']};font-size:12px;text-align:left'><th></th>"
            f"<th style='padding:4px 8px'>{_t(lang, 'stage')}</th>"
            f"<th style='padding:4px 8px;text-align:right'>{_t(lang, 'found')}</th>"
            f"<th style='padding:4px 8px'>{_t(lang, 'notebook')}</th></tr>")
    table = (f"<table style='border-collapse:collapse;font-size:14px;color:{t['ink']}'>"
             f"{head}{''.join(rows)}</table>")
    tip = note_html(escape(_t(lang, "next", notebook=nxt)) if nxt else escape(_t(lang, "done")),
                    tone="info" if nxt else "ok")
    return table + tip


def run_panel(notebook_url=None):
    """Show the panel for the campaign configured in cell 0."""
    import ipywidgets as widgets
    from IPython.display import display

    import M0_auth_config as m0
    from M_theme import campaign_label, module_header_html, style_widget

    config = m0.CONFIG or {}
    lang = config.get("language") or m0.GLOBAL_OPTS.get("LANGUAGE", "en")
    campaign = M_campaigns.get_campaign(config.get("campaign_id") or _campaign_id_from_config(config))
    header = widgets.HTML(module_header_html(_t(lang, "title"), _t(lang, "subtitle"),
                                             "campanha" if lang == "pt" else "campaign", campaign_label()))
    access = widgets.HTML(access_html(lang, m0.LAST_AUTH_CHECK, config.get("gee_project", ""),
                                      config.get("bucket", ""), m0.SERVICE_ACCOUNT_GROUP))
    body = widgets.HTML("…")
    from M_wizard import _CSS, brand_footer_html
    root = widgets.VBox([style_widget(), header, access, body, widgets.HTML(f"<style>{_CSS}</style>" + brand_footer_html())])
    root.add_class("fc-root")
    display(root)
    body.value = panel_html(stage_counts(campaign), lang, notebook_url)
    return root


def _campaign_id_from_config(config):
    return f"{config.get('country')}.{str(config.get('campaign', '')).lower()}"
