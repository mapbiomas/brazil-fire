"""Steps that run as Earth Engine Code Editor scripts: M3 (samples) and M7-M9.

They keep their place in the library notebooks as cards: what the step reads, what it
writes, a button that opens the script in the Code Editor, the campaign values to use
there, and a badge saying whether the step already ran for the campaign (read from GCS
object names and Earth Engine asset ids, never pixels).

M7-M9 also have Python interfaces in the notebooks (M7_ui, M8_ui, M9_ui); the cards are
the Code Editor route for the same steps.
"""
from html import escape
from urllib.parse import quote

import M_campaigns

CODE_EDITOR = "https://code.earthengine.google.com/?scriptPath="
REPO_ROOT = "users/mapbiomasworkspace1/mapbiomas-fire:5-MapBiomas-Fuego"

# key: (title, script paths, {lang: (reads, writes)})
STEPS = {
    "m3": ("M3 · Toolkit", ("M3/M3_Toolkit_MapBiomas_Fuego",), {
        "pt": ("mosaicos montados no M2 (COGs) como fundo", "polígonos fire / notFire em LIBRARY_SAMPLES (GEE e GCS)"),
        "en": ("mosaics assembled in M2 (COGs) as background", "fire / notFire polygons in LIBRARY_SAMPLES (GEE and GCS)"),
        "es": ("mosaicos armados en el M2 (COG) como fondo", "polígonos fire / notFire en LIBRARY_SAMPLES (GEE y GCS)"),
    }),
    "ft00": ("M7 · ft00", ("M7/ft00_selection_merge",), {
        "pt": ("classificações regionais publicadas no M6 (REGIONAL)", "imagem nacional por período em FILTERED/{proposta}/ft00"),
        "en": ("regional classifications published in M6 (REGIONAL)", "national image per period in FILTERED/{proposal}/ft00"),
        "es": ("clasificaciones regionales publicadas en el M6 (REGIONAL)", "imagen nacional por período en FILTERED/{propuesta}/ft00"),
    }),
    "filters": ("M7 · ft01–ft03", ("M7/{country}/{CAMPAIGN}/{periodicity}/ft01_lulc_filters",
                                    "M7/{country}/{CAMPAIGN}/{periodicity}/ft02_temporal_filter"), {
        "pt": ("ft00 e os parâmetros de filtro da campanha", "imagens filtradas em FILTERED/{proposta}/ft01…ft03"),
        "en": ("ft00 and the campaign's filter parameters", "filtered images in FILTERED/{proposal}/ft01…ft03"),
        "es": ("ft00 y los parámetros de filtro de la campaña", "imágenes filtradas en FILTERED/{propuesta}/ft01…ft03"),
    }),
    "m8": ("M8 · Estatísticas", ("M8/M8_statistics",), {
        "pt": ("imagens filtradas (M7) e o uso e cobertura", "área queimada por região, etapa e classe (CSV em LIBRARY_STATISTICS)"),
        "en": ("filtered images (M7) and land use and cover", "burned area by region, stage and class (CSV in LIBRARY_STATISTICS)"),
        "es": ("imágenes filtradas (M7) y el uso y cobertura", "área quemada por región, etapa y clase (CSV en LIBRARY_STATISTICS)"),
    }),
    "m9": ("M9 · Promoção", ("M9/M9_00_promote_ui",), {
        "pt": ("imagens filtradas e estatísticas", "a versão escolhida de cada período em PRE_PUBLIC"),
        "en": ("filtered images and statistics", "the chosen version of each period in PRE_PUBLIC"),
        "es": ("imágenes filtradas y estadísticas", "la versión elegida de cada período en PRE_PUBLIC"),
    }),
}

TEXTS = {
    "pt": {"reads": "Lê", "writes": "Grava", "open": "Abrir no Code Editor do GEE ↗", "done": "já rodou",
           "todo": "a fazer", "unknown": "não consegui conferir", "use": "Use na campanha",
           "title": "No Code Editor do Earth Engine", "subtitle": "passos que rodam como scripts do GEE"},
    "en": {"reads": "Reads", "writes": "Writes", "open": "Open in the GEE Code Editor ↗", "done": "already ran",
           "todo": "to do", "unknown": "could not check", "use": "Use for the campaign",
           "title": "In the Earth Engine Code Editor", "subtitle": "steps that run as GEE scripts"},
    "es": {"reads": "Lee", "writes": "Graba", "open": "Abrir en el Code Editor de GEE ↗", "done": "ya corrió",
           "todo": "por hacer", "unknown": "no pude verificar", "use": "Use para la campaña",
           "title": "En el Code Editor de Earth Engine", "subtitle": "pasos que corren como scripts de GEE"},
}


def _t(lang, key):
    return TEXTS.get(lang, TEXTS["en"])[key]


def script_urls(key, campaign):
    """Code Editor links of a step, with the campaign folders filled in where the script is per campaign."""
    values = {"country": campaign.country, "CAMPAIGN": campaign.campaign, "periodicity": campaign.periodicity}
    return [CODE_EDITOR + quote(f"{REPO_ROOT}/{path.format(**values)}", safe="")
            for path in STEPS[key][1]]


def campaign_values(campaign):
    """What the person sets at the top of a Code Editor script for this campaign."""
    gee = M_campaigns.campaign_gee_paths(campaign)
    return [("gee_root", campaign.gee_root), ("campaign", campaign.campaign),
            ("classifications", gee["classifications"]), ("regions", campaign.asset_regions)]


def step_status(campaign, list_files=None, list_assets=None):
    """{step: True | False | None} (None = the listing failed)."""
    if list_files is None:
        import M_gcs
        list_files = M_gcs.list_files
    if list_assets is None:
        def list_assets(parent):
            import ee
            return [a["id"] for a in ee.data.listAssets({"parent": parent}).get("assets", [])]
    paths = M_campaigns.campaign_paths(campaign)
    classifications = M_campaigns.campaign_gee_paths(campaign)["classifications"]

    def safe(fn):
        try:
            return bool(fn())
        except Exception:
            return None

    def stage_exists(prefix):
        proposals = list_assets(f"{classifications}/FILTERED")
        return any(any(a.rsplit("/", 1)[-1].startswith(prefix) for a in list_assets(p)) for p in proposals)

    return {
        "m3": safe(lambda: list_files(paths["samples"], ".csv")),
        "ft00": safe(lambda: stage_exists("ft00")),
        "filters": safe(lambda: any(stage_exists(s) for s in ("ft01", "ft02", "ft03"))),
        "m8": safe(lambda: list_files(f"{campaign.gcs_root}/{campaign.campaign}/LIBRARY_STATISTICS", ".csv")),
        "m9": safe(lambda: list_assets(f"{classifications}/PRE_PUBLIC/{campaign.campaign.lower()}")),
    }


def card_html(key, campaign, done=None, lang="en"):
    from M_theme import TOKENS as t
    title, _paths, texts = STEPS[key]
    reads, writes = texts.get(lang, texts["en"])
    chip_bg, chip_fg, label = {True: (t["green-soft"], t["green-ink"], _t(lang, "done")),
                               False: (t["surface"], t["muted"], _t(lang, "todo")),
                               None: (t["warn-soft"], t["warn"], _t(lang, "unknown"))}[done]
    buttons = "".join(
        f"<a href='{escape(url)}' target='_blank' style='display:inline-block;margin:6px 8px 0 0;padding:5px 12px;"
        f"border-radius:8px;background:{t['accent']};color:#fff;font-weight:600;text-decoration:none;font-size:13px'>"
        f"{escape(_t(lang, 'open'))}{'' if len(STEPS[key][1]) == 1 else ' ' + str(i + 1)}</a>"
        for i, url in enumerate(script_urls(key, campaign)))
    values = " · ".join(f"<code>{escape(k)}</code> {escape(v)}" for k, v in campaign_values(campaign)[:3])
    return (f"<div style='background:{t['surface']};border:1px solid {t['line']};border-radius:10px;padding:10px 12px;"
            f"margin:6px 0;color:{t['ink']}'>"
            f"<div style='display:flex;justify-content:space-between;gap:8px;align-items:baseline'>"
            f"<b>{escape(title)}</b><span style='font-size:11px;font-weight:700;padding:1px 8px;border-radius:999px;"
            f"background:{chip_bg};color:{chip_fg};border:1px solid {t['line']}'>{escape(label)}</span></div>"
            f"<div style='font-size:12px;color:{t['muted']};margin-top:4px'>{escape(_t(lang, 'reads'))}: {escape(reads)}<br>"
            f"{escape(_t(lang, 'writes'))}: {escape(writes)}</div>{buttons}"
            f"<div style='font-size:11px;color:{t['muted']};margin-top:6px'>{escape(_t(lang, 'use'))}: {values}</div></div>")


def show_gee_steps(keys, check=True):
    """Cards of these steps for the campaign configured in cell 0."""
    import ipywidgets as widgets
    from IPython.display import display

    import M0_auth_config as m0
    from M_theme import campaign_label, module_header_html, style_widget

    config = m0.CONFIG or {}
    lang = config.get("language") or m0.GLOBAL_OPTS.get("LANGUAGE", "en")
    campaign = M_campaigns.get_campaign(config.get("campaign_id")
                                        or f"{config.get('country')}.{str(config.get('campaign', '')).lower()}")
    status = step_status(campaign) if check else {}
    header = widgets.HTML(module_header_html(_t(lang, "title"), _t(lang, "subtitle"),
                                             "campanha" if lang == "pt" else "campaign", campaign_label()))
    cards = widgets.HTML("".join(card_html(k, campaign, status.get(k, False) if check else None, lang) for k in keys))
    from M_wizard import _CSS, brand_footer_html
    root = widgets.VBox([style_widget(), header, cards, widgets.HTML(f"<style>{_CSS}</style>" + brand_footer_html())])
    root.add_class("fc-root")
    display(root)
    return root
