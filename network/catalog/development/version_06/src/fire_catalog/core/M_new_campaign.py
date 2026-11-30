"""Notebook 90: create the campaign file of a new region without writing code.

A campaign is configuration (see ``network/catalog/campaigns/README.md``). This module
fills one from a short form, checks it (same rules as the package, plus the Earth
Engine regions asset) and saves it where the person chooses:

- **GitHub**: a link that opens GitHub's "new file" page with the file already filled
  in, so saving it there proposes a pull request to ``network/catalog/campaigns/``;
- **bucket**: ``gs://<bucket>/campaigns/`` plus its ``index.json``, a private registry
  that cell 0 reads when ``CAMPAIGNS_SOURCE`` names it;
- **download**: the JSON file, to send to someone.

The logic functions are plain Python (tested without Colab); ``run_new_campaign``
draws the five-step interface.
"""
import json
import re
from urllib.parse import quote

import M_campaigns

REPO = "mapbiomas/brazil-fire"
SENSORS = ("sentinel2", "landsat", "hls", "modis")
PERIODICITY_BY_SOURCE = {"monitor": "monthly", "collection": "yearly"}
SLUG = re.compile(r"^[a-z][a-z0-9_]*$")
FOLDER = re.compile(r"^[A-Z][A-Z0-9_]*$")
# What M1 exports for each mosaic, and what M4 selects by default (a subset).
DEFAULT_EXPORT_BANDS = M_campaigns.EXPORT_BANDS
DEFAULT_MODEL_BANDS = M_campaigns.MODEL_BANDS

TEXTS = {
    "pt": {
        "title": "Nova campanha", "subtitle": "região, sensores, mosaicos, filtros, conferir e salvar",
        "steps": ["Região", "Sensores e pastas", "Mosaicos", "Filtros", "Conferir e salvar"],
        "methods": "Reduções (em ordem de prioridade)", "export_bands": "Bandas exportadas (M1)", "model_bands": "Bandas para o modelo (M4)",
        "mosaics_help": "Defina aqui o que o M1 exporta. As reduções vão na ordem de prioridade: a primeira é a principal e vira a aba 1 do M1 ({known}). O M4 começa com as bandas para o modelo já escolhidas. Bandas extras (elevação, declividade, qualidade) entram nas exportadas para testes.",
        "err_methods": "Escolha pelo menos uma redução conhecida: {known}.",
        "err_export_bands": "Informe pelo menos uma banda exportada.",
        "err_model_bands": "As bandas para o modelo precisam estar entre as exportadas. Fora: {missing}.",
        "region": "Região (minúsculas, ex. acre, mato_grosso, honduras)", "source": "Produto",
        "folder": "Pasta da campanha", "gee_project": "Projeto Earth Engine",
        "asset_regions": "Asset das regiões de fogo", "region_property": "Propriedade com o nome da região",
        "sensors": "Sensores", "years": "Anos", "gcs_root": "Raiz no GCS", "gee_root": "Raiz no GEE",
        "lulc_asset": "Asset de uso e cobertura (ft02)", "lulc_classes": "Classes a mascarar (ft02)",
        "min_pixels": "Manchas de até N pixels são removidas", "prob": "Probabilidade mínima (%)",
        "check": "Conferir", "ok": "Tudo certo. Escolha onde salvar.",
        "save_github": "Abrir no GitHub (propõe um PR)", "save_gcs": "Salvar no bucket", "download": "Baixar o arquivo",
        "saved_gcs": "Salvo em {path}. Para usar, coloque {source} em CAMPAIGNS_SOURCE.",
        "err_slug": "A região deve ter só letras minúsculas, números e _ (começando por letra).",
        "err_folder": "A pasta deve ter só letras maiúsculas, números e _ (ex. MONITOR_01).",
        "err_exists": "Já existe a campanha {id}. Use outra pasta ou outra região.",
        "err_years": "O ano final é anterior ao inicial.",
        "err_asset": "O asset das regiões não foi encontrado no Earth Engine: {asset}",
        "err_property": "O asset não tem a propriedade {prop}. Propriedades encontradas: {found}",
        "warn_no_lulc": "Sem asset de uso e cobertura: o filtro ft02 não vai mascarar classes.",
    },
    "en": {
        "title": "New campaign", "subtitle": "region, sensors, mosaics, filters, check and save",
        "steps": ["Region", "Sensors and folders", "Mosaics", "Filters", "Check and save"],
        "methods": "Reductions (in order of priority)", "export_bands": "Exported bands (M1)", "model_bands": "Bands for the model (M4)",
        "mosaics_help": "Set here what M1 exports. Reductions go in order of priority: the first is the main one and becomes tab 1 in M1 ({known}). M4 starts with the bands for the model already selected. Extra bands (elevation, slope, quality) go in the exported ones for testing.",
        "err_methods": "Choose at least one known reduction: {known}.",
        "err_export_bands": "Give at least one exported band.",
        "err_model_bands": "The bands for the model must be among the exported ones. Missing: {missing}.",
        "region": "Region (lowercase, e.g. acre, mato_grosso, honduras)", "source": "Product",
        "folder": "Campaign folder", "gee_project": "Earth Engine project",
        "asset_regions": "Fire regions asset", "region_property": "Property with the region name",
        "sensors": "Sensors", "years": "Years", "gcs_root": "GCS root", "gee_root": "GEE root",
        "lulc_asset": "Land use and cover asset (ft02)", "lulc_classes": "Classes to mask (ft02)",
        "min_pixels": "Patches of up to N pixels are removed", "prob": "Minimum probability (%)",
        "check": "Check", "ok": "All good. Choose where to save.",
        "save_github": "Open on GitHub (proposes a PR)", "save_gcs": "Save to the bucket", "download": "Download the file",
        "saved_gcs": "Saved to {path}. To use it, put {source} in CAMPAIGNS_SOURCE.",
        "err_slug": "The region may only use lowercase letters, digits and _ (starting with a letter).",
        "err_folder": "The folder may only use uppercase letters, digits and _ (e.g. MONITOR_01).",
        "err_exists": "Campaign {id} already exists. Use another folder or region.",
        "err_years": "The last year is before the first one.",
        "err_asset": "The regions asset was not found in Earth Engine: {asset}",
        "err_property": "The asset has no property {prop}. Properties found: {found}",
        "warn_no_lulc": "No land use asset: filter ft02 will not mask any class.",
    },
    "es": {
        "title": "Nueva campaña", "subtitle": "región, sensores, mosaicos, filtros, revisar y guardar",
        "steps": ["Región", "Sensores y carpetas", "Mosaicos", "Filtros", "Revisar y guardar"],
        "methods": "Reducciones (en orden de prioridad)", "export_bands": "Bandas exportadas (M1)", "model_bands": "Bandas para el modelo (M4)",
        "mosaics_help": "Defina aquí lo que exporta el M1. Las reducciones van en orden de prioridad: la primera es la principal y es la pestaña 1 del M1 ({known}). El M4 empieza con las bandas para el modelo ya elegidas. Bandas extra (elevación, pendiente, calidad) van en las exportadas para pruebas.",
        "err_methods": "Elija al menos una reducción conocida: {known}.",
        "err_export_bands": "Indique al menos una banda exportada.",
        "err_model_bands": "Las bandas para el modelo deben estar entre las exportadas. Fuera: {missing}.",
        "region": "Región (minúsculas, ej. acre, mato_grosso, honduras)", "source": "Producto",
        "folder": "Carpeta de la campaña", "gee_project": "Proyecto Earth Engine",
        "asset_regions": "Asset de las regiones de fuego", "region_property": "Propiedad con el nombre de la región",
        "sensors": "Sensores", "years": "Años", "gcs_root": "Raíz en GCS", "gee_root": "Raíz en GEE",
        "lulc_asset": "Asset de uso y cobertura (ft02)", "lulc_classes": "Clases a enmascarar (ft02)",
        "min_pixels": "Se eliminan manchas de hasta N píxeles", "prob": "Probabilidad mínima (%)",
        "check": "Revisar", "ok": "Todo bien. Elija dónde guardar.",
        "save_github": "Abrir en GitHub (propone un PR)", "save_gcs": "Guardar en el bucket", "download": "Descargar el archivo",
        "saved_gcs": "Guardado en {path}. Para usarlo, ponga {source} en CAMPAIGNS_SOURCE.",
        "err_slug": "La región solo puede usar minúsculas, números y _ (empezando por letra).",
        "err_folder": "La carpeta solo puede usar mayúsculas, números y _ (ej. MONITOR_01).",
        "err_exists": "Ya existe la campaña {id}. Use otra carpeta u otra región.",
        "err_years": "El año final es anterior al inicial.",
        "err_asset": "No se encontró el asset de regiones en Earth Engine: {asset}",
        "err_property": "El asset no tiene la propiedad {prop}. Propiedades encontradas: {found}",
        "warn_no_lulc": "Sin asset de uso y cobertura: el filtro ft02 no enmascarará clases.",
    },
}


def _t(lang, key, **values):
    text = TEXTS.get(lang, TEXTS["en"])[key]
    return text.format(**values) if values else text


def suggest_paths(region, folder, gee_project, parent="custom", catalog="CATALOG_01"):
    """Default GCS/GEE roots and regions asset for a new region (the person can edit them)."""
    gee_root = f"projects/{gee_project}/assets/FIRE/{catalog}"
    return {
        "gcs_root": f"{parent}/{region}/{catalog}",
        "gee_root": gee_root,
        "asset_regions": f"{gee_root}/{folder}/AUXILIARY/fire_regions_{region}_v1",
    }


def draft_campaign(region, folder, source, sensors, gee_project, gcs_root, gee_root, asset_regions,
                   year_start, year_end, region_property="region_nam", mosaic_methods=("minnbr",),
                   filters=None, catalog="CATALOG_01", export_bands=DEFAULT_EXPORT_BANDS,
                   model_bands=DEFAULT_MODEL_BANDS):
    """Campaign dict in the registry format (same keys as the existing files)."""
    region, folder = str(region).strip().lower(), str(folder).strip().upper()
    return {
        "id": f"{region}.{folder.lower()}",
        "label": f"{region.replace('_', ' ').title()} - {folder}",
        "country": region,
        "source": source,
        "campaign": folder,
        "collection": folder if source == "collection" else None,
        "sensors": list(sensors),
        "periodicity": PERIODICITY_BY_SOURCE.get(source, "monthly"),
        "mosaic_methods": [str(m).strip().lower() for m in mosaic_methods],
        "export_bands": list(export_bands),
        "model_bands": list(model_bands),
        "catalog": catalog,
        "gcs_root": gcs_root.strip().strip("/"),
        "gee_project": gee_project.strip(),
        "gee_root": gee_root.strip().rstrip("/"),
        "asset_regions": asset_regions.strip(),
        "region_property": region_property.strip() or "region_nam",
        "year_start": int(year_start),
        "year_end": int(year_end),
        "engine": "monitor",
        "targets": ["burned_area"],
        "status": "active",
        "personal_task_flag": "FUEGO",
        "filters": {**M_campaigns.DEFAULT_FILTERS, **(filters or {})},
    }


def check_campaign(data, lang="en", existing=None, asset_properties=None):
    """[(tone, message)] with tone 'error' or 'warn'. No errors = ready to save.

    ``existing``: ids already in the registry (default: the loaded registry).
    ``asset_properties``: function(asset_id) -> list of property names, or None to skip
    the Earth Engine check (raises when the asset does not exist).
    """
    problems = []
    if not SLUG.match(data.get("country", "")):
        problems.append(("error", _t(lang, "err_slug")))
    if not FOLDER.match(data.get("campaign", "")):
        problems.append(("error", _t(lang, "err_folder")))
    if int(data.get("year_end", 0)) < int(data.get("year_start", 0)):
        problems.append(("error", _t(lang, "err_years")))
    problems += check_mosaics(data, lang)
    try:
        M_campaigns.Campaign.from_dict(data)
    except ValueError as exc:
        problems.append(("error", str(exc)))
    ids = existing if existing is not None else set(M_campaigns.load_campaigns())
    if data.get("id") in ids:
        problems.append(("error", _t(lang, "err_exists", id=data["id"])))
    if asset_properties is not None and data.get("asset_regions"):
        try:
            found = list(asset_properties(data["asset_regions"]))
        except Exception:
            problems.append(("error", _t(lang, "err_asset", asset=data["asset_regions"])))
        else:
            if data.get("region_property") not in found:
                problems.append(("error", _t(lang, "err_property", prop=data.get("region_property"),
                                              found=", ".join(found[:12]) or "—")))
    if not data.get("filters", {}).get("lulc_asset"):
        problems.append(("warn", _t(lang, "warn_no_lulc")))
    return problems


def parse_bands(text):
    """'red, nir; swir1' -> ['red', 'nir', 'swir1'] (dayofyear spelled as M1 names it)."""
    bands = []
    for band in re.split(r"[\s,;]+", str(text or "")):
        band = "dayOfYear" if band.lower() == "dayofyear" else band
        if band and band not in bands:
            bands.append(band)
    return bands


def check_mosaics(data, lang="en"):
    """Problems with mosaic_methods, export_bands and model_bands (missing keys use the defaults)."""
    from M_mosaics import all_methods
    known = all_methods()
    problems = []
    methods = data.get("mosaic_methods") or []
    if not methods or any(m not in known for m in methods):
        problems.append(("error", _t(lang, "err_methods", known=", ".join(known))))
    exported = data.get("export_bands", list(DEFAULT_EXPORT_BANDS))
    if not exported:
        problems.append(("error", _t(lang, "err_export_bands")))
    model = data.get("model_bands", list(DEFAULT_MODEL_BANDS))
    lower = {b.lower() for b in exported}
    missing = [b for b in model if b.lower() not in lower]
    if exported and (missing or not model):
        problems.append(("error", _t(lang, "err_model_bands", missing=", ".join(missing) or "—")))
    return problems


def to_json(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def github_new_file_url(data, ref="main"):
    """GitHub 'new file' page with the campaign already filled in (saving it proposes a PR)."""
    path = M_campaigns.REGISTRY_PATH
    return (f"https://github.com/{REPO}/new/{ref}/{path}"
            f"?filename={quote(data['id'] + '.json')}&value={quote(to_json(data))}")


def save_to_bucket(data, bucket, prefix="campaigns", read_json=None, write_text=None):
    """Write the campaign and update ``index.json`` in gs://bucket/prefix. Returns the registry source."""
    import M_gcs
    read_json = read_json or M_gcs.read_json
    write_text = write_text or M_gcs.write_text
    base = f"gs://{bucket}/{prefix.strip('/')}"
    try:
        index = read_json(f"{base}/index.json")
    except Exception:
        index = {"campaigns": []}
    items = [c for c in index.get("campaigns", []) if c.get("id") != data["id"]]
    items.append({k: data[k] for k in ("id", "label", "country", "source", "campaign", "periodicity", "status")})
    write_text(f"{base}/{data['id']}.json", to_json(data))
    write_text(f"{base}/index.json", json.dumps({"campaigns": items}, ensure_ascii=False, indent=2) + "\n")
    return base


def ee_properties(asset_id):
    import ee
    return ee.FeatureCollection(asset_id).first().propertyNames().getInfo()


def run_new_campaign():
    """Five steps: region, sensors and folders, mosaics, filters, check and save."""
    import html

    import ipywidgets as widgets

    import M0_auth_config as m0
    from M_theme import note_html
    from M_wizard import Wizard

    config = m0.CONFIG or {}
    lang = config.get("language") or m0.GLOBAL_OPTS.get("LANGUAGE", "en")
    t = lambda key, **v: _t(lang, key, **v)  # noqa: E731
    wide = widgets.Layout(width="560px")
    style = {"description_width": "260px"}

    region = widgets.Text(description=t("region"), placeholder="acre", layout=wide, style=style)
    source = widgets.ToggleButtons(options=[("Monitor (Sentinel-2)", "monitor"), ({"pt": "Coleção", "es": "Colección"}.get(lang, "Collection") + " (Landsat)", "collection")],
                                   description=t("source"), style=style)
    folder = widgets.Text(value="MONITOR_01", description=t("folder"), layout=wide, style=style)
    gee_project = widgets.Text(value=config.get("gee_project", ""), description=t("gee_project"), layout=wide, style=style)
    sensors = widgets.SelectMultiple(options=SENSORS, value=("sentinel2",), description=t("sensors"), rows=4, style=style)
    years = widgets.IntRangeSlider(value=(2025, 2026), min=1985, max=2030, description=t("years"), style=style,
                                   layout=wide)
    gcs_root = widgets.Text(description=t("gcs_root"), layout=wide, style=style)
    gee_root = widgets.Text(description=t("gee_root"), layout=wide, style=style)
    asset_regions = widgets.Text(description=t("asset_regions"), layout=widgets.Layout(width="760px"), style=style)
    region_property = widgets.Text(value="region_nam", description=t("region_property"), layout=wide, style=style)
    lulc_asset = widgets.Text(description=t("lulc_asset"), layout=widgets.Layout(width="760px"), style=style)
    lulc_classes = widgets.Text(value="31, 33, 34", description=t("lulc_classes"), layout=wide, style=style)
    min_pixels = widgets.BoundedIntText(value=2, min=0, max=100, description=t("min_pixels"), style=style)
    from M_mosaics import all_methods
    methods = widgets.Text(value="minnbr, minnbr_buffer", description=t("methods"),
                           placeholder=", ".join(all_methods()), layout=widgets.Layout(width="760px"), style=style)
    export_bands = widgets.Text(value=", ".join(DEFAULT_EXPORT_BANDS), description=t("export_bands"),
                                layout=widgets.Layout(width="760px"), style=style)
    model_bands = widgets.Text(value=", ".join(DEFAULT_MODEL_BANDS), description=t("model_bands"),
                               layout=widgets.Layout(width="760px"), style=style)
    mosaics_help = widgets.HTML(note_html(html.escape(t("mosaics_help", known=", ".join(all_methods())))))
    prob = widgets.BoundedIntText(value=0, min=0, max=100, description=t("prob"), style=style)
    report = widgets.HTML()
    save_box = widgets.HBox()
    saved = widgets.HTML()

    def on_source(change):
        new = change["new"]
        folder.value = "MONITOR_01" if new == "monitor" else "COLLECTION_01"
        sensors.value = ("sentinel2",) if new == "monitor" else ("landsat",)
    source.observe(on_source, names="value")

    def fill_paths():
        if not region.value.strip():
            return
        paths = suggest_paths(region.value.strip().lower(), folder.value.strip().upper(), gee_project.value.strip())
        for box, key in ((gcs_root, "gcs_root"), (gee_root, "gee_root"), (asset_regions, "asset_regions")):
            if not box.value.strip():
                box.value = paths[key]

    def current():
        classes = [int(c) for c in re.findall(r"\d+", lulc_classes.value)]
        return draft_campaign(region.value, folder.value, source.value, sensors.value, gee_project.value,
                              gcs_root.value, gee_root.value, asset_regions.value, years.value[0], years.value[1],
                              region_property.value, mosaic_methods=parse_bands(methods.value.lower()),
                              export_bands=parse_bands(export_bands.value), model_bands=parse_bands(model_bands.value),
                              filters={"lulc_asset": lulc_asset.value.strip() or None, "lulc_classes_to_mask": classes,
                                       "min_connected_pixels": min_pixels.value, "prob_threshold_pct": prob.value})

    def check():
        data = current()
        problems = check_campaign(data, lang, asset_properties=ee_properties)
        notes = [note_html(html.escape(msg), tone=tone) for tone, msg in problems]
        errors = [p for p in problems if p[0] == "error"]
        if not errors:
            notes.insert(0, note_html("✓ " + html.escape(t("ok")), tone="ok"))
            gh = widgets.HTML(f"<a href='{html.escape(github_new_file_url(data))}' target='_blank'>"
                              f"{html.escape(t('save_github'))}</a>")
            to_bucket = widgets.Button(description=t("save_gcs"), icon="cloud-upload")
            download = widgets.Button(description=t("download"), icon="download")

            def on_bucket(_b):
                base = save_to_bucket(data, config.get("bucket", "mapbiomas-fire"))
                saved.value = note_html(html.escape(t("saved_gcs", path=f"{base}/{data['id']}.json", source=base)), tone="ok")

            def on_download(_b):
                path = f"{data['id']}.json"
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(to_json(data))
                try:
                    from google.colab import files
                    files.download(path)
                except ImportError:
                    saved.value = note_html(html.escape(path), tone="ok")
            to_bucket.on_click(on_bucket)
            download.on_click(on_download)
            save_box.children = (gh, to_bucket, download)
        else:
            save_box.children = ()
        report.value = "".join(notes) + f"<pre style='font-size:11px'>{html.escape(to_json(data))}</pre>"
        wiz.set_summary([("id:", data["id"]), (t("years") + ":", f"{data['year_start']}–{data['year_end']}")])
        return False  # stay on the last step

    wiz = Wizard(t("title"), t("subtitle"), t("steps"))
    wiz.set_page(0, region, source, folder, gee_project)
    wiz.set_page(1, sensors, years, gcs_root, gee_root, asset_regions, region_property)
    wiz.set_page(2, mosaics_help, methods, export_bands, model_bands)
    wiz.set_page(3, lulc_asset, lulc_classes, min_pixels, prob)
    wiz.set_page(4, report, save_box, saved)
    wiz.on_enter(1, fill_paths)
    wiz.on_enter(4, check)
    wiz.set_action(4, t("check"), check, then_next=False)
    return wiz.display()
