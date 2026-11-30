"""Cell 0 of the catalog notebooks: configure a campaign and connect, with clear messages.

Usage in Colab (after installing ``mapbiomas-fire-catalog``):

    from fire_catalog.start import start
    session = start("peru.monitor_01", language="Español", gee_project="mapbiomas-fire-485203")

Everything that used to be written by hand in ``set_global_opts(...)`` comes from
the campaign file (``campaigns/<country>.<campaign>.json``). Only what changes per
person stays in the form: campaign, language, Earth Engine project and bucket.
A new country or region is a new campaign file, not a new cell 0.
"""
import os
import shutil
import subprocess
from html import escape

import fire_catalog  # noqa: F401  (puts fire_catalog/core on sys.path)

DEFAULT_GEE_PROJECT = "mapbiomas-fire-485203"  # Earth Engine project that runs the tasks
DEFAULT_GCS_BUCKET = "mapbiomas-fire"

LANGUAGES = {
    "português": "pt", "portugues": "pt", "pt": "pt", "pt-br": "pt",
    "english": "en", "inglês": "en", "en": "en",
    "español": "es", "espanol": "es", "es": "es",
}

TEXTS = {
    "pt": {
        "connected": "Pronto · {label}",
        "summary": "Sensor {sensor} · {periodicity} · mosaicos {mosaics} · Earth Engine {project} · bucket {bucket}",
        "next": "Agora rode as células abaixo, de cima para baixo. O 00_painel_campanha mostra o que já existe e qual notebook vem depois.",
        "gee_failed": "Não foi possível conectar ao Earth Engine",
        "gee_hint": "Confira se a sua conta tem acesso ao projeto “{project}” ou escreva outro em GEE_PROJECT e rode a célula 0 de novo.",
        "gcs_warn": "O Earth Engine conectou, mas o bucket gs://{bucket} não respondeu com a conta de serviço.",
        "gcs_hint": "Peça para entrar no grupo da conta de serviço. Enquanto isso, as etapas que leem o GCS podem falhar.",
        "gdal": "Instalando GDAL (gdalbuildvrt, gdal_translate) para o M2…",
        "registry_warn": "Não consegui ler o registro de campanhas em {source}; usando a cópia que vem no pacote.",
        "unknown_campaign": "Campanha “{campaign}” não existe. Disponíveis: {choices}",
    },
    "en": {
        "connected": "Ready · {label}",
        "summary": "Sensor {sensor} · {periodicity} · mosaics {mosaics} · Earth Engine {project} · bucket {bucket}",
        "next": "Now run the cells below, from top to bottom. 00_painel_campanha shows what already exists and which notebook comes next.",
        "gee_failed": "Could not connect to Earth Engine",
        "gee_hint": "Check that your account can use the project “{project}”, or type another one in GEE_PROJECT and run cell 0 again.",
        "gcs_warn": "Earth Engine is connected, but gs://{bucket} did not answer with the service account.",
        "gcs_hint": "Ask to join the service-account group. Until then, steps that read GCS may fail.",
        "gdal": "Installing GDAL (gdalbuildvrt, gdal_translate) for M2…",
        "registry_warn": "Could not read the campaign registry at {source}; using the copy shipped in the package.",
        "unknown_campaign": "Campaign “{campaign}” does not exist. Available: {choices}",
    },
    "es": {
        "connected": "Listo · {label}",
        "summary": "Sensor {sensor} · {periodicity} · mosaicos {mosaics} · Earth Engine {project} · bucket {bucket}",
        "next": "Ahora ejecute las celdas de abajo, de arriba hacia abajo. 00_painel_campanha muestra lo que ya existe y qué notebook sigue.",
        "gee_failed": "No fue posible conectar con Earth Engine",
        "gee_hint": "Verifique que su cuenta tenga acceso al proyecto “{project}” o escriba otro en GEE_PROJECT y ejecute la celda 0 de nuevo.",
        "gcs_warn": "Earth Engine conectó, pero gs://{bucket} no respondió con la cuenta de servicio.",
        "gcs_hint": "Pida ingresar al grupo de la cuenta de servicio. Mientras tanto, los pasos que leen GCS pueden fallar.",
        "gdal": "Instalando GDAL (gdalbuildvrt, gdal_translate) para el M2…",
        "registry_warn": "No pude leer el registro de campañas en {source}; uso la copia que viene en el paquete.",
        "unknown_campaign": "La campaña “{campaign}” no existe. Disponibles: {choices}",
    },
}


def language_code(language):
    """'Español' / 'es' / 'English'… -> 'pt' | 'en' | 'es' (default 'en')."""
    return LANGUAGES.get(str(language or "").strip().lower(), "en")


def _t(lang, key, **values):
    return TEXTS.get(lang, TEXTS["en"])[key].format(**values)


def campaign_choices(status="active"):
    """Campaign ids for the form dropdown (e.g. 'peru.monitor_01')."""
    from M_campaigns import list_campaigns
    return [c.id for c in list_campaigns() if status is None or c.status == status]


def build_options(campaign_id, language="en", gee_project=None, gcs_bucket=None, mosaic_methods=None):
    """Arguments for ``set_global_opts`` derived from the campaign file.

    Same values the version_04 notebooks wrote by hand. ``gee_project`` is the
    project that runs the Earth Engine tasks; asset paths stay those of the campaign.
    """
    from M_campaigns import get_campaign
    try:
        campaign = get_campaign(campaign_id)
    except KeyError as exc:
        lang = language_code(language)
        raise ValueError(_t(lang, "unknown_campaign", campaign=campaign_id,
                            choices=", ".join(campaign_choices(status=None)))) from exc
    return dict(
        country=campaign.country,
        campaign=campaign.campaign,
        sensor=campaign.sensors[0] if len(campaign.sensors) == 1 else list(campaign.sensors),
        periodicity=campaign.periodicity,
        mosaic_methods=list(mosaic_methods or campaign.mosaic_methods),
        personal_task_flag=campaign.personal_task_flag,
        language=language_code(language),
        gcs_bucket=(gcs_bucket or DEFAULT_GCS_BUCKET).strip(),
        gcs_library_images_prefix=campaign.gcs_root,
        gcs_campaigns_prefix=campaign.gcs_root,
        gee_project=(gee_project or DEFAULT_GEE_PROJECT).strip(),
        gee_library_images_prefix=campaign.gee_root,
        gee_campaigns_prefix=campaign.gee_root,
        asset_regions=campaign.asset_regions,
    )


def in_colab():
    return "COLAB_RELEASE_TAG" in os.environ or "COLAB_BACKEND_VERSION" in os.environ


def ensure_gdal(lang="en", run=subprocess.run):
    """Install the GDAL command-line tools on Colab when they are missing (M2 needs them)."""
    if shutil.which("gdalbuildvrt") and shutil.which("gdal_translate"):
        return True
    if not (in_colab() and shutil.which("apt-get")):
        from M0_auth_config import ensure_gdal_path
        ensure_gdal_path()
        return bool(shutil.which("gdalbuildvrt"))
    print(_t(lang, "gdal"))
    run(["apt-get", "update", "-qq"], check=False, capture_output=True)
    run(["apt-get", "install", "-y", "-qq", "gdal-bin"], check=False, capture_output=True)
    return bool(shutil.which("gdalbuildvrt"))


class Session:
    """What cell 0 configured: options, campaign and the status card shown in the notebook."""

    def __init__(self, campaign_id, options, show=True):
        self.campaign_id = campaign_id
        self.options = options
        self.lang = options["language"]
        self.ok = False
        self.gcs_ok = None
        self.error = None
        self._show = show
        self.widget = None

    @property
    def campaign(self):
        from M_campaigns import get_campaign
        return get_campaign(self.campaign_id)

    @property
    def years(self):
        """Years of the campaign file (year_start..year_end): the library notebooks pass them on."""
        return self.campaign.years

    @property
    def periodicities(self):
        return [self.campaign.periodicity]

    def _card(self, html):
        if not self._show:
            return
        import ipywidgets as widgets
        from IPython.display import display
        from M_theme import style_widget
        if self.widget is None:
            self.body = widgets.HTML()
            self.widget = widgets.VBox([style_widget(), self.body])
            self.widget.add_class("fc-root")
            display(self.widget)
        self.body.value = html

    def summary_html(self):
        from M_campaigns import get_campaign
        from M_theme import note_html
        o = self.options
        label = get_campaign(self.campaign_id).label
        parts = []
        if self.ok:
            parts.append(note_html("✓ " + escape(_t(self.lang, "connected", label=label)),
                                   escape(_t(self.lang, "summary",
                                             sensor=o["sensor"], periodicity=o["periodicity"],
                                             mosaics=", ".join(o["mosaic_methods"]),
                                             project=o["gee_project"], bucket=o["gcs_bucket"]))
                                   + "<br>" + escape(_t(self.lang, "next")), tone="ok"))
            if self.gcs_ok is False:
                parts.append(note_html(escape(_t(self.lang, "gcs_warn", bucket=o["gcs_bucket"])),
                                       escape(_t(self.lang, "gcs_hint")), tone="warn"))
        else:
            first_line = str(self.error or "").strip().splitlines()[:1]
            detail = escape(_t(self.lang, "gee_hint", project=o["gee_project"]))
            if first_line:
                detail += f"<br><code>{escape(first_line[0][:300])}</code>"
            parts.append(note_html(escape(_t(self.lang, "gee_failed")), detail, tone="error"))
        return "".join(parts)

    def connect(self, set_global_opts=None, authenticate=None, print_config=None):
        import M0_auth_config as m0
        set_global_opts = set_global_opts or m0.set_global_opts
        authenticate = authenticate or m0.authenticate
        print_config = print_config or m0.print_config
        set_global_opts(**self.options)
        if isinstance(getattr(m0, "CONFIG", None), dict):
            m0.CONFIG["campaign_id"] = self.campaign_id  # read by the panel and the library notebooks
            from M_campaigns import apply_campaign_bands, get_campaign
            apply_campaign_bands(get_campaign(self.campaign_id), m0.CONFIG)  # bands_all, export_bands, model_bands
        try:
            authenticate()
        except Exception as exc:  # GEE refused: explain instead of a long traceback
            self.error = exc
            self.ok = False
            self._card(self.summary_html())
            return self
        check = getattr(m0, "LAST_AUTH_CHECK", None) or {}
        self.ok = check.get("gee", True)
        self.gcs_ok = check.get("gcs")
        if not self.ok:
            self.error = "ee.Number(1).getInfo() failed"
        print_config()
        self._card(self.summary_html())
        return self

    def require(self):
        if not self.ok:
            raise RuntimeError(_t(self.lang, "gee_failed") + ". " +
                               _t(self.lang, "gee_hint", project=self.options["gee_project"]))
        return self


DEFAULT_REGISTRY = "github"  # network/catalog/campaigns on the main branch


def use_registry(campaigns_source=None):
    """Point the campaign registry at ``campaigns_source`` (comma-separated, see M_campaigns).

    Empty = the shared registry on GitHub (main). Returns the errors of sources that
    could not be read; the bundled snapshot is used for those.
    """
    from M_campaigns import LAST_LOAD, load_campaigns, set_registry
    if isinstance(campaigns_source, (list, tuple)):
        sources = list(campaigns_source)
    else:
        sources = [s for s in str(campaigns_source or "").split(",") if s.strip()]
    set_registry(*(sources or [DEFAULT_REGISTRY]))
    load_campaigns(refresh=True)
    return list(LAST_LOAD["errors"])


def start(campaign, language="English", gee_project=None, gcs_bucket=None, mosaic_methods=None,
          install_gdal=True, show=True, campaign_folder=None, campaigns_source=None):
    """Configure the campaign, install GDAL if needed, authenticate and show a status card.

    ``campaign_folder`` (e.g. ``MONITOR_DEV``) runs the same campaign under another folder.
    ``campaigns_source`` chooses the campaign registry (default: GitHub main; also
    ``github@<branch>``, a folder, an https URL or ``gs://bucket/prefix``).
    """
    registry_errors = use_registry(campaigns_source)
    if registry_errors:
        lang = language_code(language)
        for error in registry_errors:
            print("[CAMPAIGNS][WARN]", _t(lang, "registry_warn", source=error.split(": ")[0]))
    if campaign_folder and str(campaign_folder).strip():
        from M_campaigns import with_campaign_folder
        campaign = with_campaign_folder(campaign, campaign_folder)
    options = build_options(campaign, language=language, gee_project=gee_project,
                            gcs_bucket=gcs_bucket, mosaic_methods=mosaic_methods)
    if install_gdal:
        ensure_gdal(options["language"])
    return Session(campaign, options, show=show).connect()
