"""The library of Colab notebooks: one notebook per step, the same for every campaign.

Three notebooks follow the pipeline (prepare, map, review and publish) and one creates a
new campaign. The campaign is chosen in cell 0 of each notebook; nothing in a notebook depends on
the country or region. This list is the single source for the notebook generator
(``tools/build_notebooks.py``), the campaign panel and the GitHub Pages index.
"""

REPO = "mapbiomas/brazil-fire"
NOTEBOOKS_PATH = "network/catalog/development/version_06/notebooks"

# (name, modules, role, {lang: (title, what it does)})
NOTEBOOKS = (
    ("01_preparar", "M1 + M2 + M3", "operador", {
        "pt": ("Preparar", "Exporta os mosaicos do Earth Engine, monta os COGs e reúne as amostras desenhadas no toolkit GEE."),
        "en": ("Prepare", "Exports the Earth Engine mosaics, assembles the COGs and gathers the samples drawn in the GEE toolkit."),
        "es": ("Preparar", "Exporta los mosaicos de Earth Engine, arma los COG y reúne las muestras dibujadas en el toolkit GEE."),
    }),
    ("02_mapear", "M4 + M5 + M6", "operador", {
        "pt": ("Mapear", "Treina a rede com o painel ao vivo, classifica por tiles e publica os mosaicos regionais no Earth Engine."),
        "en": ("Map", "Trains the network with the live panel, classifies tile by tile and publishes the regional mosaics to Earth Engine."),
        "es": ("Mapear", "Entrena la red con el panel en vivo, clasifica por tiles y publica los mosaicos regionales en Earth Engine."),
    }),
    ("03_revisar_publicar", "M7 + M8 + M9", "revisor", {
        "pt": ("Revisar e publicar", "Filtros ft00–ft03, área queimada por etapa e promoção da versão escolhida a PRE_PUBLIC."),
        "en": ("Review and publish", "ft00–ft03 filters, burned area by stage and promotion of the chosen version to PRE_PUBLIC."),
        "es": ("Revisar y publicar", "Filtros ft00–ft03, área quemada por etapa y promoción de la versión elegida a PRE_PUBLIC."),
    }),
    ("90_nova_campanha", "—", "coordenador", {
        "pt": ("Nova campanha", "Cria a campanha de uma região nova: regiões, sensores, mosaicos, pastas e filtros. Valida e gera o arquivo."),
        "en": ("New campaign", "Creates the campaign of a new region: regions, sensors, mosaics, folders and filters. Validates and writes the file."),
        "es": ("Nueva campaña", "Crea la campaña de una región nueva: regiones, sensores, mosaicos, carpetas y filtros. Valida y genera el archivo."),
    }),
)

NAMES = tuple(n[0] for n in NOTEBOOKS)


def colab_url(name, ref="main"):
    """'Open in Colab' link of a library notebook (``name`` with or without .ipynb)."""
    name = name[:-6] if name.endswith(".ipynb") else name
    if name not in NAMES:
        raise KeyError(f"Unknown library notebook '{name}'. Available: {', '.join(NAMES)}")
    return f"https://colab.research.google.com/github/{REPO}/blob/{ref}/{NOTEBOOKS_PATH}/{name}.ipynb"


def describe(name, lang="en"):
    """(title, what it does) of a notebook in pt, en or es."""
    for item in NOTEBOOKS:
        if item[0] == name:
            texts = item[3]
            return texts.get(lang, texts["en"])
    raise KeyError(name)


def neighbours(name):
    """(previous, next) notebook names in the pipeline order (None at the ends; 90 stands alone)."""
    steps = [n for n in NAMES if not n.startswith("9")]
    if name not in steps:
        return None, None
    i = steps.index(name)
    return (steps[i - 1] if i else None), (steps[i + 1] if i + 1 < len(steps) else None)
