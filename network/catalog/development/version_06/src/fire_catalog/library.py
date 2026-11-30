"""The library of Colab notebooks: one notebook per step, the same for every campaign.

The campaign is chosen in cell 0 of each notebook; nothing in a notebook depends on
the country or region. This list is the single source for the notebook generator
(``tools/build_notebooks.py``), the campaign panel and the GitHub Pages index.
"""

REPO = "mapbiomas/brazil-fire"
NOTEBOOKS_PATH = "network/catalog/development/version_06/notebooks"

# (name, modules, role, {lang: (title, what it does)})
NOTEBOOKS = (
    ("00_painel_campanha", "M0", "todos", {
        "pt": ("Painel da campanha", "Conecta, confere o acesso e mostra o que já existe em cada etapa e qual é o próximo notebook."),
        "en": ("Campaign panel", "Connects, checks access and shows what already exists at each stage and which notebook comes next."),
        "es": ("Panel de la campaña", "Conecta, revisa el acceso y muestra lo que ya existe en cada etapa y cuál es el próximo notebook."),
    }),
    ("01_imagens", "M1 + M2", "operador", {
        "pt": ("Imagens", "Exporta os mosaicos do Earth Engine para o GCS e monta os COGs."),
        "en": ("Images", "Exports the Earth Engine mosaics to GCS and assembles the COGs."),
        "es": ("Imágenes", "Exporta los mosaicos de Earth Engine a GCS y arma los COG."),
    }),
    ("02_amostras", "M3", "operador", {
        "pt": ("Amostras", "Links do toolkit GEE para desenhar polígonos e o inventário das amostras já salvas."),
        "en": ("Samples", "GEE toolkit links to draw polygons and the inventory of the samples already saved."),
        "es": ("Muestras", "Enlaces del toolkit GEE para dibujar polígonos y el inventario de las muestras guardadas."),
    }),
    ("03_treino", "M4", "operador", {
        "pt": ("Treino", "Treina a rede com o painel ao vivo e compara os modelos."),
        "en": ("Training", "Trains the network with the live panel and compares models."),
        "es": ("Entrenamiento", "Entrena la red con el panel en vivo y compara los modelos."),
    }),
    ("04_classificacao", "M5", "operador", {
        "pt": ("Classificação", "Classifica por tiles com o mapa ao vivo."),
        "en": ("Classification", "Classifies tile by tile with the live map."),
        "es": ("Clasificación", "Clasifica por tiles con el mapa en vivo."),
    }),
    ("05_publicacao", "M6", "operador", {
        "pt": ("Publicação", "Mosaicos regionais, estatísticas e envio ao Earth Engine."),
        "en": ("Publication", "Regional mosaics, statistics and upload to Earth Engine."),
        "es": ("Publicación", "Mosaicos regionales, estadísticas y envío a Earth Engine."),
    }),
    ("06_pos_processamento", "M7", "revisor", {
        "pt": ("Pós-processamento", "ft00 (um modelo por região, imagem nacional) e os filtros ft01–ft03."),
        "en": ("Post-processing", "ft00 (one model per region, national image) and the ft01–ft03 filters."),
        "es": ("Posprocesamiento", "ft00 (un modelo por región, imagen nacional) y los filtros ft01–ft03."),
    }),
    ("07_estatisticas_promocao", "M8 + M9", "revisor", {
        "pt": ("Estatísticas e promoção", "Área queimada por etapa de filtro e promoção da versão escolhida a PRE_PUBLIC."),
        "en": ("Statistics and promotion", "Burned area by filter stage and promotion of the chosen version to PRE_PUBLIC."),
        "es": ("Estadísticas y promoción", "Área quemada por etapa de filtro y promoción de la versión elegida a PRE_PUBLIC."),
    }),
    ("90_nova_campanha", "—", "coordenador", {
        "pt": ("Nova campanha", "Cria a campanha de uma região nova: regiões, sensores, pastas e filtros. Valida e gera o arquivo."),
        "en": ("New campaign", "Creates the campaign of a new region: regions, sensors, folders and filters. Validates and writes the file."),
        "es": ("Nueva campaña", "Crea la campaña de una región nueva: regiones, sensores, carpetas y filtros. Valida y genera el archivo."),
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
