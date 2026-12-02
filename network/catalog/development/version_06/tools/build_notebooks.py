"""Build the library of Colab notebooks (version_06): one notebook per step.

Every notebook in ``notebooks/`` is generated here from ``fire_catalog.library``:

- a title cell (what the notebook does, previous and next notebook);
- "0 · Install", a Colab form (package version, test branch) that installs
  ``mapbiomas-fire-catalog``;
- "0 · Connect", a Colab form (campaign, language, Earth Engine project; under Advanced
  the campaign folder, bucket and registry) that calls ``fire_catalog.start.start``;
- the cells of its step, which read the years and periodicity from the campaign.

The campaign list of the form comes from the shared registry
(``network/catalog/campaigns``); a campaign that is not listed can be typed.
Run from anywhere:

    python network/catalog/development/version_06/tools/build_notebooks.py
    python network/catalog/development/version_06/tools/build_notebooks.py --check   # CI: fail if outdated
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

VERSION_DIR = Path(__file__).resolve().parents[1]
NOTEBOOKS = VERSION_DIR / "notebooks"
CAMPAIGNS = VERSION_DIR.parents[1] / "campaigns"  # shared registry (network/catalog/campaigns)
REPO_SUBDIR = "network/catalog/development/version_06"
PACKAGE = "mapbiomas-fire-catalog"
DEFAULT_CAMPAIGN = "brazil.monitor_01"

sys.path.insert(0, str(VERSION_DIR / "src"))
from fire_catalog import library  # noqa: E402

LANGUAGE_LABELS = {"pt": "Português", "en": "English", "es": "Español"}
# Interface language suggested for each country (the person can change it in the form).
COUNTRY_LANGUAGE = {"brazil": "pt"}

# Notebooks that are not part of the library but stay in the folder.
KEEP = {"validate_gcs_export.ipynb"}


def load_campaigns():
    campaigns = {}
    for path in sorted(CAMPAIGNS.glob("*.json")):
        if path.name == "index.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        campaigns[data["id"]] = data
    return campaigns


def lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def markdown(cell_id, text, **metadata):
    return {"cell_type": "markdown", "metadata": {"id": cell_id, **metadata}, "source": lines(text)}


def form(cell_id, text):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {"cellView": "form", "id": cell_id}, "outputs": [], "source": lines(text)}


def code(cell_id, text):
    return {"cell_type": "code", "execution_count": None, "metadata": {"id": cell_id}, "outputs": [], "source": lines(text)}


def badge(name):
    url = library.colab_url(name)
    return f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def link(name):
    return f"[{name}]({library.colab_url(name)})" if name else "—"


def intro_cell(name):
    title, what = library.describe(name, "en")
    previous, following = library.neighbours(name)
    modules = next(n[1] for n in library.NOTEBOOKS if n[0] == name)
    nav = (f"**Before:** {link(previous)} · **Next:** {link(following)}"
           if not name.startswith("9") else "**Library:** then go to " + link("01_preparar"))
    return markdown("intro", f"""# MapBiomas Fire Catalog · {name[:2]} · {title}

{what}

**Modules:** {modules} · {nav}

## How to use

1. Run **0 · Install** once, then **0 · Connect** (▶) after choosing the campaign. Authorize Earth Engine when Colab asks.
2. Run the cells below from top to bottom. Each step reads what the previous one saved in GCS and GEE.

This notebook is the same for every campaign (country, state, biome): the campaign comes from the
shared registry (`network/catalog/campaigns`). The code comes from the `{PACKAGE}` package (PyPI).
Re-running is safe: what already exists is skipped.
""")


M0_MD = """## [M0] — Install and connect

Two cells. **0 · Install** puts the catalog package in this Colab (run it once per session; the version and test branch are there, change them only if someone asks). **0 · Connect** picks the campaign, the language and the Earth Engine project, fills every path from the campaign file and signs in to Earth Engine and GCS in the cell itself.
"""


def install_cell():
    return form("m0_install", f"""#@title 0 · Install the catalog package
#@markdown Run once per Colab session. Change only if someone asks: a PyPI version (empty = latest stable) or a GitHub branch to test.
VERSION = ''  #@param {{type:"string"}}
TEST_BRANCH = ''  #@param {{type:"string"}}

import re, subprocess, sys
FROM_GITHUB = 'git+https://github.com/mapbiomas/brazil-fire.git@{{}}#subdirectory={REPO_SUBDIR}'
def pip_install(package):
    # install quietly; return the last lines of pip's error when it fails
    print('Installing', package, '…')
    run = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', package],
                         capture_output=True, text=True)
    if run.returncode == 0:
        return ''
    return '\\n'.join((run.stderr or run.stdout or '').strip().splitlines()[-6:]) or f'pip exit code {{run.returncode}}'

if TEST_BRANCH.strip():
    candidates = [FROM_GITHUB.format(TEST_BRANCH.strip())]
else:  # PyPI first, then the repository's main branch
    candidates = ['{PACKAGE}' + (f'=={{VERSION.strip()}}' if VERSION.strip() else ''), FROM_GITHUB.format('main')]
errors = []
for package in candidates:
    error = pip_install(package)
    if not error:
        break
    errors.append(f'{{package}}\\n{{error}}')
else:
    raise RuntimeError(
        'Could not install the catalog package.\\n\\n' + '\\n\\n'.join(errors) + '\\n\\n'
        'If this version is not on PyPI or on main yet, fill TEST_BRANCH above '
        '(the branch of this notebook, e.g. catalog/version-06) and run this cell again.')
for name in [m for m in sys.modules if m.split('.')[0] == 'fire_catalog' or re.match(r'M\\d*_', m)]:
    del sys.modules[name]  # use the version just installed without restarting Colab

import fire_catalog
print('✓ MapBiomas Fire Catalog', fire_catalog.__version__, '· next: 0 · Connect')
""")


def m0_cell(campaign, choices):
    language = LANGUAGE_LABELS[COUNTRY_LANGUAGE.get(campaign["country"], "es")]
    options = ", ".join(f'"{c}"' for c in choices)
    languages = ", ".join(f'"{label}"' for label in LANGUAGE_LABELS.values())
    return form("m0", f"""#@title 0 · Connect (campaign, language, Earth Engine)
#@markdown Campaign (country and product) to run. A campaign that is not in the list can be typed:
CAMPAIGN = '{campaign['id']}'  #@param [{options}] {{allow-input: true}}
#@markdown Language of the interface:
LANGUAGE = '{language}'  #@param [{languages}]
#@markdown Earth Engine project that runs the tasks (your account needs access to it):
GEE_PROJECT = 'mapbiomas-fire-485203'  #@param {{type:"string"}}
#@markdown ---
#@markdown **Advanced** (change only if someone asks). Campaign folder: empty = the campaign's own (e.g. MONITOR_01); MONITOR_DEV tests without touching the official folder.
CAMPAIGN_FOLDER = ''  #@param {{type:"string"}}
#@markdown Google Cloud Storage bucket of the catalog:
GCS_BUCKET = 'mapbiomas-fire'  #@param {{type:"string"}}
#@markdown Campaign registry (empty = network/catalog/campaigns on GitHub, or the test branch of 0 · Install). Also github@<branch>, gs://bucket/prefix or a URL; several separated by commas:
CAMPAIGNS_SOURCE = ''  #@param {{type:"string"}}

try:
    from fire_catalog.start import start
except ImportError:
    raise RuntimeError('Run "0 · Install the catalog package" first, then this cell.') from None
TEST_BRANCH = globals().get('TEST_BRANCH', '')  # from 0 · Install
CAMPAIGNS_SOURCE = CAMPAIGNS_SOURCE.strip() or (f'github@{{TEST_BRANCH.strip()}}' if TEST_BRANCH.strip() else '')
# Signing in runs here, in the cell (not from a button), so Colab can show its prompt.
session = start(CAMPAIGN, language=LANGUAGE, gee_project=GEE_PROJECT, gcs_bucket=GCS_BUCKET,
                campaign_folder=CAMPAIGN_FOLDER, campaigns_source=CAMPAIGNS_SOURCE)
""")


GUIDE_WHERE = """#### Where things are saved

```
GCS {gcs_library_images_prefix}/LIBRARY_IMAGES/{SENSOR}/{PERIODICITY}/{MOSAIC}/{period}/
    CHUNKS/  (M1)    COG/  (M2)

GCS {gcs_campaigns_prefix}/{campaign}/
    LIBRARY_SAMPLES/                    M3  sample_{id}_{region}_{period}.csv
    LIBRARY_MODELS/{model}/             M4  weights, metadata, metrics
    LIBRARY_CLASSIFICATIONS/{model}/
        CLASSIFIED_TILES/               M5  tile_{region}_{cell}_{period}.tif
        CLASSIFIED_REGION/              M6  region_{region}_{model}_{period}.tif
        STATS/                          M6  stats_tile.csv, stats_region.csv

GEE {gee_campaigns_prefix}/{campaign}/
    AUXILIARY/                          M0  fire regions
    LIBRARY_SAMPLES/                    M3  sample polygons
    LIBRARY_CLASSIFICATIONS/REGIONAL/   M6  probability + dayOfYear per region
    LIBRARY_CLASSIFICATIONS/FILTERED/   M7  ft00, ft01, ft02, ft03
    PRE_PUBLIC/                         M9  promoted versions
```

Model name: `training_{id}_{shortname}_{sensor}` (e.g. `training_0001_amazon_sentinel2`).
"""

GUIDE_GOOD = """#### Good to know

- Colab and its disk are temporary. Everything that matters is saved in GCS and GEE, so a session that drops can be resumed: run cell 0 again and the step skips what is done.
- In the selection lists, **Select remaining** marks only pending items; re-marking a green (done) item overwrites it.
- Access comes from the Google Group of the catalog. If cell 0 or the panel shows a warning about GEE or GCS, ask to join the group.
"""


def library_table():
    rows = ["| Notebook | Modules | What it does |", "|---|---|---|"]
    for name, modules, _role, texts in library.NOTEBOOKS:
        rows.append(f"| {link(name)} | {modules} | {texts['en'][1]} |")
    return "#### The library\n\n" + "\n".join(rows) + "\n"


PANEL_MD = """## Campaign panel

What already exists for the campaign at each stage (read from GCS and GEE listings, never pixels) and where to continue. Skip the sections whose stage is already done.
"""

PANEL = """# What exists for this campaign and where to continue
from M_panel import run_panel
from fire_catalog.library import colab_url
panel = run_panel(notebook_url=colab_url)"""

M1_MD = """## [M1] — Export (GEE → GCS)

One mosaic per period (`minnbr`: the lowest-NBR observation, where a burn scar shows best), exported from Earth Engine to GCS in chunks. Choose the months, check the estimate, export.
"""
M1 = """# M1 in steps: choose months, check the estimate, export, see the result
from M1_wizard import run_m1
ui_m1 = run_m1(years=session.years)"""

M2_MD = """## [M2] — Mosaic assembly (COG)

Joins the exported chunks into Cloud-Optimized GeoTIFFs per region and period. To inspect exports and errors, use [validate_gcs_export](https://colab.research.google.com/github/mapbiomas/brazil-fire/blob/main/network/catalog/development/version_06/notebooks/validate_gcs_export.ipynb).
"""
M2 = """# M2 in steps: choose mosaics, check the estimate, assemble the COGs, see the result
from M2_wizard import run_m2
ui_m2 = run_m2(years=session.years)"""

M3_MD = """## [M3] — Samples (GEE toolkit)

M3 stays a Code Editor script (the toolkit): draw `fire` and `notFire` polygons for each region and period over the mosaics. They are exported to GEE and GCS with their metadata (sensor, date, region, campaign).
"""
M3 = """# The toolkit runs in the Earth Engine Code Editor: what it reads and writes, and whether it already ran
from M_gee_steps import show_gee_steps
show_gee_steps(["m3"])"""
M3_INVENTORY = """# Samples already in GCS for this campaign (what M4 will train on)
from M3_inventory import show_sample_inventory
samples = show_sample_inventory()"""

M4_MD = """## [M4] — Training

A neural network (DNN) learns burned vs. unburned from the samples. Choose samples, bands and network, follow the live panel, compare models.
"""
M4 = """# M4 in steps: samples, bands and network, live training, comparison
from M4_wizard import run_m4
ui_m4 = run_m4()"""

M5_MD = """## [M5] — Classification

The model scans each region tile by tile and saves, for every pixel, the burn probability (x1000) and the day of the burn (int16 GeoTIFF, nodata `-9999`). Because the probability is kept, a stricter cut can be tested later without classifying again.
"""
M5 = """# M5 in steps: choose, check the plan, classify with the live map
from M5_wizard import run_m5
ui_m5 = run_m5(years=session.years, periodicity_active=session.periodicities)"""

M6_MD = """## [M6] — Publication

Regional mosaics, statistics and upload to Earth Engine as ImageCollections, with a dashboard of the batch.
"""
M6 = """# M6 in steps: what is ready, check, publish, dashboard
from M6_wizard import run_m6
ui_m6 = run_m6()"""

M7_MD = """## [M7] — Filters (ft00 → ft03)

**ft00:** choose one regional model per region (the choice is saved for the proposal) and build the national image of each period. **ft01-ft03:** probability, land use and temporal filters, with the parameters of the campaign file. Start with *Only show the plan* checked to see what would run.
"""
M7 = """from M7_ui import run_m7_ui
ui_m7 = run_m7_ui()"""

GEE_MD = """#### Or in the Earth Engine Code Editor

The same steps exist as Code Editor scripts. Each card says what the script reads and writes, opens it, lists the campaign values to use there and shows whether the step already ran.
"""
GEE_M7 = """from M_gee_steps import show_gee_steps
show_gee_steps(["ft00", "filters"])"""
GEE_M8_M9 = """from M_gee_steps import show_gee_steps
show_gee_steps(["m8", "m9"])"""

M8_MD = """## [M8] — Statistics

Burned area by region, filter stage and land-use class. Export the CSV (GCS by default), then read it back here to compare how much each filter removed from ft00.
"""
M8 = """from M8_ui import run_m8_ui
ui_m8 = run_m8_ui()"""

M9_MD = """## [M9] — Promotion to pre-official

Pick one image (proposal and stage) per period and copy it to `PRE_PUBLIC`. The copy keeps where it came from; unpromoting deletes only the copy.
"""
M9 = """from M9_ui import run_m9_ui
ui_m9 = run_m9_ui()"""

NEW_CAMPAIGN_MD = """## New campaign

Fill the form of the new region, check it, and save the campaign file. Then open a pull request with it in `network/catalog/campaigns/` (or keep it in your bucket and add it to `CAMPAIGNS_SOURCE`).
"""
NEW_CAMPAIGN = """# New campaign in steps: region, sensors and folders, filters, check and save
from M_new_campaign import run_new_campaign
ui_new = run_new_campaign()"""


# Heavy work starts from its own cell, under the interface: a button callback does not keep
# Colab busy, so its output gets lost and the runtime goes idle after hours.
RUN_CELL_PREFIX = "# ▶ Run "
RUN_CELLS = {
    "ui_m1 = run_m1(": ("M1", "send the chosen exports to Earth Engine", "ui_m1"),
    "ui_m2 = run_m2(": ("M2", "assemble the chosen COGs", "ui_m2"),
    "ui_m4 = run_m4(": ("M4", "train the model", "ui_m4"),
    "ui_m5 = run_m5(": ("M5", "classify the planned tiles", "ui_m5"),
    "ui_m6 = run_m6(": ("M6", "publish the chosen groups", "ui_m6"),
}


def run_cell_for(source):
    """The trigger cell that goes under an interface cell, or None."""
    hit = next((v for k, v in RUN_CELLS.items() if k in source), None)
    if hit is None:
        return None
    module, what, var = hit
    return (f"{RUN_CELL_PREFIX}{module}: {what} (choose in the interface above first).\n"
            f"# Keep this cell running until it ends; it can be run again, finished items are skipped.\n"
            f"{var}.run()")


def heavy(cell_id, text):
    """Interface cell plus, for the long steps, the cell that starts the work."""
    run = run_cell_for(text)
    return [code(cell_id, text)] + ([code(f"{cell_id}_run", run)] if run else [])


def step_cells(name):
    """Cells of each library notebook after cell 0 (the campaign panel opens every pipeline notebook)."""
    panel = [markdown("panel_md", PANEL_MD), code("panel", PANEL)]
    return {
        "01_preparar": panel + [markdown("m1_md", M1_MD), *heavy("m1", M1), markdown("m2_md", M2_MD),
                                *heavy("m2", M2), markdown("m3_md", M3_MD), code("m3", M3),
                                code("m3_inventory", M3_INVENTORY), markdown("library", library_table()),
                                markdown("where", GUIDE_WHERE), markdown("good", GUIDE_GOOD)],
        "02_mapear": panel + [markdown("m4_md", M4_MD), *heavy("m4", M4), markdown("m5_md", M5_MD),
                              *heavy("m5", M5), markdown("m6_md", M6_MD), *heavy("m6", M6)],
        "03_revisar_publicar": panel + [markdown("m7_md", M7_MD), code("m7", M7),
                                        markdown("gee_m7_md", GEE_MD), code("gee_m7", GEE_M7),
                                        markdown("m8_md", M8_MD), code("m8", M8),
                                        markdown("m9_md", M9_MD), code("m9", M9),
                                        markdown("gee_md", GEE_MD), code("gee_m8_m9", GEE_M8_M9)],
        "90_nova_campanha": [markdown("new_md", NEW_CAMPAIGN_MD), code("new", NEW_CAMPAIGN)],
    }[name]


def build(name, campaign, choices):
    cells = [intro_cell(name), markdown("m0_md", M0_MD), install_cell(),
             m0_cell(campaign, choices)] + step_cells(name)
    return {
        "cells": cells,
        "metadata": {"colab": {"provenance": [], "toc_visible": True},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0,
    }


def dump(notebook):
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def colab_links_csv():
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["notebook", "modulos", "papel", "titulo", "colab_url"])
    for name, modules, role, texts in library.NOTEBOOKS:
        writer.writerow([f"{name}.ipynb", modules, role, texts["pt"][0], library.colab_url(name)])
    return out.getvalue()


def colab_links_txt():
    rows = ["MapBiomas Fire Catalog - library of Colab notebooks",
            "Repository: https://github.com/mapbiomas/brazil-fire",
            f"Path: {REPO_SUBDIR}/notebooks",
            "The same notebooks serve every campaign: choose it in cell 0.", ""]
    for name, _modules, _role, texts in library.NOTEBOOKS:
        rows.append(f"{name:<26} {library.colab_url(name)}")
    return "\n".join(rows) + "\n"


def wanted_files(campaigns):
    choices = [cid for cid, c in campaigns.items() if c.get("status", "active") == "active"]
    campaign = campaigns.get(DEFAULT_CAMPAIGN) or next(iter(campaigns.values()))
    files = {NOTEBOOKS / f"{name}.ipynb": dump(build(name, campaign, choices)) for name in library.NAMES}
    files[VERSION_DIR / "COLAB_LINKS.csv"] = colab_links_csv()
    files[VERSION_DIR / "COLAB_LINKS.txt"] = colab_links_txt()
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only report files that are out of date")
    args = parser.parse_args(argv)
    files = wanted_files(load_campaigns())
    outdated = [p for p, text in files.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    extra = [p for p in NOTEBOOKS.glob("*.ipynb") if p not in files and p.name not in KEEP]
    if not args.check:
        for path in outdated:
            path.write_text(files[path], encoding="utf-8")
        for path in extra:  # old per-campaign notebooks: the library replaces them
            path.unlink()
    verb = "out of date" if args.check else "written"
    names = [p.name for p in outdated] + [f"{p.name} (removed)" for p in extra]
    print(f"{len(names)} file(s) {verb}" + (": " + ", ".join(names) if names else ""))
    return 1 if args.check and names else 0


if __name__ == "__main__":
    sys.exit(main())
