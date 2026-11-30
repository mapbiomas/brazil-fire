"""Rebuild the setup cells of every campaign notebook (version_06).

The module cells (M1-M9) of each notebook are kept as they are. This script
rewrites, in every ``notebooks/<campaign>.ipynb``:

- the title cell (campaign, sensor, periodicity and how to use);
- the "Advanced settings" form (package version, test branch, bucket);
- cell 0, a Colab form (campaign, language, Earth Engine project) that installs
  ``mapbiomas-fire-catalog`` and calls ``fire_catalog.start.start``.

The 16 notebooks differ only in the default campaign of the form, so a change
to cell 0 is made here once. Run from the repository root:

    python network/catalog/development/version_06/tools/build_notebooks.py
    python network/catalog/development/version_06/tools/build_notebooks.py --check   # CI: fail if outdated
"""
import argparse
import json
import re
import sys
from pathlib import Path

VERSION_DIR = Path(__file__).resolve().parents[1]
NOTEBOOKS = VERSION_DIR / "notebooks"
CAMPAIGNS = VERSION_DIR.parents[1] / "campaigns"  # shared registry (network/catalog/campaigns)
REPO_SUBDIR = "network/catalog/development/version_06"
PACKAGE = "mapbiomas-fire-catalog"

LANGUAGE_LABELS = {"pt": "Português", "en": "English", "es": "Español"}
# Interface language suggested for each country (the person can change it in the form).
COUNTRY_LANGUAGE = {"brazil": "pt"}

SETUP_IDS = ("intro", "advanced_md", "advanced", "m0_md", "m0")
POST_IDS = ("m3_inventory", "m7_md", "m7", "m8_md", "m8", "m9_md", "m9", "post_gee")


def load_campaigns():
    campaigns = {}
    for path in sorted(CAMPAIGNS.glob("*.json")):
        if path.name == "index.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        campaigns[data["id"]] = data
    return campaigns


def notebook_name(campaign):
    return f"{campaign['campaign'].lower()}_{campaign['country']}.ipynb"


def lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def markdown(cell_id, text, **metadata):
    return {"cell_type": "markdown", "metadata": {"id": cell_id, **metadata}, "source": lines(text)}


def form(cell_id, text):
    return {"cell_type": "code", "execution_count": None,
            "metadata": {"cellView": "form", "id": cell_id}, "outputs": [], "source": lines(text)}


def intro_cell(campaign):
    country = campaign["country"].capitalize()
    return markdown("intro", f"""# MapBiomas Fire Catalog · {country} · {campaign['campaign']}

**Campaign:** `{campaign['id']}` | **Target:** `{', '.join(campaign.get('targets') or ['burned_area'])}` | **Sensor:** {', '.join(campaign['sensors'])} | **Periodicity:** {campaign['periodicity']}

## How to use

1. Run **0 · Connect and configure** (▶). Authorize Earth Engine when Colab asks.
2. Run the module cells from top to bottom: **M1 → M2 → M3 → M4 → M5 → M6**. Each one reads what the previous one saved.
3. Post-processing runs here too: **M7** (model per region and filters) → **M8** (statistics) → **M9** (promotion). The Code Editor scripts stay linked at the end as a reference.

The code comes from the `{PACKAGE}` package (PyPI). Re-running is safe: what already exists in GCS is skipped.
""")


ADVANCED_MD = """## ⚙️ Advanced settings

Change only if someone asks you to. If you change them, run the cell below **before** cell 0.
"""

ADVANCED = """#@title Advanced settings (optional)
#@markdown Package version from PyPI (empty = latest stable), or a GitHub branch to test:
VERSION = ''  #@param {type:"string"}
TEST_BRANCH = ''  #@param {type:"string"}
#@markdown Google Cloud Storage bucket of the catalog:
GCS_BUCKET = 'mapbiomas-fire'  #@param {type:"string"}
#@markdown Campaign registry (empty = network/catalog/campaigns on GitHub). Also github@<branch>, gs://bucket/prefix or a URL; several separated by commas:
CAMPAIGNS_SOURCE = ''  #@param {type:"string"}
"""

M0_MD = """## [M0] — Connect and configure

Pick the campaign, the language and the Earth Engine project, then run (▶). The cell installs the catalog package, fills every path from the campaign file and connects to Earth Engine and GCS.
"""


def m0_cell(campaign, choices):
    language = LANGUAGE_LABELS[COUNTRY_LANGUAGE.get(campaign["country"], "es")]
    options = ", ".join(f'"{c}"' for c in choices)
    languages = ", ".join(f'"{label}"' for label in LANGUAGE_LABELS.values())
    return form("m0", f"""#@title 0 · Connect and configure
#@markdown Campaign (country and product) to run. A campaign that is not in the list can be typed:
CAMPAIGN = '{campaign['id']}'  #@param [{options}] {{allow-input: true}}
#@markdown Campaign folder (empty = the campaign's own, e.g. MONITOR_01). Type MONITOR_DEV to test without touching the official folder:
CAMPAIGN_FOLDER = ''  #@param {{type:"string"}}
#@markdown Language of the interface:
LANGUAGE = '{language}'  #@param [{languages}]
#@markdown Earth Engine project that runs the tasks (your account needs access to it):
GEE_PROJECT = 'mapbiomas-fire-485203'  #@param {{type:"string"}}

import re, subprocess, sys
VERSION = globals().get('VERSION', '')  # set in "Advanced settings", if someone asked
TEST_BRANCH = globals().get('TEST_BRANCH', '')
GCS_BUCKET = globals().get('GCS_BUCKET', 'mapbiomas-fire')
CAMPAIGNS_SOURCE = globals().get('CAMPAIGNS_SOURCE', '') or (f'github@{{TEST_BRANCH.strip()}}' if TEST_BRANCH.strip() else '')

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
        'If this version is not on PyPI or on main yet, fill TEST_BRANCH in "Advanced settings" '
        '(the branch of this notebook, e.g. catalog/version-05), run that cell, then run this one again.')
for name in [m for m in sys.modules if m.split('.')[0] == 'fire_catalog' or re.match(r'M\\d*_', m)]:
    del sys.modules[name]  # use the version just installed without restarting Colab

import fire_catalog
from fire_catalog.start import start
print('MapBiomas Fire Catalog', fire_catalog.__version__)
session = start(CAMPAIGN, language=LANGUAGE, gee_project=GEE_PROJECT, gcs_bucket=GCS_BUCKET,
                campaign_folder=CAMPAIGN_FOLDER, campaigns_source=CAMPAIGNS_SOURCE)
""")


M7_MD = """## [M7] — Filters (ft00 → ft03)

**ft00:** choose one regional model per region (the choice is saved for the proposal) and build the national image of each period. **ft01-ft03:** probability, land use and temporal filters, with the parameters of the campaign file. Start with *Only show the plan* checked to see what would run.
"""

M7 = """from M7_ui import run_m7_ui
ui_m7 = run_m7_ui()"""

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


M3_INVENTORY = """# Samples already in GCS for this campaign (what M4 will train on)
from M3_inventory import show_sample_inventory
samples = show_sample_inventory()"""


def code(cell_id, text):
    return {"cell_type": "code", "execution_count": None, "metadata": {"id": cell_id}, "outputs": [], "source": lines(text)}


def post_gee_cell(old):
    """Keep the per-campaign Code Editor links of the old M7-M9 cell as a reference."""
    source = "".join(old["source"])
    table = source[source.index("| Step"):] if "| Step" in source else ""
    return markdown("post_gee", "#### M7-M9 in the GEE Code Editor (reference)\n"
                    "The same steps exist as Code Editor scripts. The cells above do the same in Python.\n\n" + table)


def is_old_post(cell):
    return "".join(cell.get("source", [])).startswith("## [M7-M9]")


def is_old_setup(cell, index):
    """version_04 setup cells: title (0), M0 markdown and M0 code."""
    source = "".join(cell.get("source", []))
    if index == 0 and source.startswith("# MapBiomas Fire Catalog"):
        return True
    return source.startswith("## [M0]") or source.startswith("# M0 -- Colab Setup")


def _years_arg(source, default="[]"):
    match = re.search(r"years=(\[[^\]]*\])", source)
    return match.group(1) if match else default


def _m1_cell(source):
    return f"""# M1 in steps: choose months, check the estimate, export, see the result
from M1_wizard import run_m1
ui_m1 = run_m1(years={_years_arg(source)})"""


M4_CELL = """# M4 in steps: samples, bands and network, live training, comparison
from M4_wizard import run_m4
ui_m4 = run_m4()"""


def _m5_cell(source):
    match = re.search(r"periodicity_active=(\[[^\]]*\])", source)
    periodicity = match.group(1) if match else '["monthly"]'
    return f"""# M5 in steps: choose, check the plan, classify with the live map
from M5_wizard import run_m5
ui_m5 = run_m5(years={_years_arg(source)}, periodicity_active={periodicity})"""


M6_CELL = """# M6 in steps: what is ready, check, publish, dashboard
from M6_wizard import run_m6
ui_m6 = run_m6()"""


# Module cells rewritten to the step-by-step interfaces (v05 redesign).
# (prefix of the old or current cell, new source builder or None to drop the cell)
MODULE_CELLS = [
    ("from M1_export_ui import run_ui, start_export", _m1_cell),
    ("# M1 in steps:", _m1_cell),
    ("# Export trigger", None),
    ("from M4_model_trainer import run_ui, start_training", lambda _s: M4_CELL),
    ("# M4 in steps:", lambda _s: M4_CELL),
    ("# Training trigger", None),
    ("# 1. M5 Scheduling Interface", _m5_cell),
    ("# M5 in steps:", _m5_cell),
    ("# 2. M5 Async Processing Engine", None),
    ("# 3. M6 Scheduling Interface", lambda _s: M6_CELL),
    ("# M6 in steps:", lambda _s: M6_CELL),
    ("# 2. M6 Publish", None),
]


def modernize(cells):
    out = []
    for cell in cells:
        source = "".join(cell.get("source", []))
        rule = next((r for r in MODULE_CELLS if cell.get("cell_type") == "code" and source.startswith(r[0])), None)
        if rule is None:
            out.append(cell)
        elif rule[1] is not None:
            out.append(dict(cell, source=lines(rule[1](source)), outputs=[], execution_count=None))
    return out


def rebuild(notebook, campaign, choices):
    old_post = next((c for c in notebook["cells"] if is_old_post(c) or c.get("metadata", {}).get("id") == "post_gee"), None)
    cells = [c for i, c in enumerate(notebook["cells"])
             if c.get("metadata", {}).get("id") not in SETUP_IDS + POST_IDS and not is_old_setup(c, i) and not is_old_post(c)]
    first_module = next(i for i, c in enumerate(cells) if "".join(c.get("source", [])).startswith("## [M1]"))
    setup = [markdown("advanced_md", ADVANCED_MD), form("advanced", ADVANCED),
             markdown("m0_md", M0_MD), m0_cell(campaign, choices)]
    cells = cells[:first_module] + modernize(cells[first_module:])
    toolkit = next((i for i, c in enumerate(cells) if "".join(c.get("source", [])).startswith("from M3_sample_ui import")), None)
    if toolkit is not None:
        cells.insert(toolkit + 1, code("m3_inventory", M3_INVENTORY))
    post = [markdown("m7_md", M7_MD), code("m7", M7), markdown("m8_md", M8_MD), code("m8", M8),
            markdown("m9_md", M9_MD), code("m9", M9)] + ([post_gee_cell(old_post)] if old_post else [])
    notebook["cells"] = [intro_cell(campaign)] + cells[:first_module] + setup + cells[first_module:] + post
    for cell in notebook["cells"]:  # links in the module cells point to this version
        cell["source"] = lines("".join(cell["source"]).replace("development/version_04", "development/version_06").replace("development/version_05", "development/version_06"))
    notebook.setdefault("metadata", {}).setdefault("colab", {})["provenance"] = []
    return notebook


def dump(notebook):
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only report notebooks that are out of date")
    args = parser.parse_args(argv)
    campaigns = load_campaigns()
    choices = [cid for cid, c in campaigns.items() if c.get("status", "active") == "active"]
    outdated = []
    for cid, campaign in campaigns.items():
        path = NOTEBOOKS / notebook_name(campaign)
        if not path.exists():
            print(f"[SKIP] {path.name}: no notebook for {cid} (copy the closest one first)")
            continue
        current = path.read_text(encoding="utf-8")
        new = dump(rebuild(json.loads(current), campaign, choices))
        if new != current:
            outdated.append(path.name)
            if not args.check:
                path.write_text(new, encoding="utf-8")
    verb = "out of date" if args.check else "rebuilt"
    print(f"{len(outdated)} notebook(s) {verb}" + (": " + ", ".join(outdated) if outdated else ""))
    return 1 if args.check and outdated else 0


if __name__ == "__main__":
    sys.exit(main())
