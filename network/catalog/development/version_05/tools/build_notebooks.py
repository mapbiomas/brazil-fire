"""Rebuild the setup cells of every campaign notebook (version_05).

The module cells (M1-M9) of each notebook are kept as they are. This script
rewrites, in every ``notebooks/<campaign>.ipynb``:

- the title cell (campaign, sensor, periodicity and how to use);
- cell "0 · Install", a Colab form (package version, test branch) that installs
  ``mapbiomas-fire-catalog``;
- cell "0 · Connect", a Colab form (campaign, language, Earth Engine project, and
  under Advanced the campaign folder and bucket) that calls ``fire_catalog.start.start``.

The 16 notebooks differ only in the default campaign of the form, so a change
to cell 0 is made here once. Run from the repository root:

    python network/catalog/development/version_05/tools/build_notebooks.py
    python network/catalog/development/version_05/tools/build_notebooks.py --check   # CI: fail if outdated
"""
import argparse
import json
import re
import sys
from pathlib import Path

VERSION_DIR = Path(__file__).resolve().parents[1]
NOTEBOOKS = VERSION_DIR / "notebooks"
CAMPAIGNS = VERSION_DIR / "src" / "fire_catalog" / "campaigns"
REPO_SUBDIR = "network/catalog/development/version_05"
PACKAGE = "mapbiomas-fire-catalog"

LANGUAGE_LABELS = {"pt": "Português", "en": "English", "es": "Español"}
# Interface language suggested for each country (the person can change it in the form).
COUNTRY_LANGUAGE = {"brazil": "pt"}

SETUP_IDS = ("intro", "advanced_md", "advanced", "m0_md", "m0_install", "m0")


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

1. Run **0 · Install** once, then **0 · Connect** (▶). Authorize Earth Engine when Colab asks.
2. Run the module cells from top to bottom: **M1 → M2 → M3 → M4 → M5 → M6**. Each one reads what the previous one saved.
3. Post-processing (**M7-M9**) runs in the Earth Engine Code Editor (links at the end).

The code comes from the `{PACKAGE}` package (PyPI). Re-running is safe: what already exists in GCS is skipped.
""")


M0_MD = """## [M0] — Install and connect

Two cells. **0 · Install** puts the catalog package in this Colab (run it once per session; the version and test branch are there, change them only if someone asks). **0 · Connect** picks the campaign, the language and the Earth Engine project, fills every path from the campaign file and signs in to Earth Engine and GCS in the cell itself.
"""


def install_cell():
    return form("m0_install", f"""#@title 0 · Install the catalog package
#@markdown Run once per Colab session. Change only if someone asks: a PyPI version (`latest` = latest stable) or a GitHub branch to test.
VERSION = 'latest'  #@param {{type:"string"}}
TEST_BRANCH = 'none'  #@param {{type:"string"}}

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

TEST_BRANCH = '' if TEST_BRANCH.strip().lower() in ('', 'none') else TEST_BRANCH.strip()
VERSION = '' if VERSION.strip().lower() in ('', 'latest') else VERSION.strip()
if TEST_BRANCH:
    candidates = [FROM_GITHUB.format(TEST_BRANCH)]
else:  # PyPI first, then the repository's main branch
    candidates = ['{PACKAGE}' + (f'=={{VERSION}}' if VERSION else ''), FROM_GITHUB.format('main')]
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
        '(the branch of this notebook, e.g. catalog/version-05) and run this cell again.')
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
#@markdown Campaign (country and product) to run:
CAMPAIGN = '{campaign['id']}'  #@param [{options}]
#@markdown Language of the interface:
LANGUAGE = '{language}'  #@param [{languages}]
#@markdown Earth Engine project that runs the tasks (your account needs access to it):
GEE_PROJECT = 'mapbiomas-fire-485203'  #@param {{type:"string"}}
#@markdown ---
#@markdown **Advanced** (change only if someone asks). Campaign folder: `default` = the campaign's own (e.g. MONITOR_01); MONITOR_DEV tests without touching the official folder.
CAMPAIGN_FOLDER = 'default'  #@param {{type:"string"}}
#@markdown Google Cloud Storage bucket of the catalog:
GCS_BUCKET = 'mapbiomas-fire'  #@param {{type:"string"}}

try:
    from fire_catalog.start import start
except ImportError:
    raise RuntimeError('Run "0 · Install the catalog package" first, then this cell.') from None
CAMPAIGN_FOLDER = '' if CAMPAIGN_FOLDER.strip().lower() in ('', 'default') else CAMPAIGN_FOLDER.strip()
# Signing in runs here, in the cell (not from a button), so Colab can show its prompt.
session = start(CAMPAIGN, language=LANGUAGE, gee_project=GEE_PROJECT, gcs_bucket=GCS_BUCKET,
                campaign_folder=CAMPAIGN_FOLDER)
""")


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
    # Years come from the campaign chosen in cell 0; the period bar of the module changes them.
    return """# M1 in steps: choose the period and months, check the estimate, export, see the result
from M1_wizard import run_m1
ui_m1 = run_m1()"""


def _m2_cell(source):
    return """# M2 in steps: choose the period and mosaics, check the estimate, assemble the COGs, see the result
from M2_wizard import run_m2
ui_m2 = run_m2()"""


M4_CELL = """# M4 in steps: samples, bands and network, live training, comparison
from M4_wizard import run_m4
ui_m4 = run_m4()"""


def _m5_cell(source):
    # Periodicity always follows M0 (the campaign); years start from the campaign's.
    return """# M5 in steps: choose the period, model and regions, check the plan, classify with the live map
from M5_wizard import run_m5
ui_m5 = run_m5()"""


M6_CELL = """# M6 in steps: what is ready, check, publish, dashboard
from M6_wizard import run_m6
ui_m6 = run_m6()"""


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


# Module cells rewritten to the step-by-step interfaces (v05 redesign).
# (prefix of the old or current cell, new source builder or None to drop the cell)
MODULE_CELLS = [
    ("from M1_export_ui import run_ui, start_export", _m1_cell),
    ("# M1 in steps:", _m1_cell),
    ("# Export trigger", None),
    ("from M2_mosaic_ui import run_ui, start_mosaic_assembly", _m2_cell),
    ("# M2 in steps:", _m2_cell),
    ("# Mosaic trigger", None),
    ("from M4_model_trainer import run_ui, start_training", lambda _s: M4_CELL),
    ("# M4 in steps:", lambda _s: M4_CELL),
    ("# Training trigger", None),
    ("# 1. M5 Scheduling Interface", _m5_cell),
    ("# M5 in steps:", _m5_cell),
    ("# 2. M5 Async Processing Engine", None),
    ("# 3. M6 Scheduling Interface", lambda _s: M6_CELL),
    ("# M6 in steps:", lambda _s: M6_CELL),
    ("# 2. M6 Publish", None),
    (RUN_CELL_PREFIX, None),  # regenerated under each interface cell
]


def modernize(cells):
    out = []
    for cell in cells:
        source = "".join(cell.get("source", []))
        rule = next((r for r in MODULE_CELLS if cell.get("cell_type") == "code" and source.startswith(r[0])), None)
        if rule is None:
            out.append(cell)
        elif rule[1] is not None:
            new = rule[1](source)
            out.append(dict(cell, source=lines(new), outputs=[], execution_count=None))
            run = run_cell_for(new)
            if run:
                out.append({"cell_type": "code", "metadata": {}, "source": lines(run),
                            "outputs": [], "execution_count": None})
    return out


def heading_level(cell):
    """1-6 for a markdown cell that starts with a heading, else 0."""
    if cell.get("cell_type") != "markdown":
        return 0
    match = re.match(r"(#{1,6})\s", "".join(cell.get("source", [])).lstrip())
    return len(match.group(1)) if match else 0


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "section"


# Headings left open: the campaign title with "How to use" stays readable.
OPEN_SECTIONS = ("intro",)


def collapse_sections(notebook):
    """Open the notebook in Colab with every section closed.

    Colab reads ``metadata.colab.collapsed_sections``: the ids of the heading cells
    whose section starts closed. Heading cells without an id get a stable one
    from their title, so the list does not change between builds.
    """
    used = {c.get("metadata", {}).get("id") for c in notebook["cells"]} - {None}
    collapsed = []
    for cell in notebook["cells"]:
        if not heading_level(cell):
            continue
        meta = cell.setdefault("metadata", {})
        if not meta.get("id"):
            title = "".join(cell["source"]).lstrip().splitlines()[0].lstrip("#")
            base = cell_id = "sec_" + _slug(title)
            n = 2
            while cell_id in used:
                cell_id, n = f"{base}_{n}", n + 1
            meta["id"] = cell_id
            used.add(cell_id)
        if meta["id"] not in OPEN_SECTIONS:
            collapsed.append(meta["id"])
    notebook.setdefault("metadata", {}).setdefault("colab", {})["collapsed_sections"] = collapsed
    return notebook


def rebuild(notebook, campaign, choices):
    cells = [c for i, c in enumerate(notebook["cells"])
             if c.get("metadata", {}).get("id") not in SETUP_IDS and not is_old_setup(c, i)]
    first_module = next(i for i, c in enumerate(cells) if "".join(c.get("source", [])).startswith("## [M1]"))
    setup = [markdown("m0_md", M0_MD), install_cell(), m0_cell(campaign, choices)]
    notebook["cells"] = [intro_cell(campaign)] + cells[:first_module] + setup + modernize(cells[first_module:])
    for cell in notebook["cells"]:  # links in the module cells point to this version
        cell["source"] = lines("".join(cell["source"]).replace("development/version_04", "development/version_05"))
    notebook.setdefault("metadata", {}).setdefault("colab", {})["provenance"] = []
    return collapse_sections(notebook)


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
