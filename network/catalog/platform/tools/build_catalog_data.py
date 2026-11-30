"""Build ``web/catalog-data.js`` for the platform prototype from the catalog package.

The platform never copies pipeline code. It reads the campaigns, filters and notebook
links from the newest ``development/version_XX`` (or from the installed
``mapbiomas-fire-catalog`` package) and writes one small JS file the page loads.

Run from the repository root:

    python network/catalog/platform/tools/build_catalog_data.py
    python network/catalog/platform/tools/build_catalog_data.py --check   # CI: fail if outdated

Statuses, runs and teams in the output are marked ``demo: true``: they are examples
until the platform API exists (see ``API.md``).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

PLATFORM = Path(__file__).resolve().parents[1]
CATALOG = PLATFORM.parent
OUTPUT = PLATFORM / "web" / "catalog-data.js"

# The Colab flow, in order. "runs" is where each step runs today.
STEPS = [
    ("M0", "colab", {"pt": "Conectar", "en": "Connect", "es": "Conectar"}),
    ("M1", "colab", {"pt": "Exportar imagens", "en": "Export images", "es": "Exportar imágenes"}),
    ("M2", "colab", {"pt": "Montar mosaicos", "en": "Build mosaics", "es": "Armar mosaicos"}),
    ("M3", "gee", {"pt": "Amostras", "en": "Samples", "es": "Muestras"}),
    ("M4", "colab", {"pt": "Treinar modelo", "en": "Train model", "es": "Entrenar modelo"}),
    ("M5", "colab", {"pt": "Classificar", "en": "Classify", "es": "Clasificar"}),
    ("M6", "colab", {"pt": "Publicar no GEE", "en": "Publish to GEE", "es": "Publicar en GEE"}),
    ("M7", "colab", {"pt": "Filtros ft00–ft03", "en": "Filters ft00–ft03", "es": "Filtros ft00–ft03"}),
    ("M8", "colab", {"pt": "Estatísticas", "en": "Statistics", "es": "Estadísticas"}),
    ("M9", "colab", {"pt": "Promover", "en": "Promote", "es": "Promover"}),
]
# Where a run can run (see API.md, "Where a run runs"). Earth Engine steps run server side.
WORKERS = ("colab_personal", "colab_enterprise", "cloud_run_job", "earth_engine")
EE_STEPS = {"M1", "M3", "M7", "M8", "M9"}
STATES = ("SUCCEEDED", "RUNNING", "QUEUED", "PENDING", "FAILED", "CANCELLED")
# One number per step, explained by a hint on the page (key "m_<step>"):
# M0 1/0 connected · M1 -N periods missing up to the expected one · M2 COGs ready/planned ·
# M3 sample sets · M4 models trained · M5 region-periods classified/planned ·
# M6 periods published/classified · M7 filtered candidates · M8 burned area mapped (km²) ·
# M9 promoted version.


def latest_version():
    versions = sorted((p for p in (CATALOG / "development").glob("version_*") if p.is_dir()),
                      key=lambda p: int(p.name.split("_")[1]))
    return versions[-1]


def load_campaigns(version_dir):
    """Campaigns through the package's own loader, so the platform reads what the notebooks read."""
    sys.path.insert(0, str(version_dir / "src" / "fire_catalog" / "core"))
    import M_campaigns
    return M_campaigns.load_campaigns(refresh=True)


def colab_links(version_dir):
    path = version_dir / "COLAB_LINKS.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {row["notebook"]: row["colab_url"] for row in csv.DictReader(handle)}


def demo_progress(index):
    """Deterministic example states: campaign i is at step (i*3 % 10)."""
    current = (index * 3) % len(STEPS)
    states = []
    for j in range(len(STEPS)):
        if j < current:
            states.append("SUCCEEDED")
        elif j == current:
            states.append(("RUNNING", "QUEUED", "FAILED", "RUNNING")[index % 4])
        else:
            states.append("PENDING")
    return states


def demo_metrics(index, states, periodicity):
    """Example number and last movement of each step (the API will fill the real ones)."""
    from datetime import date, timedelta
    expected = 12 if periodicity == "monthly" else 8  # periods up to the expected month/year
    regions = 4 + index % 5
    done = sum(1 for s in states if s == "SUCCEEDED")
    started = [s in ("SUCCEEDED", "RUNNING", "FAILED") for s in states]
    exported = expected - (index % 4 if done > 1 else expected)
    values = [
        "1" if started[0] else "0",
        f"−{expected - exported}" if exported < expected else "0",
        f"{exported * 5 if started[2] else 0}/{expected * 5}",
        str(1 + index % 3 if started[3] else 0),
        str(index % 4 + 1 if started[4] else 0),
        f"{regions * exported if started[5] else 0}/{regions * expected}",
        f"{exported if started[6] else 0}/{expected}",
        str(4 if started[7] else 0),
        f"{(3 + index) * 1100:,}".replace(",", ".") if started[8] else "0",
        f"v{1 + index % 3}" if started[9] else "—",
    ]
    today = date(2026, 11, 30)
    last = [(today - timedelta(days=(len(states) - j) * 2 + index % 3)).isoformat() if started[j] else None
            for j in range(len(states))]
    return [{"value": v, "last": d} for v, d in zip(values, last)]


def build(version_dir):
    links = colab_links(version_dir)
    campaigns = []
    for i, (cid, c) in enumerate(sorted(load_campaigns(version_dir).items())):
        notebook = "00_painel_campanha.ipynb"  # library notebook: the campaign is chosen in cell 0
        team = f"fogo-{c.country.replace('_', '-')}"
        campaigns.append({
            "id": cid, "country": c.country, "campaign": c.campaign, "source": c.source,
            "sensors": list(c.sensors), "periodicity": c.periodicity,
            "years": [c.year_start, c.year_end], "status": c.status,
            "gee_project": c.gee_project, "filters": c.filters,
            "notebook": notebook, "colab_url": links.get(notebook, ""),
            "team": team, "states": demo_progress(i),
        })
        campaigns[-1]["metrics"] = demo_metrics(i, campaigns[-1]["states"], c.periodicity)
    runs = []
    for i, c in enumerate(campaigns[:9]):
        step = next((j for j, s in enumerate(c["states"]) if s != "SUCCEEDED"), len(STEPS) - 1)
        step_id = STEPS[step][0]
        worker = "earth_engine" if step_id in EE_STEPS else ("colab_personal", "colab_enterprise", "cloud_run_job")[i % 3]
        runs.append({"id": f"run-{2026_11_29_00 + i}", "campaign": c["id"], "step": step_id, "worker": worker,
                     "state": c["states"][step], "tasks": [12, 4, 30, 8, 16, 2, 24, 6, 10][i],
                     "done": [12, 1, 18, 0, 9, 2, 3, 0, 10][i] if c["states"][step] != "PENDING" else 0})
    teams = sorted({c["team"] for c in campaigns})
    roles = [
        {"role": "viewer", "group": "{team}-viewers", "can": ["read"]},
        {"role": "operator", "group": "{team}-operators", "can": ["read", "run"]},
        {"role": "coordinator", "group": "{team}-coordinators", "can": ["read", "run", "promote", "manage"]},
    ]
    return {"version": version_dir.name, "demo": True, "steps": [
        {"id": s, "runs": where, "label": label} for s, where, label in STEPS],
        "campaigns": campaigns, "runs": runs, "teams": teams, "roles": roles,
        "workers": list(WORKERS), "ee_steps": sorted(EE_STEPS),
        "invites": [{"email": "pessoa.exemplo@example.org", "team": "fogo-peru", "role": "operator",
                     "state": "PENDING", "expires": "2026-12-06"}]}


def render(data):
    body = json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True)
    return ("// Generated by network/catalog/platform/tools/build_catalog_data.py. Do not edit.\n"
            f"window.CATALOG_DATA = {body};\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    data = build(latest_version())
    text = render(data)
    current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
    if args.check:
        print("up to date" if text == current else "out of date")
        return 0 if text == current else 1
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(CATALOG.parent.parent)} ({len(data['campaigns'])} campaigns from {data['version']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
