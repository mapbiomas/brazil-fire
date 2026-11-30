"""Build the /catalog/ page of GitHub Pages: the library of Colab notebooks and the campaigns.

Reads the newest ``development/version_XX`` (its ``fire_catalog.library``) and the shared
campaign registry, and writes ``app/index.html`` from ``template.html`` with the data
inline. The Pages workflow copies ``app/`` to ``_site/catalog/``.

    python network/catalog/site/build_site.py           # write app/index.html
    python network/catalog/site/build_site.py --check   # CI: fail if out of date
"""
import argparse
import json
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
CATALOG = SITE.parent
OUTPUT = SITE / "app" / "index.html"


def latest_version():
    versions = sorted((p for p in (CATALOG / "development").glob("version_*") if p.is_dir()),
                      key=lambda p: int(p.name.split("_")[1]))
    return next(v for v in reversed(versions) if (v / "src" / "fire_catalog" / "library.py").exists())


def build_data():
    version_dir = latest_version()
    sys.path.insert(0, str(version_dir / "src"))
    from fire_catalog import library
    notebooks = [{"name": n, "modules": m, "role": r, "texts": texts, "colab_url": library.colab_url(n)}
                 for n, m, r, texts in library.NOTEBOOKS]
    campaigns = []
    for path in sorted((CATALOG / "campaigns").glob("*.json")):
        if path.name == "index.json":
            continue
        c = json.loads(path.read_text(encoding="utf-8"))
        campaigns.append({k: c[k] for k in ("id", "label", "source", "campaign", "sensors", "periodicity",
                                             "year_start", "year_end", "status")})
    return {"version": f"network/catalog/development/{version_dir.name}", "notebooks": notebooks,
            "campaigns": campaigns}


def render(data):
    template = (SITE / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    return template.replace("/*DATA*/null", payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = render(build_data())
    current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
    if args.check:
        print("up to date" if text == current else "out of date")
        return 0 if text == current else 1
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(CATALOG.parent.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
