"""Keep the campaign registry and its copy inside the package in step.

The registry lives in ``network/catalog/campaigns/`` (one JSON per campaign,
shared by every version of the catalog). This script:

- validates every campaign file (same rules the package uses);
- rewrites ``index.json`` from the files (Colab reads it to know what to fetch);
- copies the files into ``src/fire_catalog/campaigns/``, the snapshot shipped
  in the package so the catalog still works without network.

Run from anywhere:

    python network/catalog/development/version_06/tools/sync_campaigns.py
    python network/catalog/development/version_06/tools/sync_campaigns.py --check   # CI: fail if out of step
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

VERSION_DIR = Path(__file__).resolve().parents[1]
REGISTRY = VERSION_DIR.parents[1] / "campaigns"
SNAPSHOT = VERSION_DIR / "src" / "fire_catalog" / "campaigns"
INDEX_KEYS = ("id", "label", "country", "source", "campaign", "periodicity", "status")

sys.path.insert(0, str(VERSION_DIR / "src" / "fire_catalog" / "core"))
from M_campaigns import Campaign  # noqa: E402


def campaign_files(folder):
    return sorted(p for p in folder.glob("*.json") if p.name != "index.json")


def build_index(files):
    items = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        campaign = Campaign.from_dict(data)  # raises with the missing keys
        if path.stem != campaign.id:
            raise ValueError(f"{path.name}: the file must be named {campaign.id}.json")
        items.append({key: campaign.as_dict()[key] for key in INDEX_KEYS})
    return json.dumps({"campaigns": items}, ensure_ascii=False, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only report what is out of step")
    args = parser.parse_args(argv)
    files = campaign_files(REGISTRY)
    index = build_index(files)
    wanted = {p.name: p.read_text(encoding="utf-8") for p in files}
    wanted["index.json"] = index
    stale = [name for name, text in wanted.items()
             if not (REGISTRY / name).exists() or (REGISTRY / name).read_text(encoding="utf-8") != text
             or not (SNAPSHOT / name).exists() or (SNAPSHOT / name).read_text(encoding="utf-8") != text]
    extra = [p.name for p in SNAPSHOT.glob("*.json") if p.name not in wanted]
    if args.check:
        for name in stale + extra:
            print("out of step:", name)
        return 1 if stale or extra else 0
    (REGISTRY / "index.json").write_text(index, encoding="utf-8")
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    for name in extra:
        (SNAPSHOT / name).unlink()
    for path in files + [REGISTRY / "index.json"]:
        shutil.copyfile(path, SNAPSHOT / path.name)
    print(f"{len(files)} campaign(s) in the registry; snapshot updated in {SNAPSHOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
