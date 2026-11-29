"""The platform data comes from the catalog package and is kept up to date."""
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import build_catalog_data as builder


def test_generated_file_is_up_to_date():
    assert builder.main(["--check"]) == 0, "run tools/build_catalog_data.py"


def test_data_matches_package_campaigns():
    data = builder.build(builder.latest_version())
    version_dir = builder.latest_version()
    files = [p for p in (version_dir / "src" / "fire_catalog" / "campaigns").glob("*.json") if p.name != "index.json"]
    assert len(data["campaigns"]) == len(files)
    assert [s["id"] for s in data["steps"]] == [f"M{i}" for i in range(10)]
    for c in data["campaigns"]:
        assert len(c["states"]) == 10 and set(c["states"]) <= set(builder.STATES)
        assert c["colab_url"].endswith("/" + c["notebook"]) and version_dir.name in c["colab_url"]
        assert "lulc_asset" in c["filters"]
    assert data["demo"] is True


def test_page_has_three_languages_and_no_literal_colors_outside_tokens():
    page = (TOOLS.parent / "web" / "index.html").read_text(encoding="utf-8")
    for lang in ("pt", "en", "es"):
        assert re.search(rf"^  {lang}: \{{", page, re.M)
    style = page[page.index("<style>"):page.index("</style>")]
    body_rules = style[style.index("* { box-sizing"):]
    assert not re.search(r"#[0-9a-fA-F]{3,6}\b", body_rules), "colors must come from the tokens"
