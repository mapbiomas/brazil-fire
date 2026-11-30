"""The /catalog/ page is generated from the library and the campaign registry."""
import json
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[2] / "site"


def test_page_is_up_to_date():
    run = subprocess.run([sys.executable, "-I", str(SITE / "build_site.py"), "--check"], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_page_lists_every_notebook_and_campaign():
    html = (SITE / "app" / "index.html").read_text(encoding="utf-8")
    data = json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert [n["name"] for n in data["notebooks"]][:2] == ["00_painel_campanha", "01_imagens"]
    assert all(n["colab_url"].startswith("https://colab.research.google.com/github/mapbiomas/brazil-fire/")
               for n in data["notebooks"])
    registry = {p.stem for p in (SITE.parent / "campaigns").glob("*.json") if p.name != "index.json"}
    assert {c["id"] for c in data["campaigns"]} == registry
