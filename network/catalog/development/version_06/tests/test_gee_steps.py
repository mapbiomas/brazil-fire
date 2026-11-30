"""M3 and M7-M9 as Code Editor cards: links, campaign values and whether they ran."""
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1] / "src" / "fire_catalog"
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT.parent))

import M_campaigns
import M_gee_steps as g

PERU = M_campaigns.get_campaign("peru.monitor_01")


def test_per_campaign_scripts_point_to_the_campaign_folder():
    urls = [unquote(u) for u in g.script_urls("filters", PERU)]
    assert urls[0].endswith("5-MapBiomas-Fuego/M7/peru/MONITOR_01/monthly/ft01_lulc_filters")
    assert urls[1].endswith("/M7/peru/MONITOR_01/monthly/ft02_temporal_filter")
    assert unquote(g.script_urls("m3", PERU)[0]).endswith("M3/M3_Toolkit_MapBiomas_Fuego")


def test_status_reads_listings_only():
    cls = M_campaigns.campaign_gee_paths(PERU)["classifications"]
    assets = {
        f"{cls}/FILTERED": [f"{cls}/FILTERED/p1"],
        f"{cls}/FILTERED/p1": [f"{cls}/FILTERED/p1/ft00", f"{cls}/FILTERED/p1/ft02"],
        f"{cls}/PRE_PUBLIC/monitor_01": [],
    }
    status = g.step_status(PERU, list_files=lambda prefix, suffix=None: ["x.csv"] if "SAMPLES" in prefix else [],
                           list_assets=lambda parent: assets[parent])
    assert status == {"m3": True, "ft00": True, "filters": True, "m8": False, "m9": False}


def test_failed_listing_is_unknown():
    def boom(*_a, **_k):
        raise RuntimeError("403")
    assert set(g.step_status(PERU, list_files=boom, list_assets=boom).values()) == {None}


def test_card_shows_reads_writes_link_and_badge():
    html = g.card_html("m9", PERU, True, "pt")
    assert "Lê:" in html and "PRE_PUBLIC" in html and "já rodou" in html
    assert "code.earthengine.google.com/?scriptPath=" in html and PERU.gee_root in html
    assert "a fazer" in g.card_html("m8", PERU, False, "pt")
