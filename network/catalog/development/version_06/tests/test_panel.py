"""Campaign panel of notebook 00: counts per stage and the next notebook."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "fire_catalog"
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT.parent))

import M_campaigns
import M_panel


def fake_listing(files, dirs=(), assets=()):
    def list_files(prefix, suffix=None):
        return [f for f in files if f.startswith(prefix) and (not suffix or f.endswith(suffix))]
    return dict(list_files=list_files, ls=lambda path: list(dirs), list_assets=lambda parent: list(assets))


def test_counts_follow_the_campaign_layout():
    peru = M_campaigns.get_campaign("peru.monitor_01")
    paths = M_campaigns.campaign_paths(peru)
    files = [
        f"{paths['images']}/SENTINEL2/MONTHLY/MINNBR/2025_01/COG/a.tif",
        f"{paths['images']}/SENTINEL2/MONTHLY/MINNBR/2025_01/CHUNKS/a.tif",
        f"{paths['images']}/LANDSAT/YEARLY/MINNBR/2025/COG/b.tif",
        f"{paths['samples']}/sample_1_r1_2025_01.csv",
        f"{paths['classifications']}/m1/CLASSIFIED_TILES/t1.tif",
        f"{paths['classifications']}/m1/CLASSIFIED_TILES/t2.tif",
    ]
    counts = M_panel.stage_counts(peru, **fake_listing(files, dirs=["m1"]))
    assert counts == {"images": 1, "samples": 1, "models": 1, "tiles": 2, "regional": 0, "filtered": 0}
    assert M_panel.next_step(counts) == "02_mapear" and M_panel.next_stage(counts) == "regional"


def test_a_failing_listing_is_unknown_not_zero():
    peru = M_campaigns.get_campaign("peru.monitor_01")
    def broken(*_a, **_k):
        raise RuntimeError("403")
    counts = M_panel.stage_counts(peru, list_files=broken, ls=broken, list_assets=broken)
    assert set(counts.values()) == {None}
    html = M_panel.panel_html(counts, "pt")
    assert "não consegui ler" in html and "01_preparar" in html


def test_everything_done_points_to_statistics():
    counts = {key: 3 for key, _ in M_panel.STAGES}
    assert M_panel.next_step(counts) is None
    assert "03_revisar_publicar" in M_panel.panel_html(counts, "en")


def test_access_note_names_the_group_when_something_fails():
    html = M_panel.access_html("es", {"gee": True, "gcs": False}, "p", "mapbiomas-fire", "grupo@x")
    assert "gs://mapbiomas-fire" in html and "grupo@x" in html
