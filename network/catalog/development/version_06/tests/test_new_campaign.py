"""Notebook 90: a new region's campaign file from a form, checked before saving."""
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1] / "src" / "fire_catalog"
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT.parent))

import M_campaigns
import M_new_campaign as nc


def acre(**changes):
    paths = nc.suggest_paths("acre", "MONITOR_01", "mapbiomas-acre")
    args = dict(region="acre", folder="MONITOR_01", source="monitor", sensors=["sentinel2"],
                gee_project="mapbiomas-acre", year_start=2025, year_end=2026,
                filters={"lulc_asset": "projects/x/lulc"}, **paths)
    args.update(changes)
    return nc.draft_campaign(**args)


def test_the_draft_loads_like_any_registry_file():
    data = acre()
    campaign = M_campaigns.Campaign.from_dict(data)
    assert campaign.id == "acre.monitor_01" and campaign.periodicity == "monthly"
    assert data["asset_regions"].endswith("/MONITOR_01/AUXILIARY/fire_regions_acre_v1")
    assert set(data) == set(json.loads((ROOT / "campaigns" / "peru.monitor_01.json").read_text("utf-8")))


def test_a_clean_draft_has_no_errors():
    assert nc.check_campaign(acre(), "pt", existing=set(), asset_properties=lambda a: ["region_nam"]) == []


def test_errors_are_explained_in_the_chosen_language():
    bad = acre(region="Mato Grosso", folder="monitor-01", year_start=2026, year_end=2020)
    messages = [m for tone, m in nc.check_campaign(bad, "es", existing=set()) if tone == "error"]
    assert any("minúsculas" in m for m in messages)
    assert any("mayúsculas" in m for m in messages)
    assert any("anterior" in m for m in messages)


def test_existing_ids_and_missing_assets_are_refused():
    data = acre()
    def missing(_asset):
        raise RuntimeError("not found")
    problems = nc.check_campaign(data, "en", existing={"acre.monitor_01"}, asset_properties=missing)
    text = " ".join(m for _t, m in problems)
    assert "already exists" in text and "not found in Earth Engine" in text
    problems = nc.check_campaign(data, "en", existing=set(), asset_properties=lambda a: ["name"])
    assert any("no property region_nam" in m for _t, m in problems)


def test_github_link_opens_the_file_already_filled():
    url = nc.github_new_file_url(acre())
    parsed = urlparse(url)
    assert parsed.path == "/mapbiomas/brazil-fire/new/main/network/catalog/campaigns"
    query = parse_qs(parsed.query)
    assert query["filename"] == ["acre.monitor_01.json"]
    assert json.loads(query["value"][0])["id"] == "acre.monitor_01"


def test_bucket_registry_keeps_an_index_that_cell_0_can_read():
    store = {"gs://b/campaigns/index.json": json.dumps({"campaigns": [{"id": "old.monitor_01"}]})}
    source = nc.save_to_bucket(acre(), "b", read_json=lambda p: json.loads(store[p]),
                               write_text=lambda p, text: store.__setitem__(p, text))
    assert source == "gs://b/campaigns"
    ids = [c["id"] for c in json.loads(store["gs://b/campaigns/index.json"])["campaigns"]]
    assert ids == ["old.monitor_01", "acre.monitor_01"]
    M_campaigns.set_registry(source)
    try:
        loaded = M_campaigns.load_campaigns(read_text=lambda loc: store[loc] if loc in store else
                                            json.dumps(acre(region="old")))
        assert "acre.monitor_01" in loaded
    finally:
        M_campaigns.set_registry()
        M_campaigns.load_campaigns(refresh=True)


def test_mosaics_are_defined_when_the_campaign_is_registered():
    data = acre(mosaic_methods=["MINNBR", "minnbr_buffer"], export_bands=nc.parse_bands("red nir, swir1;swir2 DAYOFYEAR elevation"),
                model_bands=["red", "nir", "swir1", "swir2"])
    assert data["mosaic_methods"] == ["minnbr", "minnbr_buffer"]
    assert data["export_bands"] == ["red", "nir", "swir1", "swir2", "dayOfYear", "elevation"]
    assert nc.check_campaign(data, "en", existing=set()) == []


def test_model_bands_must_be_exported_and_methods_known():
    bad = acre(mosaic_methods=["maxndvi"], export_bands=["red", "nir"], model_bands=["red", "swir1"])
    messages = [m for tone, m in nc.check_campaign(bad, "pt", existing=set()) if tone == "error"]
    assert any("redução" in m for m in messages)
    assert any("swir1" in m for m in messages)
    assert any("exportada" in m for m in nc.check_mosaics(dict(acre(), export_bands=[]), "pt")[0])


def test_every_registered_campaign_declares_its_mosaics():
    for path in (ROOT / "campaigns").glob("*.json"):
        if path.name == "index.json":
            continue
        data = json.loads(path.read_text("utf-8"))
        assert data["export_bands"] and data["model_bands"], path.name
        assert nc.check_mosaics(data) == [], path.name


def test_the_order_of_the_reductions_is_kept_as_the_priority():
    data = acre(mosaic_methods=nc.parse_bands("minnbr_buffer, minnbr"))
    assert data["mosaic_methods"] == ["minnbr_buffer", "minnbr"]
