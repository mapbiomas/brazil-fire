"""Bands are fixed when a campaign is registered: M1 exports export_bands, M4 defaults to model_bands."""
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "fire_catalog"
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT.parent))

import M_campaigns

BASE = dict(id="x.monitor_01", country="x", source="monitor", campaign="MONITOR_01", sensors=["sentinel2"],
            periodicity="monthly", gcs_root="a/b", gee_project="p", gee_root="projects/p/assets/F",
            asset_regions="projects/p/assets/F/r")


def test_old_campaign_files_get_the_default_bands():
    c = M_campaigns.Campaign.from_dict(BASE)
    assert c.export_bands == ("blue", "green", "red", "nir", "swir1", "swir2", "dayOfYear")
    assert c.model_bands == ("red", "nir", "swir1", "swir2")
    assert c.as_dict()["export_bands"] == list(c.export_bands)


def test_extra_bands_are_registered_and_model_bands_must_be_exported():
    c = M_campaigns.Campaign.from_dict(dict(BASE, export_bands=["red", "nir", "dayOfYear", "elevation"],
                                            model_bands=["red", "nir", "elevation"]))
    assert "elevation" in c.export_bands and c.model_bands == ("red", "nir", "elevation")
    with pytest.raises(ValueError):
        M_campaigns.Campaign.from_dict(dict(BASE, export_bands=["red"], model_bands=["red", "slope"]))


def test_every_registered_campaign_still_loads():
    campaigns = M_campaigns.load_campaigns(refresh=True)
    assert campaigns and all(set(c.model_bands) <= set(c.export_bands) for c in campaigns.values())


def test_set_campaign_writes_the_bands_into_config():
    fake = types.ModuleType("M0_auth_config")
    fake.CONFIG = None

    def fake_set_global_opts(**kwargs):
        fake.CONFIG = {"country": kwargs["country"], "bands_all": ["old"]}

    fake.set_global_opts = fake_set_global_opts
    with patch.dict(sys.modules, {"M0_auth_config": fake}):
        config = M_campaigns.set_campaign("peru.monitor_01")
    assert config["bands_all"] == config["export_bands"] == list(M_campaigns.EXPORT_BANDS)
    assert config["model_bands"] == list(M_campaigns.MODEL_BANDS)


def test_m4_default_selection_follows_model_bands():
    import M4_bands
    fake = types.ModuleType("M0_auth_config")
    fake.CONFIG = {"model_bands": ["red", "nir", "elevation"]}
    with patch.dict(sys.modules, {"M0_auth_config": fake}):
        assert M4_bands.default_bands() == ("red", "nir", "elevation")
    fake.CONFIG = None
    with patch.dict(sys.modules, {"M0_auth_config": fake}):
        assert M4_bands.default_bands() == M4_bands.DEFAULT_BANDS
