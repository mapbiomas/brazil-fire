"""Cell 0 can run a campaign under another folder (MONITOR_DEV), as version_04 allowed."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "fire_catalog"
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT.parent))

import M_campaigns
from fire_catalog import start as start_mod


def test_monitor_dev_variant_keeps_everything_but_the_folder():
    base = M_campaigns.get_campaign("peru.monitor_01")
    new_id = M_campaigns.with_campaign_folder("peru.monitor_01", "monitor_dev")
    dev = M_campaigns.get_campaign(new_id)
    assert new_id == "peru.monitor_dev" and dev.campaign == "MONITOR_DEV" and dev.status == "dev"
    assert dev.asset_regions == base.asset_regions.replace("/MONITOR_01/", "/MONITOR_DEV/")
    assert (dev.gee_root, dev.gcs_root, dev.sensors, dev.periodicity) == \
        (base.gee_root, base.gcs_root, base.sensors, base.periodicity)
    options = start_mod.build_options(new_id)
    assert options["campaign"] == "MONITOR_DEV" and options["country"] == "peru"


def test_empty_or_same_folder_is_the_campaign_itself_and_bad_names_fail():
    assert M_campaigns.with_campaign_folder("peru.monitor_01", "") == "peru.monitor_01"
    assert M_campaigns.with_campaign_folder("peru.monitor_01", "MONITOR_01") == "peru.monitor_01"
    with pytest.raises(ValueError):
        M_campaigns.with_campaign_folder("peru.monitor_01", "../x")


def test_cell_zero_has_the_folder_field():
    nb = (ROOT.parents[1] / "notebooks" / "monitor_01_peru.ipynb").read_text(encoding="utf-8")
    assert "CAMPAIGN_FOLDER = ''" in nb and "campaign_folder=CAMPAIGN_FOLDER" in nb
