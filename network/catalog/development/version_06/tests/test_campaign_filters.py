"""Every campaign carries the M7 post-processing parameters."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M_campaigns


def test_every_campaign_has_complete_filters():
    campaigns = M_campaigns.load_campaigns(refresh=True)
    assert len(campaigns) == 16
    for cid, c in campaigns.items():
        assert set(M_campaigns.DEFAULT_FILTERS) <= set(c.filters), cid
        assert c.filters["lulc_asset"].startswith("projects/mapbiomas-public/assets/"), cid
        assert c.country in c.filters["lulc_asset"], cid
        assert c.filters["min_connected_pixels"] >= 0
        assert c.as_dict()["filters"] == c.filters


def test_defaults_fill_missing_keys():
    data = {"id": "x.y", "country": "x", "source": "monitor", "campaign": "Y", "sensors": ["s"],
            "periodicity": "monthly", "gcs_root": "a", "gee_project": "p", "gee_root": "r",
            "asset_regions": "reg", "filters": {"prob_threshold_pct": 30}}
    c = M_campaigns.Campaign.from_dict(data)
    assert c.filters["prob_threshold_pct"] == 30
    assert c.filters["months_to_look_back"] == 4
