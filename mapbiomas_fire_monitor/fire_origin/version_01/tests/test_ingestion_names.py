"""Steps 2.1 and 3.1: ingestion manifests must carry the full asset name."""
import types

from fire_origin import gee, step2_1_table
from fire_origin.config import Config

LEGACY = "projects/earthengine-legacy/assets/projects/mapbiomas-workspace/FOGO/MONITORAMENTO/fire_origin_v1"


def test_full_asset_name():
    c = Config()
    assert gee.full_asset_name(c.gee_events_folder + "/events_2019_01") == LEGACY + "/fire_events/events_2019_01"
    assert gee.full_asset_name(LEGACY) == LEGACY                                      # already complete
    assert gee.full_asset_name("projects/my-cloud/assets/folder/x") == "projects/my-cloud/assets/folder/x"


def test_table_ingestion_manifest_uses_full_name(monkeypatch):
    sent = []
    data = types.SimpleNamespace(startTableIngestion=lambda rid, manifest: (sent.append(manifest), {"id": "T"})[1])
    monkeypatch.setattr(step2_1_table, "ee", types.SimpleNamespace(data=data))
    monkeypatch.setattr(gee, "gcs", lambda: types.SimpleNamespace(exists=lambda p: True))
    monkeypatch.setattr(gee, "read_changed_months", lambda cfg: set())
    monkeypatch.setattr(gee, "asset_exists", lambda p: False)
    monkeypatch.setattr(gee, "asset_time", lambda p: None)
    monkeypatch.setattr(gee, "gcs_time", lambda fs, p: None)
    monkeypatch.setattr(step2_1_table.time, "sleep", lambda s: None)
    step2_1_table.run(Config(start_year=2019, start_month=1, end_year=2019, end_month=1), wait=False)
    assert sent[0]["name"] == LEGACY + "/fire_events/events_2019_01"
    assert sent[0]["sources"][0]["uris"][0].endswith("/02_events/events_2019_01.csv")
