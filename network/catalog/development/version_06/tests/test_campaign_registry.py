"""The campaign registry lives outside the package and is read at run time."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "fire_catalog"
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT.parent))

import M_campaigns
from fire_catalog import start as start_mod

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture(autouse=True)
def bundled_only(monkeypatch):
    monkeypatch.delenv("FIRE_CATALOG_CAMPAIGNS", raising=False)
    M_campaigns.set_registry()
    yield
    M_campaigns.set_registry()
    M_campaigns.load_campaigns(refresh=True)


def new_region(**changes):
    data = json.loads((ROOT / "campaigns" / "peru.monitor_01.json").read_text(encoding="utf-8"))
    data.update(id="acre.monitor_01", label="Acre - MONITOR_01", country="acre",
                gcs_root="brazil/acre/CATALOG_01", **changes)
    return data


def test_snapshot_matches_the_shared_registry():
    run = subprocess.run([sys.executable, str(TOOLS / "sync_campaigns.py"), "--check"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_github_source_points_at_the_shared_folder():
    assert M_campaigns.resolve_source("github") == (
        "https://raw.githubusercontent.com/mapbiomas/brazil-fire/main/network/catalog/campaigns")
    assert "/catalog/version-06/network/" in M_campaigns.resolve_source("github@catalog/version-06")


def test_a_remote_registry_adds_a_region_without_a_new_package(tmp_path):
    files = {
        "https://example.org/reg/index.json": json.dumps({"campaigns": [{"id": "acre.monitor_01"}]}),
        "https://example.org/reg/acre.monitor_01.json": json.dumps(new_region()),
    }
    M_campaigns.set_registry("https://example.org/reg/")
    campaigns = M_campaigns.load_campaigns(read_text=files.__getitem__)
    assert "acre.monitor_01" in campaigns and "peru.monitor_01" in campaigns
    assert M_campaigns.LAST_LOAD["errors"] == []


def test_a_later_source_overrides_the_bundled_campaign(tmp_path):
    folder = tmp_path / "reg"
    folder.mkdir()
    data = json.loads((ROOT / "campaigns" / "peru.monitor_01.json").read_text(encoding="utf-8"))
    data["year_end"] = 2030
    (folder / "peru.monitor_01.json").write_text(json.dumps(data), encoding="utf-8")
    M_campaigns.set_registry(str(folder))
    assert M_campaigns.get_campaign("peru.monitor_01").year_end == 2030


def test_an_unreachable_registry_falls_back_to_the_snapshot():
    def offline(location):
        if location.startswith("https://"):
            raise OSError("no network")
        return Path(location).read_text(encoding="utf-8")
    M_campaigns.set_registry("github")
    campaigns = M_campaigns.load_campaigns(read_text=offline)
    assert "peru.monitor_01" in campaigns
    assert M_campaigns.LAST_LOAD["errors"] and "no network" in M_campaigns.LAST_LOAD["errors"][0]


def test_env_variable_adds_sources(tmp_path, monkeypatch):
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / "acre.monitor_01.json").write_text(json.dumps(new_region()), encoding="utf-8")
    monkeypatch.setenv("FIRE_CATALOG_CAMPAIGNS", str(folder))
    assert "acre.monitor_01" in M_campaigns.load_campaigns(refresh=True)


def test_use_registry_reports_errors_and_keeps_working(monkeypatch):
    monkeypatch.setattr(M_campaigns, "_read_text", lambda loc, timeout=20: (_ for _ in ()).throw(OSError("down")))
    errors = start_mod.use_registry("https://unreachable.example/reg")
    assert errors and "peru.monitor_01" in start_mod.campaign_choices()


def test_a_misnamed_campaign_file_is_refused(tmp_path, monkeypatch):
    sys.path.insert(0, str(TOOLS))
    import sync_campaigns
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(new_region()), encoding="utf-8")
    with pytest.raises(ValueError, match="acre.monitor_01.json"):
        sync_campaigns.build_index([path])
