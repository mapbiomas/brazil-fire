"""M7, M8 and M9 notebook interfaces drive the Python modules (no Earth Engine needed)."""
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import M7_filters as m7
import M7_merge as merge
import M7_ui
import M8_stats as m8
import M8_ui
import M9_promote as m9
import M9_ui
import M_campaigns
from M_lang import L
from fake_ee import FakeEE


@pytest.fixture
def peru():
    return M_campaigns.load_campaigns(refresh=True)["peru.monitor_01"]


@pytest.fixture
def world(monkeypatch, peru):
    regional = merge.regional_root(peru)
    root = m7.filtered_root(peru)
    a = f"{root}/propuesta_a"
    fee = FakeEE({
        regional: [(f"{regional}/model_a", "IMAGE_COLLECTION"), (f"{regional}/model_b", "IMAGE_COLLECTION")],
        f"{regional}/model_a": [f"{regional}/model_a/c_amazonia_2025_06", f"{regional}/model_a/c_andes_2025_07"],
        f"{regional}/model_b": [f"{regional}/model_b/c_andes_2025_07"],
        root: [(a, "FOLDER")],
        a: [(f"{a}/ft00", "IMAGE_COLLECTION"), (f"{a}/ft01", "IMAGE_COLLECTION")],
        f"{a}/ft00": [f"{a}/ft00/2025_06", f"{a}/ft00/2025_07"],
        f"{a}/ft01": [f"{a}/ft01/2025_06"],
    })
    for mod in (m7, merge, m8, m9):
        monkeypatch.setattr(mod, "ee", fee)
    saved = {}
    monkeypatch.setattr(merge, "load_choice", lambda c, p: dict(saved.get(p, {})))
    monkeypatch.setattr(merge, "save_choice", lambda c, p, choice: saved.__setitem__(p, dict(choice)))
    fee.saved_choices = saved
    return fee


def test_m7_periods_models_and_saved_choice(world, peru):
    ui = M7_ui.M7UI(peru)
    ui.region_names = ["amazonia", "andes"]
    assert ui.load_periods() == ["2025_06", "2025_07"] and ui.period.value == "2025_07"
    ui.load_models()
    andes = ui.region_boxes["andes"]
    assert [v for _, v in andes.options] == ["", "model_a", "model_b"]
    assert [v for _, v in ui.region_boxes["amazonia"].options] == [""]  # nothing for 2025_07
    andes.value = "model_b"
    ui.save()
    assert world.saved_choices == {"propuesta_a": {"andes": "model_b"}}
    ui.load_models()  # saved choice comes back
    assert ui.region_boxes["andes"].value == "model_b"


def test_m7_build_ft00_dry_run_then_start(world, peru):
    ui = M7_ui.M7UI(peru)
    ui.region_names = ["amazonia", "andes"]
    ui.load_periods()
    ui.load_models()
    ui.region_boxes["andes"].value = "model_a"
    monkey_regions = merge.export_period
    calls = []

    def fake_export(campaign, proposal, period, choice, region_names=None, regions=None, dry_run=False):
        calls.append((period, dict(choice), dry_run))
        return {"period": period, "status": "planned" if dry_run else "started"}

    merge.export_period = fake_export
    try:
        assert ui.build_ft00()[0]["status"] == "planned"
        ui.dry_run.value, ui.all_periods.value = False, True
        assert [r["status"] for r in ui.build_ft00()] == ["started", "started"]
    finally:
        merge.export_period = monkey_regions
    assert calls[0] == ("2025_07", {"andes": "model_a"}, True)
    assert [c[0] for c in calls[1:]] == ["2025_06", "2025_07"]


def test_m7_filters_plan_and_export(world, peru):
    ui = M7_ui.M7UI(peru)
    assert [p["period"] for p in ui.load_plan()] == ["2025_07"]
    assert ui.pending.value == ("2025_07",) and ui.export_btn.description.endswith("(1)")
    assert ui.export() == [p for p in m7.plan_stage(peru, "propuesta_a", "ft01")] and not world.started
    ui.dry_run.value = False
    plan = ui.export()
    assert plan[0]["task_id"] == "T1" and world.started[0].kwargs["assetId"].endswith("/ft01/2025_07")


def test_m8_lists_proposals_and_warns_when_empty(world, peru):
    ui = M8_ui.M8UI(peru, m8.proposals(peru))
    assert list(ui.proposal.options) == ["propuesta_a"] and ui.stages.value == m7.STAGES
    empty = M8_ui.M8UI(peru, [])
    assert empty.proposal.value == "propuesta_a" and empty.notes[0][2] == "warn"


def test_m9_rows_promote_and_unpromote(world, peru):
    ui = M9_ui.M9UI(peru)
    ui.refresh()
    assert sorted(ui.choices) == ["2025_06", "2025_07"]
    ui.choices["2025_06"].value = ("propuesta_a", "ft01")
    assert ui.selections() == [("propuesta_a", "ft01", "2025_06")]
    assert ui.promote() == {"2025_06": "promoted"}
    assert world.data.copies == [(m7.filtered_root(peru) + "/propuesta_a/ft01/2025_06", m9.pre_public_dir(peru) + "/2025_06")]


def test_m9_render_shows_promoted_and_warnings(world, peru):
    grid = {"2025_06": [("propuesta_a", "ft01")], "2025_07": [("propuesta_a", "ft00")]}
    done = {"2025_06": {"proposal": "propuesta_a", "stage": "ft01"}, "2024_12": {"proposal": None, "stage": None}}
    ui = M9_ui.M9UI(peru, grid, done)
    assert list(ui.choices) == ["2025_07"]
    assert list(ui.unpromote.options) == ["2024_12", "2025_06"]
    assert ui.notes == [(L.M9P_SYNC_WARN, "2024_12", "warn")]


def test_strings_exist_in_three_languages():
    import M_lang
    keys = [k for k in vars(L) if k.startswith(("PP_", "M7F_", "M8S_", "M9P_"))]
    assert len(keys) == 38
    for table in (M_lang.STRINGS_ES, M_lang.STRINGS_PT):
        assert all(k in table for k in keys)
