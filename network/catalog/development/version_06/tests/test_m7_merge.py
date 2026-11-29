"""M7 ft00 in Python follows M7_00_selection_merge.js."""
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import M7_filters as m7
import M7_merge as merge
import M_campaigns
from fake_ee import Expr, FakeEE


@pytest.fixture
def peru():
    return M_campaigns.load_campaigns(refresh=True)["peru.monitor_01"]


def test_period_and_region_from_names():
    assert merge.period_from_name("class_peru_r1_amazonia_2025_06") == "2025_06"
    assert merge.period_from_name("class_peru_amazonia_2024") == "2024"
    assert merge.period_from_name("no_period_here") is None
    assert merge.region_of("x_andes_norte_2025_06", ["amazonia", "andes_norte"]) == "andes_norte"


@pytest.fixture
def world(monkeypatch, peru):
    root = merge.regional_root(peru)
    fee = FakeEE({
        root: [(f"{root}/model_a", "IMAGE_COLLECTION"), (f"{root}/model_b", "IMAGE_COLLECTION"), (f"{root}/x", "FOLDER")],
        f"{root}/model_a": [f"{root}/model_a/c_amazonia_2025_06", f"{root}/model_a/c_andes_2025_06",
                            f"{root}/model_a/c_amazonia_2025_07"],
        f"{root}/model_b": [f"{root}/model_b/c_andes_2025_06"],
    })
    monkeypatch.setattr(merge, "ee", fee)
    monkeypatch.setattr(m7, "ee", fee)
    return fee


def test_available_models(world, peru):
    found = merge.available_models(peru, "2025_06", ["amazonia", "andes"])
    assert [m["model_id"] for m in found["amazonia"]] == ["model_a"]
    assert [m["model_id"] for m in found["andes"]] == ["model_a", "model_b"]


def test_compose_alphabetical_last_wins_and_scar_mask(world, peru):
    available = merge.available_models(peru, "2025_06", ["amazonia", "andes"])
    image, pairs, used = merge.compose({"andes": "model_b", "amazonia": "model_a", "costa": "model_z"},
                                       available, Expr("regions"), "region_nam")
    assert pairs == "amazonia:model_a,andes:model_b" and used == ["amazonia", "andes"]
    text = str(image)
    assert text.index("c_amazonia_2025_06") < text.index("c_andes_2025_06")
    assert ".where(Image(0).paint(regions.filter(Filter.eq('region_nam', 'andes')), 1).eq(1)" in text
    assert text.endswith(".gt(0))")  # updateMask(prob > 0)


def test_export_period(world, peru):
    out = merge.export_period(peru, "propuesta_a", "2025_06", {"amazonia": "model_a", "andes": "model_b"},
                              region_names=["amazonia", "andes"], regions=Expr("regions"))
    assert out["status"] == "started" and out["task_id"] == "T1"
    kwargs = world.started[0].kwargs
    assert kwargs["assetId"].endswith("/FILTERED/propuesta_a/ft00/2025_06")
    assert kwargs["description"] == "M7_ft00_PERU_MONITOR_01_propuesta_a_2025_06_MONTHLY"
    assert "'region_models': 'amazonia:model_a,andes:model_b'" in str(kwargs["image"])
    assert ("IMAGE_COLLECTION", m7.stage_collection(peru, "propuesta_a", "ft00")) in world.data.created


def test_export_period_nothing_chosen(world, peru):
    out = merge.export_period(peru, "propuesta_a", "2025_06", {"costa": "model_a"},
                              region_names=["amazonia", "andes", "costa"], regions=Expr("regions"))
    assert out["status"] == "no_regions" and out["missing"] == ["costa"] and not world.started
