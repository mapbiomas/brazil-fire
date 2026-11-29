"""M9 promotion in Python follows M9_00_promote_ui.js: copy to PRE_PUBLIC with origin metadata."""
import datetime
import sys
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import M7_filters as m7
import M8_stats as m8
import M9_promote as m9
import M_campaigns
from fake_ee import FakeEE


@pytest.fixture
def peru():
    return M_campaigns.load_campaigns(refresh=True)["peru.monitor_01"]


@pytest.fixture
def world(monkeypatch, peru):
    root = m7.filtered_root(peru)
    a, b = f"{root}/propuesta_a", f"{root}/propuesta_b"
    fee = FakeEE({
        root: [(a, "FOLDER"), (b, "FOLDER")],
        a: [(f"{a}/ft00", "IMAGE_COLLECTION"), (f"{a}/ft03", "IMAGE_COLLECTION")],
        b: [(f"{b}/ft02", "IMAGE_COLLECTION")],
        f"{a}/ft00": [f"{a}/ft00/2025_06"], f"{a}/ft03": [f"{a}/ft03/2025_06", f"{a}/ft03/2025_07"],
        f"{b}/ft02": [f"{b}/ft02/2025_07"],
    })
    for mod in (m7, m8, m9):
        monkeypatch.setattr(mod, "ee", fee)
    return fee


def test_paths(peru):
    assert m9.pre_public_dir(peru) == \
        "projects/mapbiomas-peru/assets/FIRE/CATALOG_01/MONITOR_01/LIBRARY_CLASSIFICATIONS/PRE_PUBLIC/monitor_01"


def test_candidates_grid(world, peru):
    assert m9.candidates(peru) == {
        "2025_06": [("propuesta_a", "ft00"), ("propuesta_a", "ft03")],
        "2025_07": [("propuesta_a", "ft03"), ("propuesta_b", "ft02")],
    }


def test_promote_creates_structure_copies_and_records_origin(world, peru):
    day = datetime.date(2026, 11, 29)
    result = m9.promote(peru, [("propuesta_a", "ft03", "2025_06"), ("propuesta_b", "ft02", "2025_06")], today=day)
    assert result == {"2025_06": "promoted"}  # one image per period
    kinds = [c for c in world.data.created if c[0] != "COPY"]
    assert kinds == [("FOLDER", m9.classifications_root(peru) + "/PRE_PUBLIC"),
                     ("IMAGE_COLLECTION", m9.pre_public_dir(peru))]
    dest = m9.pre_public_dir(peru) + "/2025_06"
    assert world.data.copies == [(m7.filtered_root(peru) + "/propuesta_a/ft03/2025_06", dest)]
    assert world.data.props[dest] == {
        "source_proposal": "propuesta_a", "source_stage": "ft03", "source_country": "peru",
        "source_campaign": "MONITOR_01", "source_periodicity": "monthly", "source_period": "2025_06",
        "promoted_date": "2026-11-29"}
    assert m9.promote(peru, [("propuesta_a", "ft03", "2025_06")]) == {"2025_06": "exists"}


def test_unpromote_and_sync_warnings(world, peru):
    grid = m9.candidates(peru)
    done = {"2025_06": {"proposal": "propuesta_a", "stage": "ft03"},
            "2025_07": {"proposal": "propuesta_a", "stage": "ft01"},  # stage no longer there
            "2025_08": {"proposal": None, "stage": None}}
    assert m9.sync_warnings(peru, grid, done) == ["2025_07", "2025_08"]
    m9.promote(peru, [("propuesta_a", "ft03", "2025_07")])
    assert m9.unpromote(peru, ["2025_07", "2025_09"]) == ["2025_07"]


def test_legacy_pre_public_collection(world, peru):
    base = m9.classifications_root(peru) + "/PRE_PUBLIC"
    world.data.infos = {base: {"type": "IMAGE_COLLECTION"}}
    world.data.assets[base] = ["x"]
    with pytest.raises(RuntimeError):
        m9.ensure_structure(peru)
