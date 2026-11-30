"""M4 band picker: reduction first, bands in spectral order, quality band chosen with the pills."""
import sys
from pathlib import Path

import ipywidgets as widgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M4_bands as mb

BANDS = ["nbr", "swir2", "dayOfYear", "red", "ndvi", "blue", "nir", "green", "swir1"]


class FakeTrainer:
    def __init__(self, mosaics=("minnbr", "minnbr_buffer", "median"), sensors=("sentinel2",)):
        self.band_chk_map = {(s, m, "mensal", b): widgets.Checkbox(value=False)
                             for s in sensors for m in mosaics for b in BANDS}


def checked(t):
    return sorted((k[0], k[1], k[3]) for k, c in t.band_chk_map.items() if c.value)


def test_spectral_order_then_indices_then_day_of_year():
    assert sorted(BANDS, key=mb.band_rank) == ["blue", "green", "red", "nir", "swir1", "swir2", "nbr", "ndvi", "dayOfYear"]


def test_parse_and_build_mosaic_ids():
    assert mb.parse_mosaic("minnbr_buffer") == ("quality", "nbr", "min", True)
    assert mb.parse_mosaic("median") == ("median", None, None, False)
    assert mb.mosaic_id("quality", "ndvi", "max") == "maxndvi"
    assert mb.mosaic_id("mean", buffer=True) == "mean_buffer"


def test_default_is_min_nbr_quality_mosaic_with_red_nir_swir():
    t = FakeTrainer()
    p = mb.BandPicker(t)
    assert p.reduction.value == "minnbr" and p.mosaic == "minnbr" and p.quality_row.layout.display == "none"
    assert checked(t) == [("sentinel2", "minnbr", b) for b in ("nir", "red", "swir1", "swir2")]
    assert list(p.pills)[:6] == ["blue", "green", "red", "nir", "swir1", "swir2"]
    assert "fc-band-blue" in p.pills["blue"]._dom_classes


def test_reduction_and_buffer_move_the_same_bands():
    t = FakeTrainer()
    p = mb.BandPicker(t)
    p.reduction.value = "median"
    assert {k[1] for k in checked(t)} == {"median"} and p.quality_row.layout.display == "none"
    p.reduction.value = "minnbr"
    p.buffer.value = True
    assert {k[1] for k in checked(t)} == {"minnbr_buffer"}
    p.pills["blue"].value = True
    assert ("sentinel2", "minnbr_buffer", "blue") in checked(t)


def test_pills_pick_the_quality_band_for_a_moment():
    t = FakeTrainer()
    changes = []
    p = mb.BandPicker(t, on_change=lambda: changes.append(1))
    p.reduction.value = "quality"                # goes straight to picking the quality band
    assert p.quality_row.layout.display == "" and p.mosaic == "minnbr" and p.change_quality.description == "NBR …"
    assert p.quality_mode and "fc-bands-quality" in p.pill_row._dom_classes
    p.pills["ndvi"].value = True          # chooses NDVI as quality band, does not add the band
    assert not p.quality_mode and p.quality_band == "ndvi" and not p.pills["ndvi"].value
    assert p.change_quality.description == "NDVI"
    p.change_quality.click()                     # the quality pill reopens the choice
    assert p.quality_mode
    p.change_quality.click()
    assert not p.quality_mode
    p.sense.value = "max"
    assert p.mosaic == "maxndvi" and checked(t) == []
    assert "maxndvi" in p.status.value and changes
    assert p.describe() == "QualityMosaic max NDVI"


def test_existing_selection_is_kept():
    t = FakeTrainer()
    t.band_chk_map[("sentinel2", "median", "mensal", "nbr")].value = True
    p = mb.BandPicker(t)
    assert p.reduction.value == "median" and checked(t) == [("sentinel2", "median", "nbr")]


def test_sensor_row_only_with_several_sensors():
    assert mb.BandPicker(FakeTrainer()).sensor_row.layout.display == "none"
    p = mb.BandPicker(FakeTrainer(sensors=("landsat", "sentinel2")))
    assert p.sensor_row.layout.display == "" and p.sensor.value == "sentinel2"
