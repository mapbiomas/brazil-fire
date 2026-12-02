"""M4 band picker: only the mosaics that exist, bands in spectral order."""
import sys
from pathlib import Path

import ipywidgets as widgets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "fire_catalog" / "core"))

import M4_bands as mb

BANDS = ["nbr", "swir2", "dayOfYear", "red", "ndvi", "blue", "nir", "green", "swir1"]


class FakeTrainer:
    def __init__(self, mosaics=("median", "minnbr_buffer", "minnbr"), sensors=("sentinel2",), bands=BANDS):
        self.band_chk_map = {(s, m, "mensal", b): widgets.Checkbox(value=False)
                             for s in sensors for m in mosaics for b in bands}


def checked(t):
    return sorted((k[0], k[1], k[3]) for k, c in t.band_chk_map.items() if c.value)


def test_spectral_order_then_indices_then_day_of_year():
    assert sorted(BANDS, key=mb.band_rank) == ["blue", "green", "red", "nir", "swir1", "swir2", "nbr", "ndvi", "dayOfYear"]


def test_mosaic_labels():
    assert [mb.mosaic_label(m) for m in ("minnbr", "minnbr_buffer", "median", "minndvi")] == \
        ["minNBR", "minNBR + buffer", "Median", "minNDVI"]


def test_only_existing_mosaics_and_the_default_selection():
    t = FakeTrainer()
    p = mb.BandPicker(t)
    assert p.mosaic_buttons.options == (("minNBR", "minnbr"), ("minNBR + buffer", "minnbr_buffer"), ("Median", "median"))
    assert p.mosaic == "minnbr"
    assert checked(t) == [("sentinel2", "minnbr", b) for b in ("nir", "red", "swir1", "swir2")]
    assert list(p.pills)[:6] == ["blue", "green", "red", "nir", "swir1", "swir2"]
    assert "fc-band-blue" in p.pills["blue"]._dom_classes


def test_switching_mosaic_moves_the_same_bands():
    t = FakeTrainer()
    p = mb.BandPicker(t)
    p.mosaic_buttons.value = "median"
    assert {k[1] for k in checked(t)} == {"median"} and len(checked(t)) == 4
    p.pills["blue"].value = True
    assert ("sentinel2", "median", "blue") in checked(t)


def test_bands_missing_in_a_mosaic_are_disabled():
    t = FakeTrainer(mosaics=("minnbr",), bands=["red", "nir", "swir1", "swir2"])
    t.band_chk_map[("sentinel2", "median", "mensal", "nbr")] = widgets.Checkbox(value=False)
    p = mb.BandPicker(t)
    p.mosaic_buttons.value = "median"
    assert p.pills["red"].disabled and not p.pills["nbr"].disabled and checked(t) == []


def test_existing_selection_is_kept():
    t = FakeTrainer()
    t.band_chk_map[("sentinel2", "median", "mensal", "nbr")].value = True
    p = mb.BandPicker(t)
    assert p.mosaic == "median" and checked(t) == [("sentinel2", "median", "nbr")]


def test_sensor_row_only_with_several_sensors_and_no_mosaic_warning():
    assert mb.BandPicker(FakeTrainer()).sensor_row.layout.display == "none"
    p = mb.BandPicker(FakeTrainer(sensors=("landsat", "sentinel2")))
    assert p.sensor_row.layout.display == "" and p.sensor.value == "sentinel2"
    empty = mb.BandPicker(FakeTrainer(mosaics=()))
    assert "⚠" in empty.status.value


def test_set_state_and_matches():
    t = FakeTrainer()
    p = mb.BandPicker(t)
    p.set_state(mosaic="median", bands=("nbr",))
    assert p.matches({"mosaic": "median", "bands": ("nbr",)}) and checked(t) == [("sentinel2", "median", "nbr")]
