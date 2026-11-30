"""Band picker of the M4 wizard: reduction first, then bands in spectral order.

    Reduction   [minNBR] [QualityMosaic] [Median] [Mean]   [ ] INPE buffer
    Quality     (NBR) minimum / maximum            (only with QualityMosaic; click NBR to change it)
    Bands       BLUE GREEN RED NIR SWIR1 SWIR2 | NBR NDVI ... | DAYOFYEAR

Default: minNBR, the quality mosaic of the minimum NBR, with red, nir, swir1 and swir2 (the monitor
suggestion). While the quality band is being changed, the band pills choose the quality
band instead (one click picks it and the pills go back to choosing bands). Choosing
QualityMosaic starts there; clicking the quality pill starts it again.

The picker only writes the checkboxes of ``ModelTrainerUI.band_chk_map`` (keys
``(sensor, mosaic, period, band)``), so training keeps reading the same structure. A
combination that M1 did not export shows a warning instead of silently training on nothing.
"""
import html
import re

import ipywidgets as widgets

from M_lang import L

SPECTRAL = ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir2", "swir1", "swir2"]
LAST = ["dayofyear"]
DEFAULT_BANDS = ("red", "nir", "swir1", "swir2")
REDUCTIONS = [("minNBR", "minnbr"), ("QualityMosaic", "quality"), ("Median", "median"), ("Mean", "mean")]

# Standard recipes: one click sets the reduction, the bands and the network.
# "free" keeps whatever is chosen by hand.
_RECIPE = {"reduction": "minnbr", "quality": "nbr", "sense": "min", "buffer": False,
           "bands": DEFAULT_BANDS, "layers": "7, 14, 7, 14, 7"}
STANDARDS = {
    "annual": dict(_RECIPE, period="anual"),
    "monthly": dict(_RECIPE, period="mensal"),
}
PERIOD_LABELS = {"monthly": "mensal", "yearly": "anual"}

# Visible bands get their own color; NIR/SWIR a warm tone, indices a neutral one.
_COLORS = {"blue": "#2f6fd6", "green": "#2e9e4f", "red": "#d64545", "coastal": "#5b5bd6",
           "rededge1": "#b5523b", "rededge2": "#a8553f", "rededge3": "#9a5842", "nir": "#8a5a44",
           "nir2": "#8a5a44", "swir1": "#a0703a", "swir2": "#86602f"}

CSS = "".join(
    f".fc-root .fc-band-{b}.widget-toggle-button {{ border:1px solid {c} !important; color:{c} !important; }}"
    f".fc-root .fc-band-{b}.widget-toggle-button.mod-active {{ background:{c} !important; color:#fff !important; }}"
    for b, c in _COLORS.items()) + (
    ".fc-root .fc-band.widget-toggle-button { border-radius:999px !important; font-weight:650; margin:2px 3px !important; }"
    ".fc-root .fc-band.widget-toggle-button.mod-active { box-shadow:none !important; }"
    ".fc-root .fc-bands-quality .fc-band.widget-toggle-button { border-style:dashed !important; }"
    ".fc-root .fc-band-sep { width:1px; align-self:stretch; background:var(--line); margin:0 6px; }")


def band_rank(band):
    """Spectral order (blue → swir2), then indices alphabetically, dayOfYear last."""
    b = band.lower()
    if b in SPECTRAL:
        return (0, SPECTRAL.index(b), b)
    if b in LAST:
        return (2, LAST.index(b), b)
    return (1, 0, b)


def band_group(band):
    return band_rank(band)[0]


def parse_mosaic(mosaic):
    """'minnbr_buffer' → ('quality', 'nbr', 'min', True); 'median' → ('median', None, None, False)."""
    m = (mosaic or "").lower()
    buffer = m.endswith("_buffer")
    base = m[:-len("_buffer")] if buffer else m
    match = re.fullmatch(r"(min|max)(\w+)", base)
    if match:
        return ("quality", match.group(2), match.group(1), buffer)
    return (base, None, None, buffer)


def mosaic_id(reduction, quality_band="nbr", sense="min", buffer=False):
    base = f"{sense}{quality_band}" if reduction == "quality" else reduction
    return base + ("_buffer" if buffer else "")


class BandPicker:
    def __init__(self, trainer, on_change=None):
        self.t = trainer
        self.on_change = on_change or (lambda: None)
        keys = list(trainer.band_chk_map)
        self.sensors = sorted({k[0] for k in keys}) or ["sentinel2"]
        self.mosaics = sorted({k[1] for k in keys})
        self.period = keys[0][2] if keys else ""
        bands = sorted({k[3] for k in keys} | set(DEFAULT_BANDS) | {"nbr"}, key=band_rank)
        self.quality_mode = False

        start = self._initial()
        self.sensor = widgets.ToggleButtons(options=[(s.upper() if s != "sentinel2" else "Sentinel-2", s) for s in self.sensors],
                                            value=start["sensor"], style={"button_width": "auto"})
        self.reduction = widgets.ToggleButtons(options=REDUCTIONS, value=start["reduction"], style={"button_width": "auto"})
        self.sense = widgets.ToggleButtons(options=[(L.M4B_MIN, "min"), (L.M4B_MAX, "max")], value=start["sense"],
                                           style={"button_width": "auto"})
        self.buffer = widgets.Checkbox(value=start["buffer"], description=L.M4B_BUFFER, indent=False)
        self.quality_band = start["quality"]
        # The quality band is shown as its own pill; clicking it lets the band pills pick another one.
        self.change_quality = widgets.Button(layout=widgets.Layout(width="auto"), tooltip=L.M4B_PICK_QUALITY)
        self.change_quality.add_class("fc-band")
        self.hint = widgets.HTML()
        self.status = widgets.HTML()

        self.pills = {}
        row, previous = [], None
        for band in bands:
            if previous is not None and band_group(band) != band_group(previous):
                row.append(widgets.HTML().add_class("fc-band-sep"))
            pill = widgets.ToggleButton(value=band in start["bands"], description=band.upper(),
                                        layout=widgets.Layout(width="auto"))
            pill.add_class("fc-band")
            pill.add_class(f"fc-band-{band.lower()}")
            pill.observe(lambda c, b=band: self._on_pill(b, c), names="value")
            self.pills[band] = pill
            row.append(pill)
            previous = band
        self.pill_row = widgets.HBox(row, layout=widgets.Layout(flex_flow="row wrap", align_items="center"))

        def labelled(text, *children):
            return widgets.HBox([widgets.HTML(f"<b style='display:inline-block;width:110px'>{html.escape(text)}</b>"), *children],
                                layout=widgets.Layout(align_items="center", flex_flow="row wrap"))
        self.sensor_row = labelled(L.M4B_SENSOR, self.sensor)
        self.sensor_row.layout.display = "" if len(self.sensors) > 1 else "none"
        self.quality_row = labelled(L.M4B_QUALITY, self.change_quality, self.sense)
        self.box = widgets.VBox([
            widgets.HTML(f"<style>{CSS}</style>"),
            labelled(L.M4B_REDUCTION, self.reduction, self.buffer),
            self.sensor_row,
            self.quality_row,
            labelled(L.M4B_BANDS, self.pill_row),
            self.hint,
            self.status,
        ])
        for w in (self.sensor, self.sense, self.buffer):
            w.observe(lambda _c: None if self._syncing else self.apply(), names="value")
        self.reduction.observe(self._on_reduction, names="value")
        self.change_quality.on_click(lambda _b: self.set_quality_mode(not self.quality_mode))
        self.apply()

    # state
    def _initial(self):
        """What the trainer's checkboxes already say; else the monitor suggestion."""
        checked = [k for k, chk in self.t.band_chk_map.items() if chk.value]
        sensor = checked[0][0] if checked else ("sentinel2" if "sentinel2" in self.sensors else self.sensors[0])
        mosaic = checked[0][1] if checked else ("minnbr" if "minnbr" in self.mosaics or not self.mosaics else self.mosaics[0])
        reduction, quality, sense, buffer = parse_mosaic(mosaic)
        if (reduction, quality, sense) == ("quality", "nbr", "min"):
            reduction = "minnbr"  # the usual quality mosaic has its own button
        if reduction not in dict((v, n) for n, v in REDUCTIONS):
            reduction, quality, sense = "minnbr", "nbr", "min"
        bands = {k[3] for k in checked if k[0] == sensor and k[1] == mosaic} or set(DEFAULT_BANDS)
        return {"sensor": sensor, "reduction": reduction, "quality": quality or "nbr", "sense": sense or "min",
                "buffer": buffer, "bands": bands}

    @property
    def mosaic(self):
        return mosaic_id(self.reduction.value, self.quality_band, self.sense.value, self.buffer.value)

    def selected(self):
        return [b for b, p in self.pills.items() if p.value]

    def available(self):
        return {k[3] for k in self.t.band_chk_map if k[0] == self.sensor.value and k[1] == self.mosaic}

    def exported(self):
        return any(k[0] == self.sensor.value and k[1] == self.mosaic for k in self.t.band_chk_map)

    # interaction
    def set_quality_mode(self, on):
        self.quality_mode = on
        if on:
            self.pill_row.add_class("fc-bands-quality")
        else:
            self.pill_row.remove_class("fc-bands-quality")
        self.apply()

    def _on_reduction(self, change):
        if self._syncing:
            return
        if change["new"] == "quality":
            self.set_quality_mode(True)  # choosing QualityMosaic goes straight to picking its band
        else:
            self.quality_mode = False
            self.pill_row.remove_class("fc-bands-quality")
            self.apply()

    def _on_pill(self, band, change):
        if self._syncing:
            return
        if self.quality_mode:
            self.quality_band = band
            self._syncing = True
            self.pills[band].value = change["old"]  # the click chose the quality band, it did not toggle the band
            self._syncing = False
            self.set_quality_mode(False)
            return
        self.apply()

    _syncing = False

    def apply(self):
        """Show the state and write it to the trainer's checkboxes."""
        quality = self.reduction.value == "quality"
        self.quality_row.layout.display = "" if quality else "none"
        self.change_quality.description = self.quality_band.upper() + (" …" if self.quality_mode else "")
        self.buffer.layout.display = "" if any(m.endswith("_buffer") for m in self.mosaics) or self.buffer.value else "none"
        available = self.available()
        for band, pill in self.pills.items():
            pill.disabled = not self.quality_mode and bool(available) and band not in available
        if self.quality_mode:
            self.hint.value = f"<div style='font-size:12px'>👉 {html.escape(L.M4B_PICK_QUALITY)}</div>"
        else:
            self.hint.value = ""
        chosen = set(self.selected()) & available
        for (s, m, _p, b), chk in self.t.band_chk_map.items():
            want = s == self.sensor.value and m == self.mosaic and b in chosen
            if chk.value != want:
                chk.value = want
        if not self.exported():
            self.status.value = (f"<div style='font-size:12px;color:#9a5b00'>⚠ "
                                 f"{html.escape(L.M4B_NOT_EXPORTED.format(mosaic=self.mosaic))}</div>")
        else:
            self.status.value = ""
        self.on_change()

    def state(self):
        return {"reduction": self.reduction.value, "quality": self.quality_band, "sense": self.sense.value,
                "buffer": self.buffer.value, "bands": tuple(sorted(self.selected(), key=band_rank))}

    def set_state(self, reduction, quality, sense, buffer, bands, **_ignored):
        """Apply a whole recipe at once (one refresh at the end)."""
        self._syncing = True
        try:
            self.quality_mode = False
            self.pill_row.remove_class("fc-bands-quality")
            self.reduction.value, self.quality_band, self.sense.value, self.buffer.value = reduction, quality, sense, buffer
            for band, pill in self.pills.items():
                pill.value = band in bands
        finally:
            self._syncing = False
        self.apply()

    def matches(self, recipe):
        here = self.state()
        return (all(here[k] == recipe[k] for k in ("reduction", "sense", "buffer"))
                and (recipe["reduction"] != "quality" or here["quality"] == recipe["quality"])
                and set(here["bands"]) == set(recipe["bands"]))

    def describe(self):
        """'QualityMosaic min NBR' / 'Median' (+ buffer)."""
        if self.reduction.value == "quality":
            text = f"QualityMosaic {self.sense.value} {self.quality_band.upper()}"
        else:
            text = dict((v, n) for n, v in REDUCTIONS)[self.reduction.value]
        return text + (" + buffer" if self.buffer.value else "")
