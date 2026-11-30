"""Band picker of the M4 wizard: which mosaic, then bands in spectral order.

    Sensor   [Sentinel-2] [Landsat]                             (only with more than one)
    Mosaic   [minNBR] [minNBR + buffer] [Median] [minNDVI]     (only what M1/M2 produced)
    Bands    BLUE GREEN RED NIR SWIR1 SWIR2 | NBR NDVI ... | DAYOFYEAR

M4 decides nothing about how mosaics are made: the reduction (minNBR, median, ...) is
chosen and exported in M1 and assembled in M2. Here the buttons only list the mosaics
that exist for the campaign, and the pills the bands each one has. Default: minNBR with
the campaign's ``model_bands`` (red, nir, swir1 and swir2 unless the registry says otherwise).

The picker only writes the checkboxes of ``ModelTrainerUI.band_chk_map`` (keys
``(sensor, mosaic, period, band)``), so training keeps reading the same structure.
"""
import html

import ipywidgets as widgets

from M_lang import L

SPECTRAL = ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir2", "swir1", "swir2"]
LAST = ["dayofyear"]
DEFAULT_MOSAIC = "minnbr"
DEFAULT_BANDS = ("red", "nir", "swir1", "swir2")

# Standard recipes: one click sets the mosaic, the bands and the network.
_RECIPE = {"mosaic": DEFAULT_MOSAIC, "bands": DEFAULT_BANDS, "layers": "7, 14, 7, 14, 7"}
STANDARDS = {
    "annual": dict(_RECIPE, period="anual"),
    "monthly": dict(_RECIPE, period="mensal"),
}

# Visible bands get a colored dot (blue, green, red); NIR/SWIR a warm one. Selection looks
# the same for every band (filled pill), so the color never reads as "selected".
_COLORS = {"blue": "#2f6fd6", "green": "#2e9e4f", "red": "#d64545", "coastal": "#5b5bd6",
           "rededge1": "#b5523b", "rededge2": "#a8553f", "rededge3": "#9a5842", "nir": "#8a5a44",
           "nir2": "#8a5a44", "swir1": "#a0703a", "swir2": "#86602f"}

CSS = (
    ".fc-root .fc-band.widget-toggle-button { border-radius:999px !important; margin:2px 3px !important;"
    " border:1px solid var(--line) !important; background:var(--surface) !important; color:var(--ink) !important; }"
    ".fc-root .fc-band.widget-toggle-button.mod-active { background:var(--green-soft) !important;"
    " border-color:var(--green) !important; color:var(--green-ink) !important; font-weight:650; box-shadow:none !important; }"
    ".fc-root .fc-band.widget-toggle-button:disabled { opacity:.35; }"
    ".fc-root .fc-band-sep { width:1px; align-self:stretch; background:var(--line); margin:0 6px; }"
    + "".join(f".fc-root .fc-band-{b}.widget-toggle-button::before {{ content:''; display:inline-block; width:8px;"
              f" height:8px; border-radius:50%; background:{c}; margin-right:6px; vertical-align:middle; }}"
              for b, c in _COLORS.items()))


def default_bands():
    """The campaign's model_bands (fixed when it was registered), else the monitor suggestion."""
    try:
        import M0_auth_config
        bands = (M0_auth_config.CONFIG or {}).get("model_bands")
    except Exception:
        bands = None
    return tuple(bands) if bands else DEFAULT_BANDS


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


def mosaic_label(mosaic):
    """'minnbr' → 'minNBR', 'minnbr_buffer' → 'minNBR + buffer', 'median' → 'Median'."""
    m = (mosaic or "").lower()
    buffer = m.endswith("_buffer")
    base = m[:-len("_buffer")] if buffer else m
    for sense in ("min", "max"):
        if base.startswith(sense) and len(base) > len(sense):
            base = sense + base[len(sense):].upper()
            break
    else:
        base = base.capitalize()
    return base + (" + buffer" if buffer else "")


def mosaic_order(mosaic):
    """The default first, then its buffer, then the rest alphabetically."""
    m = mosaic.lower()
    return (0 if m == DEFAULT_MOSAIC else 1 if m.startswith(DEFAULT_MOSAIC) else 2, m)


class BandPicker:
    def __init__(self, trainer, on_change=None):
        self.t = trainer
        self.on_change = on_change or (lambda: None)
        keys = list(trainer.band_chk_map)
        self.sensors = sorted({k[0] for k in keys}) or ["sentinel2"]
        self.period = keys[0][2] if keys else ""
        bands = sorted({k[3] for k in keys} or set(default_bands()), key=band_rank)

        start = self._initial()
        self.sensor = widgets.ToggleButtons(options=[(s.upper() if s != "sentinel2" else "Sentinel-2", s) for s in self.sensors],
                                            value=start["sensor"], style={"button_width": "auto"})
        self.mosaic_buttons = widgets.ToggleButtons(style={"button_width": "auto"})
        self.status = widgets.HTML()
        self._fill_mosaics(start["mosaic"])

        self.pills = {}
        row, previous = [], None
        for band in bands:
            if previous is not None and band_group(band) != band_group(previous):
                row.append(widgets.HTML().add_class("fc-band-sep"))
            pill = widgets.ToggleButton(value=band in start["bands"], description=band.upper(),
                                        layout=widgets.Layout(width="auto"))
            pill.add_class("fc-band")
            pill.add_class(f"fc-band-{band.lower()}")
            pill.observe(lambda _c: None if self._syncing else self.apply(), names="value")
            self.pills[band] = pill
            row.append(pill)
            previous = band
        self.pill_row = widgets.HBox(row, layout=widgets.Layout(flex_flow="row wrap", align_items="center"))

        def labelled(text, *children):
            return widgets.HBox([widgets.HTML(f"<b style='display:inline-block;width:110px'>{html.escape(text)}</b>"), *children],
                                layout=widgets.Layout(align_items="center", flex_flow="row wrap"))
        self.sensor_row = labelled(L.M4B_SENSOR, self.sensor)
        self.sensor_row.layout.display = "" if len(self.sensors) > 1 else "none"
        self.box = widgets.VBox([
            widgets.HTML(f"<style>{CSS}</style>"),
            self.sensor_row,
            labelled(L.M4B_MOSAIC, self.mosaic_buttons),
            labelled(L.M4B_BANDS, self.pill_row),
            self.status,
        ])
        self.sensor.observe(self._on_sensor, names="value")
        self.mosaic_buttons.observe(lambda _c: None if self._syncing else self.apply(), names="value")
        self.apply()

    _syncing = False

    # state
    def mosaics(self, sensor):
        return sorted({k[1] for k in self.t.band_chk_map if k[0] == sensor}, key=mosaic_order)

    def _initial(self):
        """What the trainer's checkboxes already say; else the monitor suggestion."""
        checked = [k for k, chk in self.t.band_chk_map.items() if chk.value]
        if checked:
            sensor, mosaic = checked[0][0], checked[0][1]
            bands = {k[3] for k in checked if k[0] == sensor and k[1] == mosaic}
        else:
            sensor = "sentinel2" if "sentinel2" in self.sensors else self.sensors[0]
            mosaic, bands = DEFAULT_MOSAIC, set(default_bands())
        return {"sensor": sensor, "mosaic": mosaic, "bands": bands}

    def _fill_mosaics(self, wanted):
        available = self.mosaics(self.sensor.value)
        self._syncing = True
        try:
            self.mosaic_buttons.options = [(mosaic_label(m), m) for m in available]
            if available:
                self.mosaic_buttons.value = wanted if wanted in available else available[0]
        finally:
            self._syncing = False

    @property
    def mosaic(self):
        return self.mosaic_buttons.value

    def selected(self):
        return [b for b, p in self.pills.items() if p.value]

    def available(self):
        return {k[3] for k in self.t.band_chk_map if k[0] == self.sensor.value and k[1] == self.mosaic}

    # interaction
    def _on_sensor(self, _change):
        self._fill_mosaics(self.mosaic)
        self.apply()

    def apply(self):
        """Show the state and write it to the trainer's checkboxes."""
        available = self.available()
        for band, pill in self.pills.items():
            pill.disabled = band not in available
        chosen = set(self.selected()) & available
        for (s, m, _p, b), chk in self.t.band_chk_map.items():
            want = s == self.sensor.value and m == self.mosaic and b in chosen
            if chk.value != want:
                chk.value = want
        if not self.mosaic_buttons.options:
            self.status.value = f"<div style='font-size:12px;color:#9a5b00'>⚠ {html.escape(L.M4B_NO_MOSAICS)}</div>"
        else:
            self.status.value = ""
        self.on_change()

    def state(self):
        return {"mosaic": self.mosaic, "bands": tuple(sorted(self.selected(), key=band_rank))}

    def set_state(self, mosaic, bands, **_ignored):
        """Apply a whole recipe at once (one refresh at the end)."""
        self._syncing = True
        try:
            if mosaic in [v for _label, v in self.mosaic_buttons.options]:
                self.mosaic_buttons.value = mosaic
            for band, pill in self.pills.items():
                pill.value = band in bands
        finally:
            self._syncing = False
        self.apply()

    def matches(self, recipe):
        here = self.state()
        return here["mosaic"] == recipe["mosaic"] and set(here["bands"]) == set(recipe["bands"])

    def describe(self):
        return mosaic_label(self.mosaic) if self.mosaic else L.W_NONE
