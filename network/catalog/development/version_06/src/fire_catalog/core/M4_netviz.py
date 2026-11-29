"""Live view of the M4 network while it learns (and afterwards, step by step).

Pure functions that turn a training snapshot into SVG/HTML, plus one widget
(`TrainingPanel`) that is updated in place, so the cell does not flicker the way
a matplotlib figure redrawn at every checkpoint does.

A snapshot (one per checkpoint, ~20 per training) is a dict:

    {
      "step": 3500, "n_iters": 7000,
      "layers": [n_in, 7, 14, 7, 14, 7, 1],        # neurons per column
      "inputs": ["blue", "nir", "swir1", "nbr"],     # input names (bands / indices)
      "weights": [W0 (n_in x 7), W1 (7 x 14), ...],  # one matrix per connection
      "act_fire": [a0, a1, ...],                     # mean activation per neuron, fire samples
      "act_nofire": [a0, a1, ...],                   # same, non-fire samples
      "preds": array, "y_true": array,               # validation sample (probability, label)
    }

and `history` is the one already kept by ModelTrainer.train
({'steps', 'loss', 'acc', 'val_acc'}).

Colors follow M_theme: terracotta = responds to fire, sky = responds to
non-fire, sand = neutral. A neuron that changed a lot since the previous
checkpoint gets a mustard halo: that is the "blink" while the network learns.
"""
from html import escape

import numpy as np

from M_theme import TOKENS

FIRE = TOKENS["accent"]      # terracotta
NOFIRE = "#4f7f95"           # deeper sky, readable on sand
NEUTRAL = TOKENS["line"]
INK = TOKENS["ink"]
MUTED = TOKENS["muted"]
BLINK = "#d9a441"            # mustard halo


# ---------------------------------------------------------------------------
# Snapshot helpers
# ---------------------------------------------------------------------------

def make_snapshot(step, n_iters, layer_sizes, inputs, weights, acts, preds, y_true):
    """Build a snapshot from raw arrays.

    acts: list with one (n_samples, n_neurons) array per column (inputs included),
    computed on the fixed validation sample; split here by class.
    """
    y = np.asarray(y_true).reshape(-1).astype(int)
    fire, nofire = y == 1, y == 0

    def _mean(a, mask):
        a = np.asarray(a, dtype=np.float32)
        return a[mask].mean(axis=0) if mask.any() else np.zeros(a.shape[1], np.float32)

    return {
        "step": int(step), "n_iters": int(n_iters),
        "layers": [int(n) for n in layer_sizes],
        "inputs": list(inputs),
        "weights": [np.asarray(w, dtype=np.float32) for w in weights],
        "act_fire": [_mean(a, fire) for a in acts],
        "act_nofire": [_mean(a, nofire) for a in acts],
        "preds": np.asarray(preds, dtype=np.float32).reshape(-1),
        "y_true": y,
    }


def snapshot_to_arrays(index, snapshot):
    """Flatten a snapshot into npz-friendly keys (stored next to embeds_/preds_)."""
    out = {f"layers_{index}": np.asarray(snapshot["layers"], dtype=np.int32)}
    for j, w in enumerate(snapshot["weights"]):
        out[f"w_{index}_{j}"] = w
    for j, a in enumerate(snapshot["act_fire"]):
        out[f"actf_{index}_{j}"] = a
    for j, a in enumerate(snapshot["act_nofire"]):
        out[f"actn_{index}_{j}"] = a
    return out


def snapshot_from_arrays(data, index, inputs=None, history=None):
    """Rebuild snapshot `index` from a snapshots_data.npz dict; None if it has no network data."""
    key = f"layers_{index}"
    if key not in data:
        return None
    layers = [int(n) for n in np.asarray(data[key]).tolist()]
    n_conn = len(layers) - 1
    steps = (history or {}).get("steps") or []
    return {
        "step": int(steps[index]) if index < len(steps) else index,
        "n_iters": int(steps[-1]) if steps else 0,
        "layers": layers,
        "inputs": list(inputs or [f"x{i}" for i in range(layers[0])]),
        "weights": [np.asarray(data[f"w_{index}_{j}"]) for j in range(n_conn)],
        "act_fire": [np.asarray(data[f"actf_{index}_{j}"]) for j in range(len(layers))],
        "act_nofire": [np.asarray(data[f"actn_{index}_{j}"]) for j in range(len(layers))],
        "preds": np.asarray(data.get(f"preds_{index}", [])).reshape(-1),
        "y_true": np.asarray(data.get("y_true", [])).reshape(-1),
    }


# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _mix(a, b, t):
    t = float(min(1.0, max(0.0, t)))
    ra, rb = _hex(a), _hex(b)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ra, rb))


def _preference(act_fire, act_nofire):
    """Per-neuron preference in [-1, 1]: +1 fires only for burned pixels, -1 only for unburned."""
    f = np.asarray(act_fire, dtype=np.float64)
    n = np.asarray(act_nofire, dtype=np.float64)
    scale = max(float(np.max(np.abs(np.concatenate([f, n])))) if f.size else 0.0, 1e-9)
    return np.clip((f - n) / scale, -1, 1), np.clip(np.maximum(np.abs(f), np.abs(n)) / scale, 0, 1)


def neuron_color(pref, strength):
    base = FIRE if pref >= 0 else NOFIRE
    return _mix(TOKENS["surface"], base, 0.15 + 0.85 * abs(pref) * (0.4 + 0.6 * strength))


# ---------------------------------------------------------------------------
# SVG pieces
# ---------------------------------------------------------------------------

def network_svg(snapshot, previous=None, width=620, height=300, max_edges_per_pair=160):
    """The network: one column per layer, neurons lit by what they respond to, edges by weight."""
    layers = snapshot["layers"]
    n_cols = len(layers)
    pad_x, pad_top, pad_bottom = 70, 18, 26
    col_x = [pad_x + i * (width - 2 * pad_x) / max(1, n_cols - 1) for i in range(n_cols)]
    tallest = max(layers)
    radius = max(4.0, min(11.0, (height - pad_top - pad_bottom) / (2.6 * tallest)))

    def ys(n):
        span = height - pad_top - pad_bottom
        gap = min(span / max(1, n), radius * 2.8)
        top = pad_top + (span - gap * (n - 1)) / 2
        return [top + k * gap for k in range(n)]

    pos = [[(col_x[i], y) for y in ys(n)] for i, n in enumerate(layers)]
    parts = [f"<svg viewBox='0 0 {width} {height}' width='100%' style='max-width:{width}px;display:block' "
             f"xmlns='http://www.w3.org/2000/svg' font-family='Segoe UI, system-ui, sans-serif'>"]

    # Edges: color = sign, width/opacity = |w| relative to the strongest of that pair of layers.
    for j, w in enumerate(snapshot["weights"]):
        w = np.asarray(w, dtype=np.float64)
        if not w.size:
            continue
        top = np.max(np.abs(w)) or 1.0
        idx = np.dstack(np.unravel_index(np.argsort(-np.abs(w), axis=None), w.shape))[0][:max_edges_per_pair]
        for a, b in idx[::-1]:
            v = w[a, b] / top
            (x1, y1), (x2, y2) = pos[j][a], pos[j + 1][b]
            color = FIRE if v >= 0 else NOFIRE
            parts.append(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{color}' "
                         f"stroke-opacity='{0.08 + 0.6 * abs(v):.2f}' stroke-width='{0.4 + 2.6 * abs(v):.2f}'/>")

    # Neurons
    for i, column in enumerate(pos):
        pref, strength = _preference(snapshot["act_fire"][i], snapshot["act_nofire"][i])
        changed = None
        if previous is not None and i < len(previous["act_fire"]) and \
                len(previous["act_fire"][i]) == len(snapshot["act_fire"][i]):
            old_pref, _ = _preference(previous["act_fire"][i], previous["act_nofire"][i])
            changed = np.abs(pref - old_pref)
        for k, (x, y) in enumerate(column):
            if changed is not None and changed[k] > 0.25:
                parts.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{radius + 4:.1f}' fill='none' "
                             f"stroke='{BLINK}' stroke-width='2.5' stroke-opacity='{min(1, changed[k]):.2f}'/>")
            title = (f"{'input ' + snapshot['inputs'][k] if i == 0 and k < len(snapshot['inputs']) else f'layer {i} · neuron {k + 1}'}"
                     f" | fire {float(snapshot['act_fire'][i][k]):.3f} · non-fire {float(snapshot['act_nofire'][i][k]):.3f}")
            parts.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{radius:.1f}' fill='{neuron_color(pref[k], strength[k])}' "
                         f"stroke='{INK}' stroke-opacity='.35' stroke-width='.8'><title>{escape(title)}</title></circle>")
        # Column labels
        label = "inputs" if i == 0 else ("output" if i == n_cols - 1 else f"{layers[i]}")
        parts.append(f"<text x='{col_x[i]:.1f}' y='{height - 6}' text-anchor='middle' font-size='11' fill='{MUTED}'>{label}</text>")

    # Input names on the left, output on the right
    for k, (x, y) in enumerate(pos[0]):
        name = snapshot["inputs"][k] if k < len(snapshot["inputs"]) else f"x{k}"
        parts.append(f"<text x='{x - radius - 6:.1f}' y='{y + 4:.1f}' text-anchor='end' font-size='11' fill='{INK}'>{escape(name)}</text>")
    x, y = pos[-1][0]
    parts.append(f"<text x='{x + radius + 6:.1f}' y='{y + 4:.1f}' font-size='11' fill='{INK}'>P(fire)</text>")
    parts.append("</svg>")
    return "".join(parts)


def _polyline(xs, ys, x0, x1, y0, y1, box, color, dash=""):
    (left, top, w, h) = box
    pts = []
    for x, y in zip(xs, ys):
        px = left + (x - x0) / ((x1 - x0) or 1) * w
        py = top + h - (y - y0) / ((y1 - y0) or 1) * h
        pts.append(f"{px:.1f},{py:.1f}")
    extra = f" stroke-dasharray='{dash}'" if dash else ""
    return f"<polyline points='{' '.join(pts)}' fill='none' stroke='{color}' stroke-width='2'{extra}/>"


def curves_svg(history, upto=None, width=300, height=150):
    """Loss (left axis) and accuracy for training and validation (right axis)."""
    steps = list(history.get("steps") or [])
    n = len(steps) if upto is None else min(len(steps), upto + 1)
    box = (34, 12, width - 70, height - 34)
    parts = [f"<svg viewBox='0 0 {width} {height}' width='100%' style='max-width:{width}px' "
             f"xmlns='http://www.w3.org/2000/svg' font-family='Segoe UI, system-ui, sans-serif' font-size='10'>"]
    left, top, w, h = box
    parts.append(f"<rect x='{left}' y='{top}' width='{w}' height='{h}' fill='{TOKENS['surface']}' stroke='{NEUTRAL}'/>")
    if n:
        x0, x1 = steps[0], steps[-1] if len(steps) > 1 else steps[0] + 1
        loss = history.get("loss", [])[:n]
        lmax = max(history.get("loss") or [1]) or 1
        parts.append(_polyline(steps[:n], loss, x0, x1, 0, lmax, box, MUTED))
        parts.append(_polyline(steps[:n], history.get("acc", [])[:n], x0, x1, 0.5, 1.0, box, FIRE, "4 3"))
        parts.append(_polyline(steps[:n], history.get("val_acc", [])[:n], x0, x1, 0.5, 1.0, box, FIRE))
        parts.append(f"<text x='{left}' y='{height - 14}' fill='{MUTED}'>{steps[0]}</text>")
        parts.append(f"<text x='{left + w}' y='{height - 14}' text-anchor='end' fill='{MUTED}'>{x1}</text>")
    parts.append(f"<text x='{left - 4}' y='{top + 8}' text-anchor='end' fill='{MUTED}'>loss</text>")
    parts.append(f"<text x='{left + w + 4}' y='{top + 8}' fill='{FIRE}'>1.0</text>")
    parts.append(f"<text x='{left + w + 4}' y='{top + h}' fill='{FIRE}'>0.5</text>")
    parts.append(f"<text x='{left + w + 4}' y='{top + h / 2 + 4}' fill='{FIRE}'>acc</text>")
    parts.append(f"<text x='{left}' y='{height - 2}' fill='{MUTED}'>— loss · ‒ ‒ acc train · — acc validation</text>")
    parts.append("</svg>")
    return "".join(parts)


def histogram_svg(preds, y_true, width=300, height=150, bins=20):
    """Burn probability of the validation sample: burned pixels should move right, unburned left."""
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true).reshape(-1).astype(int)
    box = (12, 12, width - 24, height - 40)
    left, top, w, h = box
    parts = [f"<svg viewBox='0 0 {width} {height}' width='100%' style='max-width:{width}px' "
             f"xmlns='http://www.w3.org/2000/svg' font-family='Segoe UI, system-ui, sans-serif' font-size='10'>",
             f"<rect x='{left}' y='{top}' width='{w}' height='{h}' fill='{TOKENS['surface']}' stroke='{NEUTRAL}'/>"]
    if preds.size and preds.size == y.size:
        edges = np.linspace(0, 1, bins + 1)
        hf, _ = np.histogram(preds[y == 1], bins=edges)
        hn, _ = np.histogram(preds[y == 0], bins=edges)
        top_count = max(hf.max(initial=0), hn.max(initial=0), 1)
        bw = w / bins
        for i in range(bins):
            for counts, color, off in ((hn, NOFIRE, 0.0), (hf, FIRE, 0.5)):
                bh = counts[i] / top_count * h
                parts.append(f"<rect x='{left + i * bw + off * bw:.1f}' y='{top + h - bh:.1f}' width='{bw / 2:.1f}' "
                             f"height='{bh:.1f}' fill='{color}' fill-opacity='.85'/>")
        cut = left + 0.5 * w
        parts.append(f"<line x1='{cut}' y1='{top}' x2='{cut}' y2='{top + h}' stroke='{INK}' stroke-dasharray='3 3' stroke-opacity='.5'/>")
    parts.append(f"<text x='{left}' y='{top + h + 12}' fill='{MUTED}'>0</text>")
    parts.append(f"<text x='{left + w}' y='{top + h + 12}' text-anchor='end' fill='{MUTED}'>1</text>")
    parts.append(f"<text x='{left + w / 2}' y='{top + h + 12}' text-anchor='middle' fill='{MUTED}'>P(fire)</text>")
    parts.append(f"<text x='{left}' y='{height - 2}' fill='{NOFIRE}'>■ unburned</text>")
    parts.append(f"<text x='{left + 80}' y='{height - 2}' fill='{FIRE}'>■ burned</text>")
    parts.append("</svg>")
    return "".join(parts)


def status_line(snapshot, history, index=None, elapsed=None, title=None):
    n = len(history.get("steps") or [])
    i = (n - 1) if index is None else index
    val = history.get("val_acc") or []
    best = max(val[:i + 1]) if val else None
    pieces = [f"<b>{escape(title)}</b>" if title else "",
              f"step <b>{snapshot['step']:,}</b> of {snapshot['n_iters']:,}".replace(",", "."),
              f"checkpoint {i + 1} of {max(n, i + 1)}"]
    if i < len(history.get("loss", [])):
        pieces.append(f"loss {history['loss'][i]:.4f}")
    if i < len(val):
        pieces.append(f"validation accuracy <b>{val[i]:.1%}</b>")
    if best is not None:
        pieces.append(f"best {best:.1%}")
    if elapsed is not None:
        pieces.append(f"{elapsed:.0f} s")
    return " · ".join(p for p in pieces if p)


def legend_html():
    dot = "display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px;vertical-align:middle"
    return (f"<div style='font-size:11px;color:{MUTED};margin-top:4px'>"
            f"<span style='{dot};background:{FIRE}'></span>neuron responds to burned pixels"
            f"<span style='{dot};background:{NOFIRE}'></span>to unburned"
            f"<span style='{dot};background:{TOKENS['surface']};border:1px solid {MUTED}'></span>indifferent"
            f"<span style='{dot};border:2px solid {BLINK}'></span>changed since the last checkpoint"
            f" · lines: positive weight terracotta, negative blue, thicker = stronger</div>")


def panel_html(snapshot, history, previous=None, index=None, elapsed=None, title=None):
    """Whole panel for one checkpoint: status, network, curves and histogram."""
    card = (f"background:{TOKENS['surface']};border:1px solid {NEUTRAL};border-radius:12px;"
            f"padding:10px 12px;box-shadow:0 1px 3px {TOKENS['shadow']}")
    return (f"<div style='color:{INK};font-family:Segoe UI, system-ui, sans-serif'>"
            f"<div style='font-size:13px;margin:2px 0 8px'>{status_line(snapshot, history, index, elapsed, title)}</div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start'>"
            f"<div style='{card};flex:2 1 520px;min-width:300px'>{network_svg(snapshot, previous)}{legend_html()}</div>"
            f"<div style='display:flex;flex-direction:column;gap:12px;flex:1 1 280px;min-width:260px'>"
            f"<div style='{card}'>{curves_svg(history, upto=index)}</div>"
            f"<div style='{card}'>{histogram_svg(snapshot['preds'], snapshot['y_true'])}</div>"
            f"</div></div></div>")


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------

class TrainingPanel:
    """Panel updated in place during training; afterwards, a slider walks through the checkpoints."""

    def __init__(self, title=None):
        import ipywidgets as widgets
        from M_theme import style_widget
        self.title = title
        self.snapshots = []
        self.history = {}
        self.view = widgets.HTML()
        self.play = widgets.Play(interval=450, min=0, max=0, step=1, layout=widgets.Layout(display="none"))
        self.slider = widgets.IntSlider(min=0, max=0, description="Checkpoint", continuous_update=True,
                                        layout=widgets.Layout(width="60%", display="none"))
        widgets.jslink((self.play, "value"), (self.slider, "value"))
        self.slider.observe(lambda change: self.show(change["new"]), names="value")
        controls = widgets.HBox([self.play, self.slider])
        self.widget = widgets.VBox([style_widget(), controls, self.view])
        self.widget.add_class("fc-root")

    def update(self, snapshot, history, elapsed=None):
        """Called at each checkpoint during training."""
        previous = self.snapshots[-1] if self.snapshots else None
        self.snapshots.append(snapshot)
        self.history = history
        self.view.value = panel_html(snapshot, history, previous, None, elapsed, self.title)

    def show(self, index):
        if not self.snapshots:
            return
        index = max(0, min(index, len(self.snapshots) - 1))
        previous = self.snapshots[index - 1] if index else None
        self.view.value = panel_html(self.snapshots[index], self.history, previous, index, None, self.title)

    def finish(self):
        """Enable the time-travel controls (slider + play) after training."""
        if not self.snapshots:
            return
        last = len(self.snapshots) - 1
        for control in (self.play, self.slider):
            control.max = last
            control.layout.display = ""
        self.slider.value = last
        self.show(last)
