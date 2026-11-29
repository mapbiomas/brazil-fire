"""M3 in the notebook: inventory of the samples the GEE toolkit exported to GCS.

Sample collection stays in the Code Editor toolkit (drawing polygons needs the map).
The notebook only shows what is already in ``LIBRARY_SAMPLES/``: one row per CSV with its
period, size, date and, when the CSV is read, the number of polygons per class. M4 trains
on exactly these files, so this is the list to check before training.
"""
import html
import re

CLASS_COLUMNS = ("class", "label", "classe", "clase", "fire")


def period_of(name):
    """YYYY_MM or YYYY at the end of a sample name (same rule as M4)."""
    match = re.search(r"(\d{4})(?:_(\d{2}))?$", name)
    if not match:
        return ""
    return f"{match.group(1)}_{match.group(2)}" if match.group(2) else match.group(1)


def class_counts(frame):
    """{class: rows} using the first class-like column of a samples table, else {'rows': n}."""
    column = next((c for c in CLASS_COLUMNS if c in frame.columns), None)
    if column is None:
        return {"rows": int(len(frame))}
    return {str(k): int(v) for k, v in frame[column].value_counts().sort_index().items()}


def build_inventory(files, read=None):
    """Rows from [{name, size, updated}] (fsspec ls detail). ``read(name)`` returns a DataFrame or None."""
    rows = []
    for item in files:
        path = item.get("name", "")
        if not path.endswith(".csv"):
            continue
        name = path.split("/")[-1][:-4]
        row = {"sample": name, "period": period_of(name), "size_kb": round((item.get("size") or 0) / 1024, 1),
               "updated": str(item.get("updated") or item.get("mtime") or "")[:10], "classes": {}}
        if read is not None:
            try:
                frame = read(path)
                row["classes"] = class_counts(frame) if frame is not None else {}
            except Exception as exc:  # unreadable CSV: show it, do not stop the list
                row["classes"] = {"error": type(exc).__name__}
        rows.append(row)
    return sorted(rows, key=lambda r: (r["period"], r["sample"]), reverse=True)


def by_period(rows):
    """{period: number of sample files}, newest first."""
    out = {}
    for row in rows:
        out[row["period"] or "?"] = out.get(row["period"] or "?", 0) + 1
    return dict(sorted(out.items(), reverse=True))


def sample_inventory(read_csv=True):
    """Inventory of the active campaign (cell 0 must have run)."""
    import pandas as pd
    from M0_auth_config import CONFIG, gcs_samples_path
    from M_cache import _get_fs
    fs = _get_fs()
    base = f"{CONFIG['bucket']}/{gcs_samples_path()}"
    if not fs.exists(base):
        return []
    files = fs.ls(base, detail=True)

    def read(path):
        with fs.open(path, "r") as handle:
            return pd.read_csv(handle)
    return build_inventory(files, read if read_csv else None)


def inventory_html(rows):
    from M_lang import L
    from M_theme import TOKENS, note_html
    if not rows:
        return note_html(L.M3I_EMPTY, L.M3I_EMPTY_HINT, "warn")
    summary = " · ".join(f"<b>{p}</b> {n}" for p, n in by_period(rows).items())
    head = "".join(f"<th style='text-align:left;padding:3px 12px 3px 0;color:{TOKENS['muted']}'>{h}</th>"
                   for h in (L.M3I_SAMPLE, L.PP_PERIOD, L.M3I_CLASSES, "KB", L.M3I_UPDATED))
    body = "".join(
        "<tr>" + "".join(f"<td style='padding:2px 12px 2px 0'>{c}</td>" for c in (
            f"<code>{html.escape(r['sample'])}</code>", html.escape(r["period"]),
            html.escape(", ".join(f"{k}: {v}" for k, v in r["classes"].items())), r["size_kb"],
            html.escape(r["updated"]))) + "</tr>" for r in rows)
    return (note_html(f"{len(rows)} {L.M3I_FILES}", "") +
            f"<div style='font-size:12px;margin:4px 0 8px;color:{TOKENS['ink']}'>{summary}</div>"
            f"<div style='max-height:320px;overflow:auto'><table style='font-size:12px;color:{TOKENS['ink']}'>"
            f"<tr>{head}</tr>{body}</table></div>")


def show_sample_inventory(read_csv=True):
    """Show the inventory in the catalog theme and return the rows."""
    import ipywidgets as widgets
    from IPython.display import display
    from M_lang import L
    from M_post_ui import active_campaign, campaign_badge
    from M_theme import module_header_html, style_widget
    rows = sample_inventory(read_csv)
    root = widgets.VBox([
        style_widget(),
        widgets.HTML(module_header_html(L.M3I_TITLE, L.M3I_SUBTITLE, L.LABEL_PROJECT, campaign_badge(active_campaign()))),
        widgets.HTML(inventory_html(rows)),
    ])
    root.add_class("fc-root")
    display(root)
    return rows
