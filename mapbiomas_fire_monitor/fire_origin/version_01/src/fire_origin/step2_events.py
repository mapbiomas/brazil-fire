"""Step 2: ST-DBSCAN per month, event numbers inherited from the previous month, Lapsetime and R,
and the retroactive update (up to 6 previous months) of the events that continued."""
import gc
import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from . import gee
from .months import shift_month, ym

DTYPES = {
    "datahora": str, "DataHora": str, "system:time_start": np.int64, "latitude": np.float32, "longitude": np.float32,
    "satelite": "category", "pais": "category", "estado": "category", "municipio": str, "bioma": str,
    "CLUSTER_ID": np.int32, "CLUSTER_SIZE": np.int32, "Lapsetime": np.int32, "R_lapsetime": np.float32,
    "Anual_lapsetime": np.int32, "Anual_R_lapsetime": np.float32, "T": np.int8}


def read_csv(path, fs):
    """Read a CSV with fixed dtypes; repeated text becomes 'category' and numbers use the smallest type."""
    if not fs.exists(path):
        return pd.DataFrame()
    name = path.split("/")[-1]
    print(f"📥 Loading {name}...")
    df = pd.read_csv(path, dtype=DTYPES, low_memory=False)
    for col in df.columns:
        if col.lower() in ("datahora", "system:time_start"):
            continue
        if df[col].dtype == "object":
            if df[col].nunique() / len(df[col]) < 0.5:
                try:
                    df[col] = df[col].astype("category")
                except Exception:
                    pass
        elif pd.api.types.is_numeric_dtype(df[col]):
            kind = "integer" if pd.api.types.is_integer_dtype(df[col]) else "float" if pd.api.types.is_float_dtype(df[col]) else None
            if kind:
                try:
                    df[col] = pd.to_numeric(df[col], downcast=kind)
                except ValueError:
                    pass
    gc.collect()
    return df


def st_dbscan(df, eps_spatial, eps_temporal, min_samples, date_field):
    """DBSCAN on (lon, lat, time); time (days) is rescaled so that eps_temporal hours ≡ eps_spatial degrees."""
    coords = df[["Longitude", "Latitude"]].values
    dates = pd.to_datetime(df[date_field], errors="coerce") if df[date_field].dtype == "object" else df[date_field]
    days = ((dates - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400).fillna(0).values.reshape(-1, 1)
    scale = eps_spatial / (eps_temporal / 24.0) if eps_temporal / 24.0 > 0 else 1
    return DBSCAN(eps=eps_spatial, min_samples=min_samples, metric="euclidean", n_jobs=-1).fit_predict(np.hstack([coords, days * scale]))


def assign_event_ids(df, labels):
    """Events that contain hotspots of the previous month (T == -1) inherit that event number; new events get new numbers."""
    previous = df["T"].to_numpy() == -1
    has_id = "CLUSTER_ID" in df.columns
    max_prev = df.loc[df["T"] == -1, "CLUSTER_ID"].max() if has_id else 0
    next_id = (max_prev + 1) if pd.notna(max_prev) else 0
    mapping, old_ids = {}, None
    if has_id:
        old_ids = df["CLUSTER_ID"].to_numpy()
        sel = previous & (labels != -1)
        labs, first = np.unique(labels[sel], return_index=True)
        mapping = dict(zip(labs.tolist(), old_ids[sel][first].tolist()))
    current = ~previous & (labels != -1)
    labs, first = np.unique(labels[current], return_index=True)
    for lab in labs[np.argsort(first)].tolist():
        if lab not in mapping:
            mapping[lab] = next_id
            next_id += 1
    out = np.full(len(labels), -1, dtype="float64" if has_id else "int64")
    out[previous] = old_ids[previous] if has_id else labels[previous]
    out[current] = pd.Series(labels[current]).map(mapping).to_numpy()
    return out


def add_lapsetime(df):
    """Lapsetime (hours since the event's first hotspot) and R (Lapsetime / largest Lapsetime of the event)."""
    first = df.groupby("CLUSTER_ID")["DataHora"].transform("min")
    df["Lapsetime"] = ((df["DataHora"] - first).dt.total_seconds() / 3600).astype(int)
    longest = df.groupby("CLUSTER_ID")["Lapsetime"].transform("max")
    df["R_lapsetime"] = np.where(longest > 0, df["Lapsetime"] / longest, 0.0)
    return df


def _key(df):
    return df["Latitude"].astype(str) + "_" + df["Longitude"].astype(str) + "_" + df["DataHora"].astype(str)


def retroactive_update(cfg, fs, month, triggers, current, changed):
    """Recalculate Lapsetime/R of the events in `triggers` over up to 6 previous months; rewrite only files that changed."""
    parts = [current[np.isin(current["CLUSTER_ID"].values, triggers)]]
    year, mon = month
    for _ in range(6):
        year, mon = shift_month(year, mon, -1)
        path = f"{cfg.gcs_events}/events_{ym(year, mon)}.csv"
        if fs.exists(path):
            hist = read_csv(path, fs)
            if np.isin(hist["CLUSTER_ID"].values, triggers).any():
                parts.append(hist[np.isin(hist["CLUSTER_ID"].values, triggers)].copy())
            del hist
            gc.collect()
    if len(parts) < 2:
        return
    allrows = pd.concat(parts, ignore_index=True)
    del parts
    allrows["DataHora"] = pd.to_datetime(allrows["DataHora"], errors="coerce")
    first = allrows.groupby("CLUSTER_ID")["DataHora"].transform("min")
    allrows["Lapsetime"] = ((allrows["DataHora"] - first).dt.total_seconds() / 3600).astype(int)
    longest = allrows.groupby("CLUSTER_ID")["Lapsetime"].transform("max")
    allrows["R_lapsetime"] = np.where(longest > 0, allrows["Lapsetime"] / longest, 0.0)
    allrows["merge_key"] = _key(allrows)
    allrows["period"] = allrows["DataHora"].dt.to_period("M")
    for period, group in allrows.groupby("period"):
        path = f"{cfg.gcs_events}/events_{period.year}_{period.month:02d}.csv"
        if not fs.exists(path):
            continue
        target = read_csv(path, fs)
        target["DataHora"] = pd.to_datetime(target["DataHora"], errors="coerce")
        target["merge_key"] = _key(target)
        fresh = group[["merge_key", "Lapsetime", "R_lapsetime"]].drop_duplicates(subset=["merge_key"])
        merged = target.merge(fresh, on="merge_key", how="left", suffixes=("", "_new"))
        different = False
        if "Lapsetime_new" in merged.columns:
            new = merged["Lapsetime_new"].notna()
            different = bool((new & ((merged["Lapsetime_new"] != merged["Lapsetime"])
                                     | ((merged["R_lapsetime_new"] - merged["R_lapsetime"]).abs() > 1e-6))).any())
            merged["Lapsetime"] = merged["Lapsetime_new"].fillna(merged["Lapsetime"]).astype(int)
            merged["R_lapsetime"] = merged["R_lapsetime_new"].fillna(merged["R_lapsetime"])
            merged = merged.drop(columns=["Lapsetime_new", "R_lapsetime_new", "merge_key"])
        name = path.split("/")[-1]
        if different:
            merged.to_csv(path, index=False)
            changed.add((period.year, period.month))
            print(f"  ✓ {name} updated.")
        else:
            print(f"  = {name} unchanged (not rewritten).")
        del target, merged, fresh
        gc.collect()


def process_month(cfg, fs, year, month, changed):
    t_month = time.time()
    prev_year, prev_month = shift_month(year, month, -1)
    raw_path = f"{cfg.gcs_hotspots}/hotspots_{ym(year, month)}.csv"
    prev_path = f"{cfg.gcs_events}/events_{ym(prev_year, prev_month)}.csv"
    out_path = f"{cfg.gcs_events}/events_{ym(year, month)}.csv"
    if not fs.exists(raw_path):
        print(f"⚠️ Hotspots file not found: {raw_path}. Skipping month.")
        return
    hotspots = read_csv(raw_path, fs)
    hotspots["T"] = 0
    if "datahora" in hotspots.columns:
        hotspots["DataHora"] = pd.to_datetime(hotspots["datahora"], errors="coerce")
    elif "DataHora" in hotspots.columns:
        hotspots["DataHora"] = pd.to_datetime(hotspots["DataHora"], errors="coerce")
    elif "system:time_start" in hotspots.columns:
        hotspots["DataHora"] = pd.to_datetime(hotspots["system:time_start"], unit="ms")
    if "latitude" in hotspots.columns and "longitude" in hotspots.columns:
        hotspots = hotspots.rename(columns={"latitude": "Latitude", "longitude": "Longitude"})
    if fs.exists(prev_path):
        previous = read_csv(prev_path, fs)
        previous["T"] = -1
        previous["DataHora"] = pd.to_datetime(previous["DataHora"], errors="coerce")
        print(f"📂 Previous month loaded ({len(previous)} rows to continue events).")
    else:
        previous = pd.DataFrame()
        print("ℹ️ Previous month not found: starting a new cycle.")
    df = pd.concat([hotspots, previous], ignore_index=True).dropna(subset=["Latitude", "Longitude", "DataHora"]).reset_index(drop=True)
    del hotspots, previous
    gc.collect()
    if len(df) == 0:
        print(f"⚠️ No valid hotspots in {year}-{month:02d}.")
        return

    t0 = time.time()
    print(f"🧮 ST-DBSCAN on {len(df):,} hotspots...")
    labels = np.asarray(st_dbscan(df, cfg.eps_spatial, cfg.eps_temporal, cfg.min_samples, cfg.date_field))
    print(f"   ✓ {len(np.unique(labels[labels != -1])):,} clusters ({time.time() - t0:.0f} s)")
    df["CLUSTER_ID"] = assign_event_ids(df, labels)
    df = df[df["CLUSTER_ID"] >= 0].reset_index(drop=True)
    del labels
    gc.collect()

    current = df[df["T"] != -1].copy().drop(columns=["T"])
    current = add_lapsetime(current)
    current["ano_ref"] = current["DataHora"].dt.year
    hours_in_year = current["ano_ref"].apply(lambda y: (366 if ((y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)) else 365) * 24)
    year_start = pd.to_datetime(current["ano_ref"].astype(str) + "-01-01 00:00:00")
    current["Anual_lapsetime"] = ((current["DataHora"] - year_start).dt.total_seconds() / 3600).astype(int)
    current["Anual_R_lapsetime"] = current["Anual_lapsetime"] / hours_in_year
    current["system:time_start"] = current["DataHora"].astype("int64") // 10**6
    export = current.drop(columns=["geometry", "ano_ref"], errors="ignore")
    export.to_csv(out_path, index=False)
    changed.add((year, month))
    print(f"{gee.GREEN}🚀 {ym(year, month)} saved ({(time.time() - t_month) / 60:.1f} min){gee.RESET}")

    # events that came from the previous month AND continued in this one
    previous_ids = df.loc[df["T"] == -1, "CLUSTER_ID"].unique()
    triggers = np.intersect1d(previous_ids, export["CLUSTER_ID"].unique())
    del df, current
    gc.collect()
    if len(triggers) > 0:
        print(f"🔄 Retroactive update ({len(triggers):,} events)...")
        gee.progress(f"{year}-{month:02d} · atualizando meses anteriores")
        retroactive_update(cfg, fs, (year, month), triggers, export, changed)


def run(cfg):
    fs, changed = gee.gcs(), set()
    for i, (year, month) in enumerate(cfg.months(), 1):
        gee.progress(f"{year}-{month:02d} · agrupando focos em eventos", i, len(cfg.months()))
        print(f"\n{'=' * 60}\n📌 ST-DBSCAN {year}-{month:02d}\n{'=' * 60}")
        process_month(cfg, fs, year, month, changed)
    gee.write_changed_months(cfg, changed)
    print(f"\n📝 Months written or changed: {', '.join(ym(*m) for m in sorted(changed)) or 'none'}")
    print(f"{gee.GREEN}✅ Step 2 done.{gee.RESET}")
    return changed
