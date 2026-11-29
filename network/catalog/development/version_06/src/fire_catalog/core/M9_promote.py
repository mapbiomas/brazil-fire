"""M9 promotion from Colab: copy one filtered image per period to PRE_PUBLIC.

Same rules as ``src/gee/M9_00_promote_ui.js``:

- candidates are the images in ``FILTERED/{proposal}/ftNN/{period}``;
- promoting copies the chosen (proposal, stage) image of a period to
  ``LIBRARY_CLASSIFICATIONS/PRE_PUBLIC/{campaign lower case}/{period}`` with ``copyAsset``
  and writes where it came from (``source_proposal``, ``source_stage``, ...) on the copy;
- one image per period: a period already promoted is skipped until it is unpromoted;
- unpromoting deletes the copy (the filtered image stays where it was);
- ``PRE_PUBLIC`` is created only when promoting, never on load.

Nothing here runs on import or on load; every write is an explicit call.
"""
import datetime

try:
    import ee
except ImportError:
    ee = None

from M7_filters import filtered_root, is_yearly
from M8_stats import discover, proposals

ORIGIN_KEYS = ("source_proposal", "source_stage", "source_country", "source_campaign",
               "source_periodicity", "source_period", "promoted_date")


def classifications_root(campaign):
    return f"{campaign.gee_root}/{campaign.campaign}/LIBRARY_CLASSIFICATIONS"


def pre_public_dir(campaign):
    return f"{classifications_root(campaign)}/PRE_PUBLIC/{campaign.campaign.lower()}"


def _info(path):
    try:
        return ee.data.getAsset(path)
    except Exception:
        return None


def candidates(campaign):
    """{period: [(proposal, stage), ...]} for every proposal in FILTERED/."""
    grid = {}
    for proposal in proposals(campaign):
        for period, stages in discover(campaign, proposal).items():
            grid.setdefault(period, []).extend((proposal, stage) for stage in stages)
    return dict(sorted(grid.items()))


def promoted(campaign):
    """{period: {proposal, stage, ...origin}} read from the copies in PRE_PUBLIC."""
    try:
        listing = ee.data.listAssets({"parent": pre_public_dir(campaign)}).get("assets", [])
    except Exception:
        return {}
    out = {}
    for asset in listing:
        path = asset.get("id") or asset.get("name", "")
        info = _info(path) or {}
        props = info.get("properties") or {}
        out[path.split("/")[-1]] = {"proposal": props.get("source_proposal"), "stage": props.get("source_stage"),
                                    **{k: props.get(k) for k in ORIGIN_KEYS}}
    return out


def sync_warnings(campaign, grid=None, done=None):
    """Periods promoted without origin, or whose origin no longer exists among the candidates."""
    grid = candidates(campaign) if grid is None else grid
    done = promoted(campaign) if done is None else done
    return sorted(p for p, o in done.items()
                  if not o.get("proposal") or (o.get("proposal"), o.get("stage")) not in grid.get(p, []))


def ensure_structure(campaign):
    """Create PRE_PUBLIC (FOLDER) and PRE_PUBLIC/{campaign} (IMAGE_COLLECTION) when missing.

    A legacy PRE_PUBLIC created as IMAGE_COLLECTION is recreated as FOLDER only when empty.
    """
    base = f"{classifications_root(campaign)}/PRE_PUBLIC"
    info = _info(base)
    if info is None:
        ee.data.createAsset({"type": "FOLDER"}, base)
    elif str(info.get("type", "")).lower() != "folder":
        if ee.data.listAssets({"parent": base}).get("assets"):
            raise RuntimeError(f"{base} is {info.get('type')} and has assets; restructure it as FOLDER by hand.")
        ee.data.deleteAsset(base)
        ee.data.createAsset({"type": "FOLDER"}, base)
    if _info(pre_public_dir(campaign)) is None:
        ee.data.createAsset({"type": "IMAGE_COLLECTION"}, pre_public_dir(campaign))


def origin_properties(campaign, proposal, stage, period, today=None):
    return {
        "source_proposal": proposal, "source_stage": stage, "source_country": campaign.country,
        "source_campaign": campaign.campaign, "source_periodicity": "annual" if is_yearly(period) else "monthly",
        "source_period": period, "promoted_date": (today or datetime.date.today()).isoformat(),
    }


def promote(campaign, selections, today=None):
    """Promote [(proposal, stage, period), ...]. Returns {period: 'promoted' | 'exists'}."""
    ensure_structure(campaign)
    result = {}
    for proposal, stage, period in selections:
        src = f"{filtered_root(campaign)}/{proposal}/{stage}/{period}"
        dest = f"{pre_public_dir(campaign)}/{period}"
        if _info(dest) is not None or period in result:
            result.setdefault(period, "exists")
            continue
        ee.data.copyAsset(src, dest)
        ee.data.updateAsset(dest, {"properties": origin_properties(campaign, proposal, stage, period, today)},
                            ["properties"])
        result[period] = "promoted"
    return result


def unpromote(campaign, periods):
    """Delete the PRE_PUBLIC copies of these periods. Returns the periods removed."""
    removed = []
    for period in periods:
        dest = f"{pre_public_dir(campaign)}/{period}"
        if _info(dest) is not None:
            ee.data.deleteAsset(dest)
            removed.append(period)
    return removed
