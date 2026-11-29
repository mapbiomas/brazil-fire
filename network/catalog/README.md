# MapBiomas Fire Catalog

Classification catalog for the MapBiomas Fire network. It evolves from the
Peru monitor pipeline (`peru-fire/mapbiomas_fire_monitor/version_01`) and
makes **campaign** and **target** first-class concepts.

- **Campaign** = where the data comes from (country + source + sensor + periodicity).
- **Target** = what is predicted (`burned_area` today; other profiles later).

The catalog never redefines the export layout. Each campaign declares its own
`gcs_root`/`gee_root`, and every path is derived from it, so the addresses used
by the export/vectorization pipeline stay exactly the same.

## Versions

| Version | Contents | Status |
|---|---|---|
| `development/version_00` | Collection 1 legacy (moved from `network/version_01`) | Kept for compatibility; removal planned |
| `development/version_01` | Collection 2 active (moved from `network/version_02`) | Kept for compatibility; removal planned |
| `development/version_02` | Peru monitor pipeline (M0–M9, from `peru-fire/mapbiomas_fire_monitor/version_01`) | Reference copy + service-account auth |
| `development/version_03` | campaign/target catalog (previous production source) | Stable reference; frozen |
| `development/version_04` | `version_03` + country-wide M1 mask, M2 updates/disk safeguards, region-restricted M5, legacy M4 network (7-14-7-14-7, no dropout, 7000 iterations); burned rule unchanged | Active development + source for production |
| `development/version_05` | `version_04` packaged as `mapbiomas-fire-catalog` (PyPI), cell 0 as a Colab form, generated notebooks, earthy interface theme; pipeline unchanged | In development (not yet promoted) |
| `development/version_06` | `version_05` plus the full-Colab plan: M7 filters, M8 statistics and M9 promotion as Python modules driven by the campaign file (see `PLANO_FULL_COLAB.md`) | In development |
| `platform` | Web platform prototype: campaigns per team, the Colab flow M0-M9, runs and access from Google Groups; reads the package, copies no code (see `platform/README.md`) | Prototype |
| `production/` | copy of `development/version_04` | Shipped release |

> `version_04` is the source for production (promoted 2026-11-16). `version_05`
> is in development: the same pipeline as an installable package, where
> production becomes a stable PyPI version instead of a copied folder (see
> `development/version_05/README.md`). `version_03` is kept as the previous
> stable reference.

## Layout

```
network/catalog/
├── .agents/          # internal worktree, gitignored
├── development/
│   ├── version_00/   # Collection 1 (legacy)
│   ├── version_01/   # Collection 2 (active)
│   ├── version_03/   # campaign/target catalog (previous stable reference)
│   ├── version_04/   # campaign/target catalog (source for production)
│   ├── version_05/   # version_04 as the mapbiomas-fire-catalog package (in development)
│   └── version_06/   # full-Colab plan: M7-M9 in Python (in development)
│       ├── campaigns/  # one JSON per campaign + index.json
│       ├── targets/    # one JSON per target (only burned_area enabled)
│       ├── src/core/   # M_campaigns.py, M_targets.py, M_catalog.py + pipeline
│       ├── notebooks/  # one thin notebook per country/campaign
│       └── COLAB_LINKS.csv|txt
├── platform/         # web platform prototype (always latest; releases are tags platform-vX.Y.Z)
└── production/       # copy of version_04 (shipped release)
    ├── campaigns/
    ├── targets/
    ├── src/core/
    ├── notebooks/
    ├── COLAB_LINKS.csv|txt
    └── PRODUCTION.md
```

`.agents/` is our development workspace and is not shipped. `version_04` is the
**active development copy**; `production/` is the shipped copy of `version_04`.

## Campaigns (7 countries)

| Country | Monitor (S2 monthly) | Annual (Landsat) |
|---|---|---|
| Brazil | `brazil.monitor_01` | `brazil.collection_06` |
| Bolivia | `bolivia.monitor_01` | `bolivia.collection_02` |
| Colombia | `colombia.monitor_01` | `colombia.collection_02` |
| Chile | `chile.monitor_01` | `chile.collection_02` |
| Ecuador | `ecuador.monitor_01` | `ecuador.collection_02` |
| Paraguay | `paraguay.monitor_01` | `paraguay.collection_03` |
| Venezuela | `venezuela.monitor_01` | `venezuela.collection_02` |
| Peru | `peru.monitor_01` | `peru.collection_03` |

Annual campaigns use **Collection 02**, except Brazil (**Collection 06**) and
Paraguay and Peru (**Collection 03**).

## Usage

The notebooks configure the pipeline explicitly:

```python
from M0_auth_config import set_global_opts, authenticate

COUNTRY_SELECTED = "brazil"
CAMPAIGN_SELECTED = "MONITOR_01"

set_global_opts(
    country=COUNTRY_SELECTED,
    campaign=CAMPAIGN_SELECTED,
    sensor="sentinel2",
    periodicity="monthly",
    mosaic_methods=["minnbr", "minnbr_buffer"],
    personal_task_flag="MONITOR",
    language="en",
    gcs_bucket="mapbiomas-fire",
    gcs_library_images_prefix=f"sudamerica/{COUNTRY_SELECTED}/CATALOG_01",
    gcs_campaigns_prefix=f"sudamerica/{COUNTRY_SELECTED}/CATALOG_01",
    gee_project=f"mapbiomas-{COUNTRY_SELECTED}",
    gee_library_images_prefix=f"projects/mapbiomas-{COUNTRY_SELECTED}/assets/FIRE/CATALOG_01",
    gee_campaigns_prefix=f"projects/mapbiomas-{COUNTRY_SELECTED}/assets/FIRE/CATALOG_01",
    asset_regions=f"projects/mapbiomas-{COUNTRY_SELECTED}/assets/FIRE/CATALOG_01/{CAMPAIGN_SELECTED}/AUXILIARY/regiones_fuego_{COUNTRY_SELECTED}_v1",
)
authenticate()
```

`set_campaign("brazil.monitor_01", target_id="burned_area")` remains available as
an optional helper for scripts and catalog tooling.

Campaigns are declared in `campaigns/*.json` and targets in `targets/*.json`.
The catalog covers eight countries; annual campaigns use **Collection 02**,
except Brazil (**Collection 06**) and Paraguay and Peru (**Collection 03**).


Development notebooks are under `development/version_04/notebooks/`. The public
entry points are under `production/notebooks/`.

## Colab links

- Production (shared with users):
  [`production/COLAB_LINKS.csv`](./production/COLAB_LINKS.csv) and
  [`production/COLAB_LINKS.txt`](./production/COLAB_LINKS.txt).
- Development (internal tests):
  `development/version_04/COLAB_LINKS.csv`.

## Adding a campaign or target

- New campaign: add `development/version_04/campaigns/{country}.{campaign}.json`
  and, if desired, a notebook. No pipeline code changes.
- New target: add `development/version_04/targets/{id}.json`. Only
  `task: "binary"` is implemented today; other tasks fail loudly until the
  profile is built.

## Release flow

1. Edit `development/version_04`.
2. Copy the `version_04` contents to `production/` (drop `REFERENCE.md`, keep
   `PRODUCTION.md`) and rewrite `development/version_04` paths to `production`.
3. Regenerate the production `COLAB_LINKS.csv`/`.txt`.
4. M3 toolkit: the catalog ships the v10 snapshot
   (`5-Monitor-Fuego/M3/dev/M3_Toolkit_Monitor_Fuego_v10`). Copy it to
   `development/version_04/src/core/M3_toolkit.js` and promote it with the rest;
   `production` keeps an identical copy. The GEE link points to
   `5-MapBiomas-Fuego/M3/M3_Toolkit_MapBiomas_Fuego` (current production) as the
   live reference.

## Deprecation plan

`version_00` and `version_01` are kept only so existing scripts, notebooks and
links continue to work. They will be removed after a public notice. New work
must go to `version_04`. `version_02` is the Peru monitor pipeline
(`peru-fire/mapbiomas_fire_monitor/version_01`) kept as a reference copy.

## Provenance

`development/version_04/REFERENCE.md` records the source version/commit. The
original Peru baseline is `peru-fire/mapbiomas_fire_monitor/version_01` at
`58897ca`, preserved in the peru-fire repository and in git history.

## Validation

See [`VALIDATION.md`](./VALIDATION.md) for the validated entry points and the
offline check command:

```bash
python -m unittest discover -s network/catalog/tests -v
```
