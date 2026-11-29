# mapbiomas.fire_catalog platform

Prototype of the web platform for the MapBiomas Fire catalog: sign in with Google, see
your campaigns and your teams' campaigns, follow each one through the Colab flow
(M0 to M9) and open the right notebook. Open `web/index.html` in a browser (no build).

**Status:** prototype. Campaigns, filters and notebook links are real (read from the
catalog package). Step states, runs and teams are examples until the API in
[`API.md`](API.md) exists.

## How this folder works

- **Always the latest.** This folder holds only the current platform. Released versions
  are git tags `platform-vX.Y.Z` with a GitHub release, not copies in subfolders.
- **No copied pipeline code.** The platform reads campaigns and runs steps through the
  `mapbiomas-fire-catalog` package (`network/catalog/development/version_XX` or PyPI).
  `tools/build_catalog_data.py` uses the package's own campaign loader.
- **One API, three clients.** Same pattern as MapBiomas Super Accounts: the web page, a
  Python client and a `fire-catalog` CLI all talk to one API, with the same run states
  (`PENDING`, `QUEUED`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELLED`).
- **Access from Google Groups.** Roles (viewer, operator, coordinator) come from groups
  per team. The platform reads groups; it does not create accounts.
- **Visual standard.** Same tokens and rules as the catalog notebooks (`M_theme.py`,
  `mapbiomas-ui` skill): light and dark themes, Portuguese, English and Spanish.

Super Accounts itself is **not** used for catalog exports yet: it cannot export to Google
Cloud Storage, which the catalog needs (decision of 2026-11-29).

## Folder structure

```
platform/
  README.md                  this file
  API.md                     API outline (resources, states, permissions)
  tools/build_catalog_data.py  builds web/catalog-data.js from the package
  web/index.html             prototype page (campaigns, runs, teams and access)
  web/catalog-data.js        generated; do not edit
  tests/                     check that the generated data is up to date
```

## How to run

```bash
python network/catalog/platform/tools/build_catalog_data.py          # regenerate data
python network/catalog/platform/tools/build_catalog_data.py --check  # CI check
python -m pytest network/catalog/platform/tests
```

Then open `network/catalog/platform/web/index.html`.

## How to add a campaign

Add the campaign file to the catalog package (`src/fire_catalog/campaigns/`) and run the
builder. The platform has no campaign list of its own.

## Data sources

- Campaign files and `COLAB_LINKS.csv` of the newest `development/version_XX`.
- Earth Engine and Google Cloud Storage access stays with each person's account; the
  prototype makes no network calls.
