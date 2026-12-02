# Access to the Fire Catalog

Everyone runs the catalog in Google Colab with their **own Google account**. Nobody
receives a password or a key: access comes from membership in a **Google Group**, and
the group is what holds the permissions on Earth Engine and Cloud Storage. Adding or
removing a person is one action, in the group.

## How cell 0 authenticates today

1. Colab signs the person in (`auth.authenticate_user()`).
2. **Earth Engine** runs with the person's account, in the project typed in
   `GEE_PROJECT` (default `mapbiomas-fire-485203`).
3. **Cloud Storage** uses the catalog service account
   `mapbiomas-fire@mapbiomas.iam.gserviceaccount.com` through *impersonation*: the
   person's account asks Google for a short-lived token of the service account. No JSON
   key exists or is needed. If that fails, cell 0 falls back to the person's own account.

The group `mapbiomas-net-fire@googlegroups.com` is the one cell 0 names when access fails.

## Roles the group needs

| Where | Role | Why |
|---|---|---|
| Service account `mapbiomas-fire@mapbiomas.iam` | Service Account Token Creator (`roles/iam.serviceAccountTokenCreator`) | lets members use the service account for the bucket |
| Earth Engine project (e.g. `mapbiomas-fire-485203`) | Earth Engine Resource Writer (`roles/earthengine.writer`) | export mosaics, upload results, M7–M9 |
| same project | Service Usage Consumer (`roles/serviceusage.serviceUsageConsumer`) | allows Earth Engine calls billed to that project |
| Assets of other projects (country `gee_root`) | Earth Engine Resource Writer on those projects | read regions, write `LIBRARY_CLASSIFICATIONS` |

Optional, if one day the service account is retired: give the group
**Storage Object User** (`roles/storage.objectUser`) on the bucket. Cell 0 already falls
back to the person's account, so nothing changes in the notebooks.

## Commands (run by an admin, once)

```bash
GROUP=group:mapbiomas-net-fire@googlegroups.com
GEE_PROJECT=mapbiomas-fire-485203

gcloud iam service-accounts add-iam-policy-binding \
  mapbiomas-fire@mapbiomas.iam.gserviceaccount.com --project=mapbiomas \
  --member="$GROUP" --role=roles/iam.serviceAccountTokenCreator

gcloud projects add-iam-policy-binding "$GEE_PROJECT" --member="$GROUP" --role=roles/earthengine.writer
gcloud projects add-iam-policy-binding "$GEE_PROJECT" --member="$GROUP" --role=roles/serviceusage.serviceUsageConsumer

# optional: direct access to the bucket, without the service account
gcloud storage buckets add-iam-policy-binding gs://mapbiomas-fire --member="$GROUP" --role=roles/storage.objectUser
```

## One group per team

A team in another country or region gets its own group (for example
`fogo-honduras@googlegroups.com`) with the same roles on **its** Earth Engine project and on
its own bucket (or on a managed folder of the shared bucket, since plain prefixes cannot
carry permissions). Its campaign file (made in `90_nova_campanha`) points to that project.

## Checking

The campaign panel, right after cell 0 in notebooks 01 to 03, shows "Access ok" or names what is missing and the group to
join. Cell 0 prints `[CHECK]` lines for Earth Engine and GCS.
