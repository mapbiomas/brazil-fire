# API outline

Draft for discussion. Nothing here is implemented yet. The shape follows MapBiomas Super
Accounts (one API behind the web page, a Python client and a CLI), so people who know
one queue can read the other.

## Resources

| Resource | Meaning | Comes from |
|---|---|---|
| `campaign` | one country × product (`peru.monitor_01`) | campaign files of the package |
| `team` | people who work on campaigns together | Google Group per team |
| `step` | M0 … M9 of the Colab flow | fixed list in the package |
| `run` | a batch of tasks of one step for one campaign (e.g. M7 ft01 for 2025_06–2025_09) | created by a person or a schedule |
| `task` | one Earth Engine or Colab job inside a run | Earth Engine task id, or a Colab worker |
| `model` | a trained classifier (M4) or an external predictor | GCS `LIBRARY_MODELS/` |
| `proposal` | a set of filtered images (FILTERED/{proposal}/ftNN) | M7 |

## Endpoints (first cut)

```
GET  /campaigns                       ?team=&source=&status=
GET  /campaigns/{id}                  campaign + filters + step states
GET  /campaigns/{id}/runs             ?state=&step=
POST /campaigns/{id}/runs             {step, params, dry_run}
GET  /runs/{id}                       run + tasks
POST /runs/{id}/cancel
GET  /models                          ?campaign=
POST /campaigns/{id}/region-models    {proposal, choice: {region: model}}   (M7 ft00)
POST /campaigns/{id}/promote          {selections: [[proposal, stage, period]]} (M9)
GET  /me                              person + teams + roles
```

`dry_run: true` returns the plan (what would run, what is skipped) without starting
anything, the same as the "Only show the plan" box in the notebooks.

## States

`PENDING` → `QUEUED` → `RUNNING` → `SUCCEEDED` | `FAILED` | `CANCELLED`. A step's state is
the state of its latest run. Labels in pt/en/es come from the same strings as the
notebooks.

## Permissions

| Role | Group pattern | Can |
|---|---|---|
| viewer | `{team}-viewers` | read campaigns, runs and statistics |
| operator | `{team}-operators` | start and cancel runs |
| coordinator | `{team}-coordinators` | choose models per region, promote (M9), manage the campaign |

Group names are a proposal; the real groups are set with the MapBiomas admins.

## Invites and sign-in

1. A coordinator enters an e-mail, a team and a role. The API stores an `invite`
   (`PENDING`, expires in 7 days, single-use token) and sends a link by e-mail.
2. The person opens the link and signs in with Google (Firebase Auth / Identity
   Platform). Everyone already needs a Google account for Earth Engine and Colab, so
   Google sign-in is the default; e-mail and password stays possible as an exception.
3. Accepting the invite creates a `membership` (person, team, role) and adds the person
   to the team's Google Group. The group is what grants the bucket and the Earth Engine
   assets, so nobody shares folders one by one. Adding members to a group through the API
   needs a Workspace admin grant for the platform's service account.
4. Removing a membership removes the person from the group.

```
POST /teams/{team}/invites      {email, role}            (coordinator)
GET  /teams/{team}/invites      ?state=PENDING
POST /invites/{token}/accept    (signed-in person)
DELETE /teams/{team}/members/{email}
```

## Where a run runs (workers)

The platform is the control panel; processing happens in a pluggable worker. The package
is the same in every worker, so a step does not change when the worker changes.

| Worker | Who pays | Starts by | Good for |
|---|---|---|---|
| `colab_personal` | the person's free Colab quota | the person, with "Open in Colab"; cell 0 asks `/me/runs` for its pending run | tests, small teams, steps someone watches |
| `colab_enterprise` | the MapBiomas Fire Cloud project | the API (Vertex AI notebook execution job), on demand or on a schedule | scheduled runs, nobody babysitting |
| `cloud_run_job` | the Cloud project | the API, container image of the package | stable monthly routine (M2, M5, M6) |
| `earth_engine` | Earth Engine project quota | the API or any worker | M1, M7-M9 exports (already server side) |

```
POST /campaigns/{id}/runs   {step, params, worker, dry_run}
GET  /me/runs               ?worker=colab_personal&state=QUEUED   (what cell 0 picks up)
POST /runs/{id}/progress    {done, total, state, log}             (sent by the worker)
```

Free Colab limits: runtimes stop after some hours or when idle, and GPUs are not
guaranteed, so `colab_personal` runs must be resumable (the pipeline already skips what
exists in GCS). Paid workers need a billing owner on the project and a cost estimate
from a typical month of M5 before they are turned on.

## Clients

- **Python:** `from fire_catalog.platform import Client` (planned), used by the notebooks
  when the API exists, so a run started in Colab shows up on the page.
- **CLI:** `fire-catalog <verb> [--campaign ID] [--state STATE] [--limit N]`; exit code 0
  success, 1 API error, 2 usage or login.

## Open questions

- Where the API runs (Cloud Run in the MapBiomas Fire project is the simplest option).
- Whether runs call Earth Engine with a service account or with the person's credentials.
- When Super Accounts gains GCS exports, whether catalog runs go through its queue.
