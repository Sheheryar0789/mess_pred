# Live deployment (Render) and Prefect scheduling

## How a push reaches the live URL

```mermaid
flowchart LR
    A[git push to main] --> B[CI: lint, tests,<br/>Prefect training + quality gate]
    B --> C[Docker: build once,<br/>smoke test, push tested image to GHCR]
    C --> D[Deploy job: POST Render deploy hook<br/>with imgURL = exact sha tag]
    D --> E[Render pulls and starts the image]
    E --> F[Deploy job polls live /health until<br/>artifact_version equals the built image]
```

The deploy job fails if the public URL does not report the model version that was built and tested in the same run.

## One-time setup (about 15 minutes)

1. **Push the pipeline once.** Let the workflow finish so the image exists at `ghcr.io/sheheryar0789/mess-pred`. The deploy job will print a warning and skip, which is expected until step 5.
2. **Make the image public.** GitHub profile, Packages, `mess-pred`, Package settings, Change visibility, Public. (Render's free plan pulls without credentials.)
3. **Create the Render service.** Render dashboard, New, Blueprint, choose this repository, Apply. It reads `render.yaml` (free web service, `/health` check, port 8000). Wait for the first deploy to go live and note its URL, for example `https://mess-pred.onrender.com`.
4. **Copy the deploy hook.** Render service, Settings, Deploy Hook.
5. **Add GitHub settings.** Repository Settings, Secrets and variables, Actions:
   - Secret `DEPLOY_HOOK_URL` = the hook URL from step 4.
   - Variable `DEPLOY_URL` = the public URL from step 3 (no trailing path).
6. **Run the pipeline again** (Actions, latest run, Re-run all jobs, or push a commit). The deploy job now triggers Render and verifies the live version.

Free Render services sleep after about 15 minutes without traffic, so the first request afterwards can take a minute. The verification step waits up to 15 minutes.

## Prefect 2 deployment (no worker)

`flows/serve.py` calls `training_flow.serve(...)`, which registers the deployment `mess-model-training-weekly` on the Prefect server and keeps a process running that executes the runs. There is no work pool and no worker. In Docker Compose it is the `scheduler` service.

| Trigger | How |
| --- | --- |
| Git push / pull request / manual | GitHub Actions `model-quality` job |
| Weekly (Mondays 03:00 UTC, change with `TRAINING_CRON`) | Prefect schedule in the `scheduler` service; GitHub Actions also retrains weekly |
| On demand | Prefect UI (http://localhost:4200): Deployments, `mess-model-training-weekly`, Run, Quick run |

```bash
docker compose up --build        # starts postgres, prefect-server, api, scheduler
docker compose restart api       # load the newly trained model after a run
```
