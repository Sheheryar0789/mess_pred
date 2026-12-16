# Live deployment (Hugging Face Space) and Prefect scheduling

## How a push reaches the live URL

The Space serves MessPlan at its root URL. The dashboard calls the API on the same origin, so the same image works locally and on the Space. After deployment, open the Space, check **Model details** against `/health` and try both prediction modes.

```mermaid
flowchart LR
    A[git push to main] --> B[CI: lint, tests,<br/>Prefect training + quality gate]
    B --> C[Docker: build once,<br/>smoke test, push tested image to GHCR]
    C --> D[Deploy job: push Dockerfile<br/>FROM exact sha tag to the Space]
    D --> E[Hugging Face rebuilds and restarts the Space]
    E --> F[Deploy job polls live /health until<br/>artifact_version equals the built image]
```

The deploy job fails if the public URL does not report the model version that was built and tested in the same run. No credit card is needed: Hugging Face Spaces are free.

## One-time setup (about 15 minutes)

1. **Push the pipeline once** and let it finish, so the image exists at `ghcr.io/<owner>/mess-pred`. The deploy job prints a warning and skips until step 6, which is expected.
2. **Make the image public.** GitHub profile, Packages, `mess-pred`, Package settings, Change visibility, Public. (Hugging Face pulls it without credentials. If you are a collaborator, the repo owner must do this.)
3. **Create the Space.** On huggingface.co: New, Space. Name it `mess-pred`, choose the **Docker** SDK and the **Blank** template, set visibility **Public**, and create it. Your Space id is `your-username/mess-pred`.
4. **Create an access token.** Hugging Face, Settings, Access Tokens, New token, type **Write** (or a fine-grained token with write access to that Space). Copy it once.
5. **Find the public URL.** Open the Space, click the menu (three dots), **Embed this Space**, and copy the **Direct URL**. It looks like `https://your-username-mess-pred.hf.space`.
6. **Add GitHub settings.** Repository Settings, Secrets and variables, Actions (the repo owner, or an admin):
   - Secret `HF_TOKEN` = the token from step 4.
   - Variable `HF_SPACE` = `your-username/mess-pred`.
   - Variable `DEPLOY_URL` = the Direct URL from step 5 (no trailing path).
7. **Run the pipeline again** (Actions, latest run, Re-run all jobs, or push a commit). The deploy job pushes to the Space and verifies the live version.

Free Spaces sleep after a period without traffic and wake on the next request, so the first request afterwards can take a minute. The verification step waits up to 15 minutes. If a build fails, open the Space's **Logs** tab.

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
