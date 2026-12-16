# Containerization and CI/CD

## Containerization workflow

```mermaid
flowchart LR
    A[requirements.txt] --> B[builder stage<br/>venv + dependencies]
    C[code + datasets] --> D[trainer stage<br/>Prefect flow trains model]
    B --> D
    B --> E[runtime stage<br/>python:3.12-slim, non-root]
    D -->|artifacts/| E
    UI[frontend/] --> E
    E --> F[uvicorn main:app :8000<br/>HEALTHCHECK /health]
```

- **Multi-stage build**: the runtime inherits the slim builder environment, sharing its dependency layer. The pip cache stays outside the image. The trainer contributes only the model artifacts.
- **Layer caching**: `requirements.txt` is copied before the source, so code edits do not reinstall dependencies.
- **Self-contained image**: the `trainer` stage runs `flows/training_flow.py`, so the image ships with a freshly trained, versioned model (`artifacts/` is git-ignored).
- **Security**: runs as non-root user `app` (uid 10001).
- **`.dockerignore`** keeps `.git`, tests, venvs and local artifacts out of the build context.

```bash
docker build -t mess-predictor .
docker run -p 8000:8000 mess-predictor        # http://localhost:8000/
```

### Docker Compose (API + Prefect + database)

```bash
docker compose up --build                     # api :8000, Prefect UI :4200, Postgres
docker compose run --rm trainer               # run the Prefect training flow in a container
docker compose restart api                    # load the newly trained model
```

| Service | Image | Purpose |
| --- | --- | --- |
| `postgres` | postgres:16-alpine | Prefect metadata database |
| `prefect-server` | prefecthq/prefect:2-python3.12 | Prefect API + UI |
| `api` | built from `Dockerfile` | FastAPI prediction service |
| `scheduler` | built from `Dockerfile` | Prefect 2 deployment served without a worker: weekly retraining plus run-from-UI |
| `trainer` (profile `train`) | built from `Dockerfile` | Runs the Prefect flow, writes to the shared `artifacts` volume |

## CI/CD pipeline (`.github/workflows/ci-cd.yml`)

```mermaid
flowchart LR
    P[push / PR / weekly schedule / manual] --> L[lint<br/>ruff + compile]
    P --> T[test<br/>pytest]
    L --> M[model-quality<br/>generate data, validate,<br/>Prefect training, drift + metric gate]
    T --> D[docker<br/>build, smoke test, push to GHCR]
    M --> D
    D --> R[deploy<br/>Space push + Discord notice]
```

| Requirement | Where |
| --- | --- |
| Code checks | `lint` job (ruff, compileall) |
| Unit tests and ML tests | `test` job (pytest) |
| Data validation | `model-quality`: schema checks in the flow + `scripts/ci_quality_gate.py` |
| Model training trigger | `model-quality` runs the Prefect flow on every push, weekly (cron) and on manual dispatch |
| Drift / metric gating (DeepChecks equivalent) | Evidently report + drift flags + R2/MAE/F1 thresholds; failure blocks image build and deploy |
| Container image build | Buildx caches layers. The smoke test loads the planner, CSS, JavaScript, metadata and health, then calls both prediction routes before publication. |
| Deployment | `deploy` job (main only, `production` environment): pushes the exact tested image to a live Hugging Face Space, then verifies the live `/health` reports the new model version; see [deployment.md](deployment.md) |

Repository settings: secret `HF_TOKEN` and variables `HF_SPACE`, `DEPLOY_URL` (live deployment), optional secret `DISCORD_WEBHOOK_URL` (deploy notice).
