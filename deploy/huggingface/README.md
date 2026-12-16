---
title: Mess Pred
emoji: 🍽️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

# University Mess Food Predictor

FastAPI service that recommends how much food a university mess should prepare and
estimates shortage risk. This Space runs the Docker image built, tested and published by
the GitHub Actions pipeline of the `mess_pred` repository (the `Dockerfile` here is
generated on every deploy and only contains `FROM <tested image>`).

- Meal planner: `/` for recommendations and batch risk checks
- Interactive API docs: `/docs`
- Health and model version: `/health`
