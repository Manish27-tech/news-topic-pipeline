# Deployment

## Local

```bash
python -m pip install -e ".[dev]"
python -m src.train --train-size 6000 --test-size 2000 --cv-folds 3
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker compose up --build
```

The entrypoint trains a compact model if `artifacts/model.joblib` is missing,
then starts Uvicorn. Mount the artifacts volume to keep the trained model across
container restarts.

## Production notes

- Train once and mount the artifact instead of training during startup.
- Put the service behind TLS and an authenticated reverse proxy.
- Set request size and rate limits.
- Monitor input drift, confidence distributions and prediction volume.
- Retrain when vocabulary or topic prevalence changes.
