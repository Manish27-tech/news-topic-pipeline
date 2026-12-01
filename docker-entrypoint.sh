#!/bin/sh
set -eu

if [ ! -f artifacts/model.joblib ]; then
  echo "No model artifact found; training a compact demo model."
  python -m src.train --train-size 4000 --test-size 1500 --cv-folds 2 --no-terms
fi

exec uvicorn src.api:app --host 0.0.0.0 --port 8000
