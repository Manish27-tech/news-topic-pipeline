.PHONY: install train test lint serve docker

install:
	python -m pip install -e ".[dev]"

train:
	python -m src.train --train-size 6000 --test-size 2000 --cv-folds 3

test:
	python -m pytest

lint:
	python -m ruff check src tests scripts

serve:
	uvicorn src.api:app --host 127.0.0.1 --port 8000

docker:
	docker compose up --build
