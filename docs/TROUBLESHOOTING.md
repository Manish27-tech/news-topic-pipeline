# Troubleshooting

## API says the model is not trained

```bash
python -m src.train --train-size 6000 --test-size 2000 --cv-folds 3
```

## The dataset is not found

The loader first checks `NEWS_DATA_HOME` and `~/scikit_learn_data/20news_home`.
If neither contains `20news-bydate-train`, scikit-learn downloads the dataset.
Set `NEWS_DATA_HOME` to an existing cache to avoid a download.

## Training is too slow

```bash
python -m src.train --train-size 2000 --test-size 1000 --cv-folds 2 --no-terms
```

## Port 8000 already in use

```bash
uvicorn src.api:app --port 8010
```

## Browser shows "backend unavailable"

Open the app through the FastAPI server at `http://127.0.0.1:8000`, not by
opening `web/index.html` directly.
