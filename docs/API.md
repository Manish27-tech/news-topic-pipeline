# API

## GET /api/health

Returns service status, version and whether the model artifact is loaded.

## GET /api/classes

Returns all twenty labels with their broad topic group.

## GET /api/examples

Returns three example messages for the browser demo.

## GET /api/model

Returns the winning model, training metadata, class names and holdout metrics.

## POST /api/predict

```json
{
  "text": "NASA launched a new space telescope to study distant galaxies.",
  "top_k": 3
}
```

Response:

```json
{
  "label": 14,
  "label_name": "sci.space",
  "topic_group": "Science",
  "confidence": 0.42,
  "top_k": [
    {"label": 14, "label_name": "sci.space", "topic_group": "Science", "probability": 0.42}
  ]
}
```

## POST /api/predict/batch

```json
{
  "texts": ["A post about a spacecraft", "A post about a hockey game"],
  "top_k": 3
}
```

The batch endpoint accepts 1–50 texts. Empty strings are rejected with 422.
