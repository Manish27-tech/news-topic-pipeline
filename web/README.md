# Browser demo

The FastAPI service serves this folder at `/`. The page loads a few examples
from `GET /api/examples`, reads model metrics from `GET /api/model`, and sends
the message to `POST /api/predict`.

The result panel shows the top four topic probabilities, the broad topic group
and the confidence of the winning class.
