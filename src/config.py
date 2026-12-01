"""Project paths, dataset settings and topic labels."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

RANDOM_STATE = 42
DEFAULT_TRAIN_SAMPLE = 6_000
DEFAULT_TEST_SAMPLE = 2_000
DEFAULT_CV_FOLDS = 3
MAX_FEATURES = 30_000

NEWSGROUPS = (
    "alt.atheism",
    "comp.graphics",
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "comp.windows.x",
    "misc.forsale",
    "rec.autos",
    "rec.motorcycles",
    "rec.sport.baseball",
    "rec.sport.hockey",
    "sci.crypt",
    "sci.electronics",
    "sci.med",
    "sci.space",
    "soc.religion.christian",
    "talk.politics.guns",
    "talk.politics.mideast",
    "talk.politics.misc",
    "talk.religion.misc",
)

CLASS_NAMES = {index: name for index, name in enumerate(NEWSGROUPS)}
CLASS_LABELS = list(CLASS_NAMES)

TOPIC_GROUPS = {
    "alt.atheism": "Religion & belief",
    "comp.graphics": "Computing",
    "comp.os.ms-windows.misc": "Computing",
    "comp.sys.ibm.pc.hardware": "Computing",
    "comp.sys.mac.hardware": "Computing",
    "comp.windows.x": "Computing",
    "misc.forsale": "Marketplace",
    "rec.autos": "Recreation",
    "rec.motorcycles": "Recreation",
    "rec.sport.baseball": "Sports",
    "rec.sport.hockey": "Sports",
    "sci.crypt": "Science",
    "sci.electronics": "Science",
    "sci.med": "Science",
    "sci.space": "Science",
    "soc.religion.christian": "Religion & belief",
    "talk.politics.guns": "Politics",
    "talk.politics.mideast": "Politics",
    "talk.politics.misc": "Politics",
    "talk.religion.misc": "Religion & belief",
}

DEFAULT_DATA_HOME = Path(
    os.environ.get("NEWS_DATA_HOME", Path.home() / "scikit_learn_data" / "20news_home")
)
