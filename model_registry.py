"""Load or build the selected holdout-validated prediction bundle."""

import hashlib
from pathlib import Path

import joblib
import sklearn

from delivery_model import DATASET_PATH, compare_models


MODEL_PATH = Path(__file__).parent / "models" / "delivery_model.joblib"


def dataset_signature() -> str:
    return hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()


def load_or_train(data):
    signature = dataset_signature()
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        if (
            bundle["dataset_signature"] == signature
            and bundle["sklearn_version"] == sklearn.__version__
        ):
            return bundle

    model, comparison, importance, metrics = compare_models(data)
    bundle = {
        "dataset_signature": signature,
        "sklearn_version": sklearn.__version__,
        "selected_model": comparison.iloc[0]["model"],
        "model": model,
        "comparison": comparison,
        "importance": importance,
        "metrics": metrics,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    return bundle
