"""Prepare the selected model bundle before a serverless deployment."""

from delivery_model import load_delivery_data
from model_registry import load_or_train


if __name__ == "__main__":
    bundle = load_or_train(load_delivery_data())
    print(
        "Model bundle ready: "
        f"{bundle['selected_model']} "
        f"(holdout MAE {bundle['metrics']['mae']:.2f} min)"
    )
