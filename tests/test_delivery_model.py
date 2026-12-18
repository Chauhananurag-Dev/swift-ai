import unittest
import tomllib
from pathlib import Path

from delivery_model import (
    FEATURES,
    TARGET,
    load_delivery_data,
    train_evaluate_model,
)


class DeliveryModelTests(unittest.TestCase):
    def test_vercel_and_pip_dependency_manifests_match(self):
        project_root = Path(__file__).parents[1]
        pyproject = tomllib.loads(
            (project_root / "pyproject.toml").read_text(encoding="utf-8")
        )
        project_dependencies = set(pyproject["project"]["dependencies"])
        requirements = {
            line.strip()
            for line in (project_root / "requirements.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        }

        self.assertEqual(project_dependencies, requirements)

    def test_loads_supplied_dataset_and_excludes_incomplete_predictors(self):
        data = load_delivery_data()

        self.assertEqual(len(data), 883)
        self.assertEqual(set(data.columns), set(FEATURES + [TARGET]))
        self.assertFalse(data.isna().any().any())
        self.assertNotIn("order_id", data.columns)

    def test_model_trains_and_returns_holdout_metrics_and_importance(self):
        data = load_delivery_data()
        model, metrics, importance = train_evaluate_model(data)

        self.assertGreater(model.predict(data[FEATURES].head(3)).min(), 0)
        self.assertGreaterEqual(metrics["mae"], 0)
        self.assertEqual(set(importance["factor"]), set(FEATURES))


if __name__ == "__main__":
    unittest.main()
