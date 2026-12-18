import unittest

from delivery_model import (
    FEATURES,
    TARGET,
    load_delivery_data,
    train_evaluate_model,
)


class DeliveryModelTests(unittest.TestCase):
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
