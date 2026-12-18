import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import pandas as pd

_original_database = os.environ.get("SWIFTSHIP_DATABASE")
_database_temp = tempfile.TemporaryDirectory()
os.environ["SWIFTSHIP_DATABASE"] = os.path.join(
    _database_temp.name, "test-shipments.sqlite3"
)

import app as app_module  # noqa: E402
from app import DEFAULTS, MODEL_PATH, app, model  # noqa: E402
from delivery_model import DATASET_PATH, FEATURES  # noqa: E402

app_module.UPLOAD_DIRECTORY = Path(_database_temp.name) / "uploads"


class SwiftShipAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config.update(TESTING=True)
        cls.client = app.test_client()

    def test_all_dashboard_pages_render(self):
        paths = [
            "/",
            "/predict",
            "/analytics",
            "/intelligence",
            "/tracking",
            "/routes",
            "/explorer",
            "/models",
            "/reports",
        ]
        for path in paths:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)

    def test_prediction_api_validates_and_returns_prediction(self):
        response = self.client.post("/api/predict", json=DEFAULTS)
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertGreater(result["delivery_time_min"], 0)
        self.assertIn(result["delay_risk"], ["Low", "Moderate", "Elevated"])
        self.assertEqual(set(result["input_summary"]), set(DEFAULTS))

        invalid = {**DEFAULTS, "traffic_level": "Unknown"}
        response = self.client.post("/api/predict", json=invalid)
        self.assertEqual(response.status_code, 400)

    def test_analytics_and_model_apis_return_measured_results(self):
        analytics = self.client.get("/api/analytics")
        self.assertEqual(analytics.status_code, 200)
        self.assertEqual(analytics.get_json()["stats"]["total_deliveries"], 883)

        models = self.client.get("/api/models")
        self.assertEqual(models.status_code, 200)
        self.assertEqual(len(models.get_json()["comparison"]), 4)

    def test_shipment_api_persists_and_finds_simulated_tracking(self):
        payload = {
            **DEFAULTS,
            "pickup": "North Hub",
            "destination": "Central District",
        }
        created = self.client.post("/api/shipments", json=payload)
        self.assertEqual(created.status_code, 201)
        shipment = created.get_json()
        self.assertTrue(shipment["shipment_id"].startswith("SS-"))
        self.assertTrue(shipment["simulated"])

        fetched = self.client.get(f"/api/shipments/{shipment['shipment_id']}")
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.get_json()["pickup"], "North Hub")

    def test_route_scenarios_use_model_and_show_all_traffic_levels(self):
        payload = {
            **DEFAULTS,
            "pickup": "Hub",
            "destination": "Customer",
        }
        response = self.client.post("/routes", data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Traffic scenario estimates", response.data)
        self.assertIn(b"Low", response.data)
        self.assertIn(b"High", response.data)

    def test_csv_upload_profiles_and_downloads_cleaned_copy(self):
        csv_bytes = pd.read_csv(DATASET_PATH).head(80).to_csv(index=False).encode()
        response = self.client.post(
            "/api/upload",
            data={"file": (BytesIO(csv_bytes), "delivery.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        details = response.get_json()
        self.assertEqual(details["profile"]["rows"], 80)
        self.assertGreaterEqual(details["clean_records"], 10)
        downloaded = self.client.get(details["processed_csv"])
        self.assertEqual(downloaded.status_code, 200)
        self.assertIn(b"delivery_time_min", downloaded.data)
        downloaded.close()

    def test_dataset_explorer_renders_upload_profile(self):
        csv_bytes = pd.read_csv(DATASET_PATH).head(80).to_csv(index=False).encode()
        response = self.client.post(
            "/explorer",
            data={"file": (BytesIO(csv_bytes), "delivery.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Numerical statistics", response.data)
        self.assertIn(b"Correlation heatmap", response.data)

    def test_csv_upload_rejects_missing_required_columns(self):
        response = self.client.post(
            "/api/upload",
            data={"file": (BytesIO(b"foo,bar\n1,2\n"), "invalid.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"missing required delivery columns", response.data)

    def test_pdf_report_downloads_valid_pdf(self):
        response = self.client.post("/api/report", json=DEFAULTS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "application/pdf")
        self.assertTrue(response.data.startswith(b"%PDF"))
        page_response = self.client.post("/reports", data=DEFAULTS)
        self.assertEqual(page_response.status_code, 200)
        self.assertTrue(page_response.data.startswith(b"%PDF"))

    def test_model_bundle_is_reused_between_requests(self):
        self.assertEqual(list(model.feature_names_in_), FEATURES)
        self.assertTrue(MODEL_PATH.is_file())
        modified = MODEL_PATH.stat().st_mtime_ns
        self.client.get("/")
        self.client.get("/predict")
        self.assertEqual(MODEL_PATH.stat().st_mtime_ns, modified)


def tearDownModule():
    if _original_database is None:
        os.environ.pop("SWIFTSHIP_DATABASE", None)
    else:
        os.environ["SWIFTSHIP_DATABASE"] = _original_database
    _database_temp.cleanup()


if __name__ == "__main__":
    unittest.main()
