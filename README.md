<<<<<<< HEAD
# SwiftShip AI — Smart Logistics & Delivery Intelligence

SwiftShip AI is a Flask-based delivery intelligence portfolio app. It combines
the supplied food-delivery dataset, a validated regression pipeline, descriptive
analytics, simulated shipment tracking, CSV exploration, and PDF reporting.

## Project overview

**Problem:** estimate delivery duration from distance, weather, traffic, time
of day, vehicle type, preparation time, and courier experience, then inspect
which factors help explain delivery-time patterns in the available records.

**Dataset:** `data/Food_Delivery_Times.csv` (1,000 source rows). The app excludes
records missing required predictors or target values; 883 complete records are
used by the bundled model. `Order_ID` is excluded as an identifier. No
promised-delivery/SLA column is available, so the app does not claim an
on-time-delivery rate or actual late-delivery labels.

## Key features

- Dataset-backed delivery predictions using the fitted preprocessing pipeline.
- Estimated-time category and relative risk based on dataset median/P75
  percentiles; these are not promised-ETA classifications.
- Logistics analytics by traffic, weather, vehicle, time of day, and
  preparation-time band.
- Delay intelligence with holdout permutation importance, correlations, and
  descriptive group comparisons. Association is not presented as causation.
- Shipment IDs stored in local SQLite with an explicitly simulated timeline.
- Traffic scenario comparison using the model. Pickup/destination are labels;
  no maps or live traffic APIs are connected.
- Compatible-CSV explorer with missing-value profiling, numeric statistics,
  correlations, preview, and a cleaned downloadable copy. Uploads do not
  overwrite the bundled dataset or retrain the production model.
- PDF reports containing prediction details, dataset/model metrics, and charts.
- Comparison of Linear Regression, Decision Tree, Random Forest, and Gradient
  Boosting using a shared holdout split.

## Screenshots

Add current screenshots of the overview, analytics, and predictor pages here
after launching the app locally.

## Architecture

```text
Browser
  └── Flask app (Jinja pages + JSON APIs)
        ├── scikit-learn Pipeline (numeric passthrough + one-hot categories)
        ├── bundled CSV → pandas analytics
        ├── SQLite shipment records (local development)
        ├── isolated uploaded CSV profiles/downloads
        └── ReportLab PDF reports
```

## Machine-learning workflow

1. Validate source columns, normalize the field names, coerce numeric fields,
   and exclude incomplete model rows.
2. Split the rows into an 80/20 train/holdout split with a fixed seed.
3. Fit four regressors using the same numeric/categorical preprocessing and
   evaluate MAE, MSE, RMSE, and R² on the same holdout rows.
4. Select the lowest-holdout-MAE candidate and calculate permutation
   importance on those holdout rows.
5. Cache the selected fitted pipeline, comparison, and metrics in
   `models/delivery_model.joblib`. The app reuses this artifact across requests;
   it is not trained on each page load. `python build_model.py` recreates it if
   the source dataset or scikit-learn version changes.

The holdout scores are for model comparison and may be optimistic after
candidate selection. Treat them as a baseline, not a production performance
guarantee. For stronger claims, add repeated cross-validation or a separate
untouched test set.

## Technology stack

- Python 3.14
- Flask and Jinja
- pandas, NumPy, scikit-learn, joblib
- SQLite
- Chart.js (browser charts, loaded from jsDelivr)
- ReportLab (PDF layout/charts)

## Installation and local run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python build_model.py
python -m flask --app app run --debug
```

Open `http://127.0.0.1:5000/`. The app creates its local database under
`instance/`. Set `SWIFTSHIP_DATABASE` in `.env` to a different SQLite path if
needed. Uploaded processed CSVs are stored separately under
`instance/uploads/` using generated names.

Run tests:

```powershell
python -m unittest discover -s tests -v
```

## API

All API errors use JSON with an `error` message where applicable.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/predict` | Predict from a JSON body containing model input fields |
| `GET` | `/api/analytics` | Return dataset statistics, grouped means, distributions, and correlation |
| `GET` | `/api/models` | Return the selected estimator and holdout comparison |
| `GET` | `/api/shipments` | List recent shipments; `?id=SS-...` looks one up |
| `POST` | `/api/shipments` | Validate inputs, predict, and persist a shipment |
| `GET` | `/api/shipments/<shipment_id>` | Retrieve a shipment and simulated status |
| `POST` | `/api/upload` | Multipart `file` upload; returns profile and cleaned CSV URL |
| `POST` | `/api/report` | Generate a PDF; accepts optional prediction fields as JSON |

Example prediction:

```json
{
  "distance_km": 7.5,
  "preparation_time_min": 15,
  "courier_experience_yrs": 2,
  "weather": "Clear",
  "traffic_level": "Medium",
  "time_of_day": "Afternoon",
  "vehicle_type": "Bike"
}
```

Use `/api/predict` for the above schema. Categories and numeric ranges are
validated against the bundled training data.

## Deployment

### Vercel

Vercel's current Python runtime supports Flask applications. This repository
exports a top-level `app` from root `app.py`; the Python build hook in
`pyproject.toml` prepares the model artifact. A custom `vercel.json` rewrite is
not required for this standard Flask entry point.

1. Push the repository to GitHub and import it in Vercel.
2. Keep the project root as the Vercel Root Directory.
3. Ensure `data/Food_Delivery_Times.csv`, `models/delivery_model.joblib`,
   `requirements.txt`, and `.python-version` are included in the repository.
4. Deploy; the build hook runs `python build_model.py` and the Flask runtime
   serves the app.

Vercel Functions have ephemeral writable storage. SwiftShip uses `/tmp` for
SQLite when `VERCEL` is set, so shipment state and upload files are temporary
and can disappear when an instance is recycled. This is suitable for a
portfolio demo, not durable shipment tracking.

### Persistent tracking deployment

For durable local-style SQLite tracking, run the Flask service on a host with a
persistent disk (for example Render), mount the disk, and set
`SWIFTSHIP_DATABASE` to a path on that mount, such as
`/var/data/swiftship.sqlite3`. Keep the bundled dataset/model with the service.
For multi-instance production use, replace SQLite with a managed database such
as PostgreSQL; that adapter is not included in this demo.

Official Vercel guide: [Deploy a Flask app](https://vercel.com/docs/frameworks/backend/flask).

## Directory structure

```text
app.py                  Flask pages and API endpoints
analytics.py            Dataset-backed analytics and upload profiles
delivery_model.py       CSV normalization and sklearn pipelines
model_registry.py       Validated model bundle caching
storage.py              SQLite shipment persistence
reporting.py            PDF report generation
build_model.py          Deployment model-artifact build step
data/                   Bundled source dataset
models/                 Cached selected pipeline and holdout results
static/                 Responsive dashboard styling and charts
templates/              Flask/Jinja pages
tests/                  Model, route, upload, API, and report tests
```

## Future enhancements

- Integrate a real GPS/maps provider and authenticated carrier updates.
- Add promised-ETA labels and timestamps to measure genuine on-time performance.
- Use time-aware validation and a truly untouched final test set.
- Use managed PostgreSQL for multi-instance shipment persistence.
- Add model monitoring, drift alerts, and scheduled retraining.
=======
# SWIFT-AI
SwiftShip AI is an AI-powered Smart Logistics and Delivery Intelligence Platform designed to predict delivery times, analyze logistics performance, and identify the major factors responsible for delivery delays. The platform uses Machine Learning and Data Analytics to provide accurate delivery estimates based on multiple parameters.
>>>>>>> 6f780ff547e1312a371852acb833d74d4bc1dcf5
