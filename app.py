import json
import os
import time
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from analytics import correlation_rows, dataset_profile, delivery_analytics
from delivery_model import (
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    SOURCE_COLUMNS,
    TARGET,
    load_delivery_data,
    normalize_delivery_data,
)
from model_registry import MODEL_PATH, load_or_train
from reporting import create_pdf_report
from storage import (
    create_shipment,
    get_shipment,
    initialize_database,
    list_shipments,
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
delivery_data = load_delivery_data(DATASET_PATH)
model_bundle = load_or_train(delivery_data)
model = model_bundle["model"]
comparison = model_bundle["comparison"]
importance = model_bundle["importance"]
metrics = model_bundle["metrics"]
selected_model = model_bundle["selected_model"]
initialize_database()

LABELS = {
    "distance_km": "Distance (km)",
    "preparation_time_min": "Preparation time (minutes)",
    "courier_experience_yrs": "Courier experience (years)",
    "weather": "Weather",
    "traffic_level": "Traffic level",
    "time_of_day": "Time of day",
    "vehicle_type": "Vehicle type",
}
CHOICES = {
    field: sorted(delivery_data[field].dropna().unique().tolist())
    for field in CATEGORICAL_FEATURES
}
NUMERIC_BOUNDS = {
    field: (float(delivery_data[field].min()), float(delivery_data[field].max()))
    for field in NUMERIC_FEATURES
}
DEFAULTS = {
    "distance_km": f"{delivery_data['distance_km'].median():.2f}",
    "preparation_time_min": str(int(delivery_data["preparation_time_min"].median())),
    "courier_experience_yrs": f"{delivery_data['courier_experience_yrs'].median():.1f}",
    **{
        field: str(delivery_data[field].mode().iloc[0])
        for field in CATEGORICAL_FEATURES
    },
}
ANALYTICS = delivery_analytics(delivery_data, metrics["mae"])
UPLOAD_DIRECTORY = Path(
    os.environ.get(
        "SWIFTSHIP_UPLOAD_DIRECTORY",
        "/tmp/swiftship_uploads"
        if os.environ.get("VERCEL")
        else Path(app.instance_path) / "uploads",
    )
)


@app.context_processor
def shared_template_context():
    return {
        "selected_model": selected_model,
        "github_url": os.environ.get("SWIFTSHIP_GITHUB_URL", "https://github.com"),
    }


def parse_inputs(payload):
    values = {}
    for field in NUMERIC_FEATURES:
        try:
            value = float(payload[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Enter a valid number for {LABELS[field].lower()}.") from exc
        minimum, maximum = NUMERIC_BOUNDS[field]
        if not minimum <= value <= maximum:
            raise ValueError(
                f"{LABELS[field]} must be between {minimum:g} and {maximum:g}."
            )
        values[field] = value

    for field, options in CHOICES.items():
        value = payload.get(field, "")
        if value not in options:
            raise ValueError(f"Choose a valid value for {LABELS[field].lower()}.")
        values[field] = value
    return values


def predict_delivery(values):
    ordered = pd.DataFrame([values], columns=FEATURES)
    estimated = max(0.0, float(model.predict(ordered)[0]))
    median = float(delivery_data[TARGET].median())
    p75 = float(delivery_data[TARGET].quantile(0.75))
    if estimated <= median:
        category, risk = "Below dataset median", "Low"
    elif estimated <= p75:
        category, risk = "Between median and 75th percentile", "Moderate"
    else:
        category, risk = "Above dataset 75th percentile", "Elevated"
    return {
        "delivery_time_min": round(estimated, 1),
        "delivery_category": category,
        "delay_risk": risk,
        "risk_basis": "Relative to the observed delivery-time distribution; no promised ETA is available.",
        "input_summary": values,
        "model": selected_model,
    }


def json_analytics():
    return {
        key: value
        for key, value in ANALYTICS.items()
        if key != "correlation"
    } | {
        "correlation": {
            "columns": ANALYTICS["correlation"].columns.tolist(),
            "values": ANALYTICS["correlation"].values.tolist(),
        }
    }


def page_importance():
    return [
        {
            "name": LABELS[row.factor],
            "score": float(row.importance),
            "width": max(0.0, float(row.importance))
            / max(float(importance["importance"].max()), 0.0)
            * 100
            if float(importance["importance"].max()) > 0
            else 0.0,
        }
        for row in importance.itertuples(index=False)
    ]


def predictor_context(form_values, result=None, error=None):
    return {
        "choices": CHOICES,
        "error": error,
        "form_values": form_values,
        "importance_rows": page_importance(),
        "metrics": metrics,
        "numeric_bounds": NUMERIC_BOUNDS,
        "prediction": result,
        "record_count": len(delivery_data),
        "selected_model": selected_model,
    }


def read_uploaded_dataset(file_storage):
    if not file_storage or not file_storage.filename:
        raise ValueError("Choose a CSV file to upload.")
    if Path(file_storage.filename).suffix.lower() != ".csv":
        raise ValueError("Only .csv files are supported.")
    try:
        raw = pd.read_csv(file_storage.stream)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Could not read this file as a valid CSV.") from exc
    missing = set(SOURCE_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(
            "CSV is missing required delivery columns: "
            + ", ".join(sorted(missing))
        )
    try:
        normalized = normalize_delivery_data(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"CSV has invalid delivery values: {exc}") from exc
    if len(normalized) < 10:
        raise ValueError(
            "CSV must contain at least 10 rows with complete delivery fields."
        )

    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for existing in UPLOAD_DIRECTORY.glob("*.csv"):
        if time.time() - existing.stat().st_mtime > 24 * 60 * 60:
            existing.unlink(missing_ok=True)
    token = uuid.uuid4().hex
    normalized.to_csv(UPLOAD_DIRECTORY / f"{token}.csv", index=False)
    return token, dataset_profile(raw), len(normalized)


def create_report(inputs):
    result = predict_delivery(inputs)
    return create_pdf_report(
        stats=ANALYTICS["stats"],
        metrics=metrics,
        comparison=comparison.to_dict(orient="records"),
        importance=[
            {"label": LABELS[row.factor], "importance": float(row.importance)}
            for row in importance.itertuples(index=False)
        ],
        distribution=ANALYTICS["distribution"],
        prediction=result["delivery_time_min"],
        inputs=inputs,
    )


@app.route("/")
def home():
    return render_template(
        "home.html",
        stats=ANALYTICS["stats"],
        selected_model=selected_model,
        importance_rows=page_importance()[:4],
    )


@app.route("/predict", methods=["GET", "POST"])
def predictor():
    form_values = DEFAULTS.copy()
    result = None
    error = None
    if request.method == "POST":
        form_values = {key: request.form.get(key, "") for key in DEFAULTS}
        try:
            result = predict_delivery(parse_inputs(form_values))
        except ValueError as exc:
            error = str(exc)
    return render_template(
        "predictor.html",
        **predictor_context(form_values, result=result, error=error),
    )


@app.route("/analytics")
def analytics_page():
    return render_template(
        "analytics.html",
        analytics=ANALYTICS,
        chart_data=json.dumps(json_analytics()),
    )


@app.route("/intelligence")
def intelligence_page():
    correlations = correlation_rows(ANALYTICS["correlation"])
    heatmap = [
        {
            "label": row["label"],
            "values": [
                {
                    "value": value,
                    "shade": min(100, int(abs(value) * 100)),
                    "positive": value >= 0,
                }
                for value in row["values"]
            ],
        }
        for row in correlations
    ]
    return render_template(
        "intelligence.html",
        analytics=ANALYTICS,
        heatmap=heatmap,
        importance_rows=page_importance(),
    )


@app.route("/tracking", methods=["GET", "POST"])
def tracking_page():
    shipment = None
    error = None
    if request.method == "POST":
        pickup = request.form.get("pickup", "").strip()
        destination = request.form.get("destination", "").strip()
        if len(pickup) > 120 or len(destination) > 120:
            error = "Location names must be 120 characters or fewer."
        elif not pickup or not destination:
            error = "Enter both pickup and destination."
        else:
            try:
                values = parse_inputs(request.form)
                estimate = predict_delivery(values)["delivery_time_min"]
                shipment = create_shipment(values, estimate, pickup, destination)
            except ValueError as exc:
                error = str(exc)
    elif request.args.get("id"):
        shipment = get_shipment(request.args["id"].strip())
        if shipment is None:
            error = "No shipment was found with that tracking ID."
    return render_template(
        "tracking.html",
        shipment=shipment,
        error=error,
        defaults=DEFAULTS,
        choices=CHOICES,
        numeric_bounds=NUMERIC_BOUNDS,
        shipments=list_shipments(8),
    )


@app.route("/routes", methods=["GET", "POST"])
def route_insights():
    route_result = None
    error = None
    route_values = {
        **DEFAULTS,
        "pickup": "",
        "destination": "",
    }
    if request.method == "POST":
        route_values = {
            key: request.form.get(key, "")
            for key in [*DEFAULTS, "pickup", "destination"]
        }
        try:
            if not route_values["pickup"].strip() or not route_values["destination"].strip():
                raise ValueError("Enter pickup and destination names.")
            if len(route_values["pickup"]) > 120 or len(route_values["destination"]) > 120:
                raise ValueError("Location names must be 120 characters or fewer.")
            base_values = parse_inputs(route_values)
            scenarios = []
            for traffic in ["Low", "Medium", "High"]:
                if traffic not in CHOICES["traffic_level"]:
                    continue
                scenario = {**base_values, "traffic_level": traffic}
                estimate = predict_delivery(scenario)["delivery_time_min"]
                scenarios.append(
                    {
                        "traffic": traffic,
                        "estimate": estimate,
                        "selected": traffic == base_values["traffic_level"],
                    }
                )
            route_result = {
                "pickup": route_values["pickup"].strip(),
                "destination": route_values["destination"].strip(),
                "selected_traffic": base_values["traffic_level"],
                "scenarios": scenarios,
            }
        except ValueError as exc:
            error = str(exc)
    return render_template(
        "routes.html",
        route_result=route_result,
        route_values=route_values,
        error=error,
        defaults=DEFAULTS,
        choices=CHOICES,
        numeric_bounds=NUMERIC_BOUNDS,
    )


@app.route("/explorer", methods=["GET", "POST"])
def explorer():
    profile = None
    token = None
    clean_count = None
    error = None
    if request.method == "POST":
        try:
            token, profile, clean_count = read_uploaded_dataset(request.files.get("file"))
        except ValueError as exc:
            error = str(exc)
    return render_template(
        "explorer.html",
        error=error,
        profile=profile,
        token=token,
        clean_count=clean_count,
        dataset_name=DATASET_PATH.name,
        chart_data=json.dumps(
            {"distribution": profile["delivery_distribution"]}
        )
        if profile
        else "{}",
    )


@app.route("/uploads/<token>/processed.csv")
def download_processed_upload(token):
    try:
        safe_token = uuid.UUID(hex=token).hex
    except ValueError:
        return "Upload not found.", 404
    path = UPLOAD_DIRECTORY / f"{safe_token}.csv"
    if not path.is_file():
        return "Upload not found.", 404
    return send_file(path, as_attachment=True, download_name="delivery_data_clean.csv")


@app.route("/models")
def models_page():
    return render_template(
        "models.html",
        comparison=comparison.to_dict(orient="records"),
        selected_model=selected_model,
    )


@app.route("/reports", methods=["GET", "POST"])
def reports_page():
    error = None
    if request.method == "POST":
        try:
            values = parse_inputs(
                {**DEFAULTS, **{key: request.form.get(key, DEFAULTS[key]) for key in DEFAULTS}}
            )
            pdf = create_report(values)
            return send_file(
                BytesIO(pdf),
                mimetype="application/pdf",
                as_attachment=True,
                download_name="swiftship-delivery-report.pdf",
            )
        except ValueError as exc:
            error = str(exc)
    return render_template(
        "reports.html",
        defaults=DEFAULTS,
        choices=CHOICES,
        numeric_bounds=NUMERIC_BOUNDS,
        error=error,
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with all predictor fields."), 400
    try:
        return jsonify(predict_delivery(parse_inputs(payload)))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@app.get("/api/analytics")
def api_analytics():
    return jsonify(json_analytics())


@app.route("/api/shipments", methods=["GET", "POST"])
def api_shipments():
    if request.method == "GET":
        shipment_id = request.args.get("id")
        if shipment_id:
            shipment = get_shipment(shipment_id.strip())
            if shipment is None:
                return jsonify(error="Shipment not found."), 404
            return jsonify(shipment)
        return jsonify(shipments=list_shipments())

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with delivery details."), 400
    pickup = str(payload.get("pickup", "")).strip()
    destination = str(payload.get("destination", "")).strip()
    if not pickup or not destination or len(pickup) > 120 or len(destination) > 120:
        return jsonify(error="Provide pickup and destination names up to 120 characters."), 400
    try:
        values = parse_inputs(payload)
        result = predict_delivery(values)
        shipment = create_shipment(
            values, result["delivery_time_min"], pickup, destination
        )
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(shipment), 201


@app.get("/api/shipments/<shipment_id>")
def api_shipment(shipment_id):
    shipment = get_shipment(shipment_id)
    if shipment is None:
        return jsonify(error="Shipment not found."), 404
    return jsonify(shipment)


@app.post("/api/upload")
def api_upload():
    try:
        token, profile, clean_count = read_uploaded_dataset(request.files.get("file"))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(
        profile=profile,
        clean_records=clean_count,
        processed_csv=url_for("download_processed_upload", token=token),
    ), 201


@app.post("/api/report")
def api_report():
    payload = request.get_json(silent=True)
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with delivery details."), 400
    try:
        values = parse_inputs({**DEFAULTS, **payload})
        pdf = create_report(values)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return send_file(
        BytesIO(pdf),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="swiftship-delivery-report.pdf",
    )


@app.get("/api/models")
def api_models():
    return jsonify(
        selected_model=selected_model,
        comparison=comparison.to_dict(orient="records"),
    )


@app.errorhandler(413)
def request_entity_too_large(_error):
    message = "Upload exceeds the 5 MB limit."
    if request.path.startswith("/api/"):
        return jsonify(error=message), 413
    return render_template("error.html", code=413, message=message), 413


@app.errorhandler(404)
def not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify(error="Endpoint or record not found."), 404
    return render_template(
        "error.html", code=404, message="The page you requested was not found."
    ), 404


if __name__ == "__main__":
    app.run(debug=False)
