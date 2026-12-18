"""Dataset loading and regression helpers for delivery-time prediction."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


DATASET_PATH = Path(__file__).parent / "data" / "Food_Delivery_Times.csv"
NUMERIC_FEATURES = [
    "distance_km",
    "preparation_time_min",
    "courier_experience_yrs",
]
CATEGORICAL_FEATURES = [
    "weather",
    "traffic_level",
    "time_of_day",
    "vehicle_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "delivery_time_min"
SOURCE_COLUMNS = {
    "Distance_km": "distance_km",
    "Weather": "weather",
    "Traffic_Level": "traffic_level",
    "Time_of_Day": "time_of_day",
    "Vehicle_Type": "vehicle_type",
    "Preparation_Time_min": "preparation_time_min",
    "Courier_Experience_yrs": "courier_experience_yrs",
    "Delivery_Time_min": TARGET,
}


def normalize_delivery_data(
    raw: pd.DataFrame, drop_incomplete: bool = True
) -> pd.DataFrame:
    """Validate source columns and normalize them to the model's feature names."""
    missing_columns = set(SOURCE_COLUMNS) - set(raw.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    data = raw.rename(columns=SOURCE_COLUMNS)[FEATURES + [TARGET]].copy()
    for column in NUMERIC_FEATURES + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="raise")
    if drop_incomplete:
        data = data.dropna(subset=FEATURES + [TARGET])
    return data.reset_index(drop=True)


def load_delivery_data(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the supplied CSV, retain model fields, and drop incomplete records."""
    data = normalize_delivery_data(pd.read_csv(path))
    if len(data) < 10:
        raise ValueError("Dataset must contain at least 10 complete delivery records.")
    return data


def train_evaluate_model(
    data: pd.DataFrame, random_state: int = 42
) -> tuple[Pipeline, dict[str, float], pd.DataFrame]:
    """Train a holdout-validated model and rank inputs by permutation importance."""
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=random_state
    )
    preprocessor = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=120,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }

    importance_result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "factor": FEATURES,
            "importance": importance_result.importances_mean,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    return model, metrics, importance


def compare_models(
    data: pd.DataFrame, random_state: int = 42
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Compare four regressors on one holdout split and return the MAE winner."""
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=random_state
    )
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            min_samples_leaf=4, random_state=random_state
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=2, random_state=random_state
        ),
    }

    results = []
    fitted_models = {}
    for name, estimator in estimators.items():
        pipeline = Pipeline(
            [
                (
                    "preprocessor",
                    ColumnTransformer(
                        [
                            (
                                "categorical",
                                OneHotEncoder(handle_unknown="ignore"),
                                CATEGORICAL_FEATURES,
                            ),
                            ("numeric", "passthrough", NUMERIC_FEATURES),
                        ]
                    ),
                ),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        results.append(
            {
                "model": name,
                "mae": float(mean_absolute_error(y_test, predictions)),
                "mse": float(mean_squared_error(y_test, predictions)),
                "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
                "r2": float(r2_score(y_test, predictions)),
            }
        )
        fitted_models[name] = pipeline

    comparison = pd.DataFrame(results).sort_values(
        ["mae", "rmse"], ascending=True, ignore_index=True
    )
    best_name = comparison.iloc[0]["model"]
    best_model = fitted_models[best_name]
    metrics = comparison.iloc[0].drop("model").to_dict()
    importance_result = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "factor": FEATURES,
            "importance": importance_result.importances_mean,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    return best_model, comparison, importance, metrics
