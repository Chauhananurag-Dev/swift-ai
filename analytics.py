"""Dataset-backed summaries for the SwiftShip dashboards."""

import numpy as np
import pandas as pd

from delivery_model import FEATURES, NUMERIC_FEATURES, TARGET


GROUP_FIELDS = ["traffic_level", "weather", "vehicle_type", "time_of_day"]


def _group_summary(data: pd.DataFrame, field: str) -> list[dict]:
    grouped = (
        data.groupby(field, observed=True)[TARGET]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    return [
        {
            "label": str(row[field]),
            "mean": round(float(row["mean"]), 2),
            "count": int(row["count"]),
        }
        for _, row in grouped.iterrows()
    ]


def delivery_analytics(data: pd.DataFrame, holdout_mae: float) -> dict:
    """Return descriptive statistics and chart-ready series from observed rows."""
    target = data[TARGET]
    counts, edges = np.histogram(target, bins=10)
    prep_edges = [0, 5, 10, 15, 20, 25, 30, float("inf")]
    prep_groups = (
        data.assign(
            preparation_band=pd.cut(
                data["preparation_time_min"],
                bins=prep_edges,
                labels=["0–5", "6–10", "11–15", "16–20", "21–25", "26–30", "30+"],
                include_lowest=True,
                right=True,
            )
        )
        .groupby("preparation_band", observed=True)[TARGET]
        .agg(["mean", "count"])
        .reset_index()
    )
    numeric = data[NUMERIC_FEATURES + [TARGET]]
    p75 = float(target.quantile(0.75))

    return {
        "stats": {
            "total_deliveries": int(len(data)),
            "average_delivery_min": round(float(target.mean()), 2),
            "median_delivery_min": round(float(target.median()), 2),
            "p75_delivery_min": round(p75, 2),
            "holdout_mae_min": round(float(holdout_mae), 2),
            "below_or_at_p75_pct": round(float((target <= p75).mean() * 100), 1),
        },
        "groups": {
            field: _group_summary(data, field) for field in GROUP_FIELDS
        },
        "preparation": [
            {
                "label": str(row["preparation_band"]),
                "mean": round(float(row["mean"]), 2),
                "count": int(row["count"]),
            }
            for _, row in prep_groups.iterrows()
        ],
        "distribution": {
            "labels": [
                f"{edges[index]:.0f}–{edges[index + 1]:.0f}"
                for index in range(len(edges) - 1)
            ],
            "counts": counts.astype(int).tolist(),
        },
        "correlation": numeric.corr().round(3),
        "delay_threshold_min": round(p75, 2),
    }


def dataset_profile(raw: pd.DataFrame) -> dict:
    """Build upload preview and numeric profile without modifying the upload."""
    missing = raw.isna().sum()
    numeric = raw.select_dtypes(include="number")
    described = numeric.describe().round(2)
    stats = described.astype(object).where(pd.notna(described), None).to_dict()
    if numeric.empty:
        correlation = {"columns": [], "values": []}
    else:
        matrix = numeric.corr().round(3)
        correlation = {
            "columns": matrix.columns.tolist(),
            "values": matrix.astype(object)
            .where(pd.notna(matrix), None)
            .values.tolist(),
        }
    return {
        "rows": int(len(raw)),
        "columns": int(len(raw.columns)),
        "missing": {str(column): int(count) for column, count in missing.items()},
        "numeric_stats": stats,
        "correlation": correlation,
        "preview": raw.head(12).astype(object).where(
            pd.notna(raw.head(12)), None
        ).to_dict(orient="records"),
        "delivery_distribution": _distribution(raw),
    }


def _distribution(raw: pd.DataFrame) -> dict:
    target_column = "Delivery_Time_min"
    if target_column not in raw or not pd.api.types.is_numeric_dtype(raw[target_column]):
        return {"labels": [], "counts": []}
    values = raw[target_column].dropna().to_numpy()
    if not len(values):
        return {"labels": [], "counts": []}
    counts, edges = np.histogram(values, bins=10)
    return {
        "labels": [
            f"{edges[index]:.0f}–{edges[index + 1]:.0f}"
            for index in range(len(edges) - 1)
        ],
        "counts": counts.astype(int).tolist(),
    }


def correlation_rows(matrix: pd.DataFrame) -> list[dict]:
    return [
        {
            "label": column,
            "values": [float(value) for value in matrix[column].tolist()],
        }
        for column in matrix.columns
    ]
