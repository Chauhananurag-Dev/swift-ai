"""Persistent local shipment tracking storage."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent
DATABASE_PATH = Path(
    os.environ.get(
        "SWIFTSHIP_DATABASE",
        "/tmp/swiftship.sqlite3" if os.environ.get("VERCEL") else PROJECT_ROOT / "instance" / "swiftship.sqlite3",
    )
)


@contextmanager
def _connect():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS shipments (
                shipment_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                estimated_delivery_min REAL NOT NULL,
                distance_km REAL NOT NULL,
                pickup TEXT NOT NULL,
                destination TEXT NOT NULL,
                inputs_json TEXT NOT NULL
            )
            """
        )


def create_shipment(
    inputs: dict, prediction_min: float, pickup: str, destination: str
) -> dict:
    shipment_id = f"SS-{uuid.uuid4().hex[:10].upper()}"
    created_at = datetime.now(timezone.utc)
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO shipments
            (shipment_id, created_at, estimated_delivery_min, distance_km,
             pickup, destination, inputs_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                shipment_id,
                created_at.isoformat(),
                prediction_min,
                inputs["distance_km"],
                pickup.strip(),
                destination.strip(),
                json.dumps(inputs),
            ),
        )
    return get_shipment(shipment_id)


def _shipment_view(row: sqlite3.Row) -> dict:
    created = datetime.fromisoformat(row["created_at"])
    now = datetime.now(timezone.utc)
    elapsed = max(0.0, (now - created).total_seconds())
    duration = max(1.0, float(row["estimated_delivery_min"]) * 60)
    fraction = elapsed / duration
    if fraction < 0.1:
        status = "Confirmed"
    elif fraction < 0.85:
        status = "In transit"
    elif fraction < 1:
        status = "Out for delivery"
    else:
        status = "Delivered"

    stages = [
        ("Confirmed", True),
        ("Picked up", fraction >= 0.1),
        ("In transit", fraction >= 0.2),
        ("Out for delivery", fraction >= 0.85),
        ("Delivered", fraction >= 1),
    ]
    eta = created + timedelta(minutes=float(row["estimated_delivery_min"]))
    return {
        "shipment_id": row["shipment_id"],
        "created_at": row["created_at"],
        "status": status,
        "estimated_delivery_min": float(row["estimated_delivery_min"]),
        "eta": eta.isoformat(),
        "distance_km": float(row["distance_km"]),
        "pickup": row["pickup"],
        "destination": row["destination"],
        "inputs": json.loads(row["inputs_json"]),
        "simulated": True,
        "timeline": [
            {"label": label, "complete": complete} for label, complete in stages
        ],
    }


def get_shipment(shipment_id: str) -> dict | None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM shipments WHERE shipment_id = ?", (shipment_id.upper(),)
        ).fetchone()
    return _shipment_view(row) if row else None


def list_shipments(limit: int = 50) -> list[dict]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM shipments ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_shipment_view(row) for row in rows]
