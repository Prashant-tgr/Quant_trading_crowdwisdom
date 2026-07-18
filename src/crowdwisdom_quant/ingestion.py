from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .database import SessionLocal
from .models import MacroEvent, Trade
from .settings import settings

logger = logging.getLogger(__name__)

TRADE_COLUMNS = {"timestamp", "account_id", "pnl"}
SQLITE_BATCH_SIZE = 500


def utc_timestamp(value: object) -> datetime:
    """Parse a timestamp and return it as timezone-aware UTC."""
    timestamp = pd.to_datetime(value, utc=True, errors="raise")
    return timestamp.to_pydatetime()


def _number(value: object) -> float | None:
    """Convert common numeric formats such as '2.4%' to floats."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    cleaned = str(value).replace(",", "").replace("%", "").strip()

    try:
        return float(cleaned)
    except ValueError:
        return None


def _text(value: object) -> str | None:
    """Convert nullable dataframe values to strings."""
    return None if value is None or pd.isna(value) else str(value)


def fetch_apify_events(days: int = 180) -> list[dict]:
    """Download macroeconomic-event records from an Apify dataset or actor."""
    if not settings.apify_token:
        raise ValueError("APIFY_TOKEN is required to download macroeconomic events")

    dataset_id = settings.apify_dataset_id

    if not dataset_id and settings.apify_actor_id:
        response = requests.post(
            f"https://api.apify.com/v2/acts/{settings.apify_actor_id}/runs",
            params={"token": settings.apify_token},
            json=settings.apify_actor_input,
            timeout=60,
        )
        response.raise_for_status()
        dataset_id = response.json()["data"]["defaultDatasetId"]

    if not dataset_id:
        raise ValueError("Set APIFY_DATASET_ID or APIFY_ACTOR_ID")

    response = requests.get(
        f"https://api.apify.com/v2/datasets/{dataset_id}/items",
        params={
            "token": settings.apify_token,
            "format": "json",
            "clean": "true",
        },
        timeout=60,
    )
    response.raise_for_status()

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    results = []

    for item in response.json():
        raw_timestamp = item.get("timestamp") or item.get("date")

        if not raw_timestamp:
            logger.warning("Skipping macro event without a timestamp: %s", item)
            continue

        try:
            if utc_timestamp(raw_timestamp) >= cutoff:
                results.append(item)
        except (ValueError, TypeError):
            logger.warning("Skipping macro event with invalid timestamp: %s", item)

    return results


def _insert_ignore_duplicates(
    model: Any,
    rows: list[dict],
    conflict_columns: list[str],
) -> int:
    """
    Insert records in bounded chunks.

    SQLite limits the number of parameters in one SQL statement. Chunking
    avoids 'too many SQL variables' for large CSVs while retaining duplicate
    protection through ON CONFLICT DO NOTHING.
    """
    inserted = 0

    with SessionLocal.begin() as session:
        for offset in range(0, len(rows), SQLITE_BATCH_SIZE):
            batch = rows[offset : offset + SQLITE_BATCH_SIZE]

            statement = (
                sqlite_insert(model)
                .values(batch)
                .on_conflict_do_nothing(index_elements=conflict_columns)
            )

            result = session.execute(statement)
            inserted += result.rowcount or 0

    return inserted


def store_macro_events(items: Iterable[dict]) -> int:
    """Normalize and store macro events, skipping duplicate source IDs."""
    rows = []

    for item in items:
        raw_timestamp = item.get("timestamp") or item.get("date")

        if not raw_timestamp:
            logger.warning("Skipping macro event without timestamp: %s", item)
            continue

        event_time = utc_timestamp(raw_timestamp)
        event_name = item.get("event") or item.get("name") or "unknown"

        source_id = str(
            item.get("id")
            or hashlib.sha256(
                f"{event_time.isoformat()}|{event_name}|{item.get('country')}".encode()
            ).hexdigest()
        )

        rows.append(
            {
                "source_id": source_id,
                "event_time": event_time,
                "event_type": str(event_name),
                "country": item.get("country"),
                "currency": item.get("currency"),
                "impact": item.get("impact"),
                "forecast": _number(item.get("forecast")),
                "actual": _number(item.get("actual")),
                "previous": _number(item.get("previous")),
                "raw_payload": json.dumps(item, default=str),
            }
        )

    if not rows:
        return 0

    return _insert_ignore_duplicates(
        MacroEvent,
        rows,
        ["source_id"],
    )


def load_trades_csv(path: str | Path) -> int:
    """
    Load a trading CSV into SQLite.

    Required columns: timestamp, account_id, pnl.
    Optional columns: simulation_id, symbol, direction, quantity, price.
    """
    source = Path(path)

    if not source.exists():
        raise FileNotFoundError(f"Trading CSV not found: {source}")

    frame = pd.read_csv(source)
    frame.columns = [column.strip().lower() for column in frame.columns]

    missing = TRADE_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            f"Trading log lacks required columns: {', '.join(sorted(missing))}"
        )

    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"],
        utc=True,
        errors="coerce",
    )
    frame["pnl"] = pd.to_numeric(frame["pnl"], errors="coerce")

    frame = frame.dropna(subset=["timestamp", "account_id", "pnl"]).copy()

    rows = []

    for record in frame.to_dict("records"):
        signature = "|".join(
            str(record.get(key, ""))
            for key in (
                "timestamp",
                "account_id",
                "simulation_id",
                "symbol",
                "direction",
                "pnl",
                "price",
                "quantity",
            )
        )

        rows.append(
            {
                "trade_time": record["timestamp"].to_pydatetime(),
                "account_id": str(record["account_id"]),
                "simulation_id": _text(record.get("simulation_id")),
                "symbol": _text(record.get("symbol")),
                "direction": _text(record.get("direction")),
                "quantity": _number(record.get("quantity")),
                "price": _number(record.get("price")),
                "pnl": float(record["pnl"]),
                "dedupe_key": hashlib.sha256(signature.encode()).hexdigest(),
                "source_file": str(source),
                "raw_payload": json.dumps(record, default=str),
            }
        )

    if not rows:
        logger.warning("No valid rows found in %s", source)
        return 0

    inserted = _insert_ignore_duplicates(
        Trade,
        rows,
        ["dedupe_key"],
    )

    logger.info(
        "Loaded %s valid rows from %s; inserted %s new trades.",
        len(rows),
        source,
        inserted,
    )

    return inserted