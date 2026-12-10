"""
Data acquisition utilities for NYC Restaurant Inspection and Risk Analytics.

Supports historical CSV snapshots and live data retrieval from the
NYC Open Data Socrata API.
"""

from pathlib import Path
import re

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DATASET_ID = "43nn-pn8j"

API_URL = (
    f"https://data.cityofnewyork.us/resource/{DATASET_ID}.json"
)

# Minimum fields required for the planned analysis
REQUIRED_COLUMNS = {
    "camis",
    "boro",
    "cuisine_description",
    "inspection_date",
    "inspection_type",
    "violation_code",
    "critical_flag",
    "score",
    "grade",
    "grade_date",
    "record_date",
}

# Preserve identifiers as strings when loading CSV files
IDENTIFIER_DTYPES = {
    "CAMIS": "string",
    "ZIPCODE": "string",
    "PHONE": "string",
    "BUILDING": "string",
    "BIN": "string",
    "BBL": "string",
    "Census Tract": "string",
    "Community Board": "string",
    "Council District": "string",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names using lowercase snake_case."""

    df = df.copy()

    df.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower())
        .strip("_")
        for col in df.columns
    ]

    if df.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names detected after normalization."
        )

    return df


def load_local_data(file_path: str | Path) -> pd.DataFrame:
    """Load a local restaurant inspection CSV snapshot."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        dtype=IDENTIFIER_DTYPES,
        low_memory=False,
    )

    df = normalize_columns(df)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    return df


def fetch_api_data(
    max_rows: int | None = 1000,
    batch_size: int = 10000,
    where: str | None = None,
    app_token: str | None = None,
    timeout: int = 60,
) -> pd.DataFrame:
    """
    Retrieve restaurant inspection records from NYC Open Data.

    Parameters
    ----------
    max_rows:
        Maximum number of records to retrieve.
        Use None to retrieve all available matching records.

    batch_size:
        Number of records requested per API call.

    where:
        Optional Socrata filtering expression.

    app_token:
        Optional Socrata application token.

    timeout:
        Request timeout in seconds.
    """

    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive or None.")

    if not 1 <= batch_size <= 50000:
        raise ValueError(
            "batch_size must be between 1 and 50000."
        )

    batches = []
    offset = 0

    headers = {
        "Accept": "application/json"
    }

    if app_token:
        headers["X-App-Token"] = app_token

    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )

    with requests.Session() as session:

        session.mount(
            "https://",
            HTTPAdapter(max_retries=retry_strategy)
        )

        while True:

            limit = batch_size

            if max_rows is not None:

                remaining = max_rows - offset

                if remaining <= 0:
                    break

                limit = min(batch_size, remaining)

            params = {
                "$limit": limit,
                "$offset": offset,
                "$order": ":id",
            }

            if where:
                params["$where"] = where

            response = session.get(
                API_URL,
                params=params,
                headers=headers,
                timeout=timeout,
            )

            response.raise_for_status()

            records = response.json()

            if not isinstance(records, list):
                raise ValueError(
                    "Unexpected API response format."
                )

            if not records:
                break

            batch = pd.DataFrame(records)
            batches.append(batch)

            offset += len(records)

            print(f"Records retrieved: {offset:,}")

            if len(records) < limit:
                break

    if not batches:
        return pd.DataFrame()

    df = pd.concat(batches, ignore_index=True)

    return normalize_columns(df)