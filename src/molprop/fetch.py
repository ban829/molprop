"""Pull bioactivity records from the ChEMBL REST API.

Only the fields the pipeline needs are kept, so the raw CSV stays small enough
to inspect by eye. The API is paginated; this walks the pages with a retry on
transient failures and stops at ``data.max_records``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
PAGE_SIZE = 1000
MAX_RETRIES = 4
BACKOFF_SECONDS = 2.0

# Fields kept from each activity record.
KEEP_FIELDS = (
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "assay_chembl_id",
    "assay_type",
    "assay_description",
    "target_chembl_id",
    "document_chembl_id",
    "data_validity_comment",
    "potential_duplicate",
)


def _request_with_retry(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """GET with exponential backoff. Raises after ``MAX_RETRIES`` attempts."""
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=60,
                headers={"Accept": "application/json"},
            )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            last_error = error
            wait = BACKOFF_SECONDS * (2**attempt)
            LOGGER.warning(
                "ChEMBL request failed (attempt %d/%d): %s - retrying in %.1fs",
                attempt + 1,
                MAX_RETRIES,
                error,
                wait,
            )
            time.sleep(wait)
    raise RuntimeError(f"ChEMBL request failed after {MAX_RETRIES} attempts: {last_error}")


def iter_activities(
    target_chembl_id: str,
    activity_types: list[str] | None = None,
    standard_relation: str = "=",
    standard_units: str = "nM",
    max_records: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield activity records for a target, one page at a time."""
    activity_types = activity_types or ["IC50"]
    fetched = 0

    for activity_type in activity_types:
        offset = 0
        while True:
            params = {
                "target_chembl_id": target_chembl_id,
                "standard_type": activity_type,
                "standard_relation": standard_relation,
                "standard_units": standard_units,
                "limit": PAGE_SIZE,
                "offset": offset,
                "format": "json",
            }
            payload = _request_with_retry(f"{CHEMBL_API}/activity.json", params)
            records = payload.get("activities", [])
            if not records:
                break

            for record in records:
                yield {field: record.get(field) for field in KEEP_FIELDS}
                fetched += 1
                if max_records is not None and fetched >= max_records:
                    LOGGER.info("Reached max_records=%d", max_records)
                    return

            page_meta = payload.get("page_meta", {})
            if page_meta.get("next") is None:
                break
            offset += PAGE_SIZE
            LOGGER.info(
                "Fetched %d %s records for %s so far",
                fetched,
                activity_type,
                target_chembl_id,
            )


def fetch_activities(
    target_chembl_id: str,
    output_path: str | Path,
    activity_types: list[str] | None = None,
    standard_relation: str = "=",
    standard_units: str = "nM",
    max_records: int | None = None,
) -> pd.DataFrame:
    """Fetch activities to a CSV and return them as a DataFrame."""
    LOGGER.info("Fetching ChEMBL activities for target %s", target_chembl_id)
    records = list(
        iter_activities(
            target_chembl_id=target_chembl_id,
            activity_types=activity_types,
            standard_relation=standard_relation,
            standard_units=standard_units,
            max_records=max_records,
        )
    )
    if not records:
        raise RuntimeError(
            f"No activity records returned for {target_chembl_id}. "
            "Check the target ID and the activity_types in the config."
        )

    frame = pd.DataFrame.from_records(records)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    LOGGER.info("Wrote %d raw records to %s", len(frame), out_path)
    return frame
