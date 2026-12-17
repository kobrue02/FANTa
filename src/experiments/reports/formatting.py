"""Number formatting and result reading for the reports."""

import json
from typing import Any


def fmt(v: float | None) -> str:
    """'-' for None, thousands separators from 1000, else four decimals."""
    return "-" if v is None else (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4f}")


def read_json_dict(path: str) -> dict[str, Any] | None:
    """Returns the JSON object in `path`, or None if unreadable or not an object."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None
