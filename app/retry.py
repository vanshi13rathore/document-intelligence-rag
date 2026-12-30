"""Shared Gemini retry, quota, and wait-time helpers."""

from __future__ import annotations

import json
import re
from typing import Any

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_RETRY_WAIT_SECONDS = 120.0

_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry\s+in\s+)"
    r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m|h)(?![A-Za-z])",
    re.IGNORECASE,
)
_DURATION_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m|h)\s*$", re.IGNORECASE)
_DAILY_QUOTA_RE = re.compile(
    r"requests?\s+per\s+day|per\s*day|perday|\bdaily\b|\brpd\b",
    re.IGNORECASE,
)


def unit_to_seconds(amount: float, unit: str) -> float:
    unit = unit.lower()
    if unit == "ms":
        return amount / 1000.0
    if unit == "m":
        return amount * 60.0
    if unit == "h":
        return amount * 3600.0
    return amount


def format_wait(seconds: float) -> str:
    """Return a short, readable wait time."""
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} hours"
    if seconds >= 60:
        return f"{seconds / 60:.1f} minutes"
    return f"{seconds:.0f} seconds"


def is_retryable_error(exc: BaseException) -> bool:
    """Return True for rate-limit and temporary server errors."""
    status = getattr(exc, "code", None) or getattr(exc, "status", None)
    if isinstance(status, int) and status in RETRYABLE_STATUS:
        return True
    text = f"{exc} {getattr(exc, 'message', '')}".upper()
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "UNAVAILABLE" in text


def is_daily_quota_error(exc: BaseException) -> bool:
    """Return True when the error text or details mention a daily quota."""
    parts = [str(exc), str(getattr(exc, "message", ""))]
    for attr in ("details", "response_json", "body", "_response_json"):
        candidate = getattr(exc, attr, None)
        if candidate is None:
            continue
        if isinstance(candidate, (str, bytes)):
            try:
                candidate = json.loads(candidate)
            except (ValueError, TypeError):
                pass
        if isinstance(candidate, (dict, list, tuple)):
            try:
                parts.append(json.dumps(candidate))
            except (TypeError, ValueError):
                parts.append(str(candidate))
        else:
            parts.append(str(candidate))
    return bool(_DAILY_QUOTA_RE.search(" ".join(parts)))


def duration_to_seconds(value: Any) -> float | None:
    """Parse a duration such as ``"37s"``, ``"500ms"``, or ``"12"`` seconds."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    if isinstance(value, str):
        text = value.strip()
        match = _DURATION_RE.match(text)
        if match:
            return unit_to_seconds(float(match.group(1)), match.group(2))
        try:
            seconds = float(text)
        except ValueError:
            return None
        return seconds if seconds >= 0 else None
    return None


def find_retry_delay(data: Any) -> float | None:
    """Walk nested JSON data and return the first ``retryDelay`` value."""
    if isinstance(data, dict):
        if "retryDelay" in data:
            parsed = duration_to_seconds(data["retryDelay"])
            if parsed is not None:
                return parsed
        for value in data.values():
            found = find_retry_delay(value)
            if found is not None:
                return found
    elif isinstance(data, (list, tuple)):
        for item in data:
            found = find_retry_delay(item)
            if found is not None:
                return found
    return None


def parse_retry_delay(exc: BaseException) -> float | None:
    """Return the wait time in seconds that Gemini asked for, if present.

    Checks the ``Retry-After`` response header first, then Google RPC
    ``RetryInfo.retryDelay`` in the error details, and finally the error text.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers:
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after is not None:
            parsed = duration_to_seconds(str(retry_after))
            if parsed is not None:
                return parsed

    for attr in ("details", "response_json", "body", "_response_json"):
        candidate = getattr(exc, attr, None)
        if candidate is None:
            continue
        if isinstance(candidate, (str, bytes)):
            try:
                candidate = json.loads(candidate)
            except (ValueError, TypeError):
                continue
        found = find_retry_delay(candidate)
        if found is not None:
            return found

    text = f"{exc} {getattr(exc, 'message', '')}"
    match = _RETRY_DELAY_RE.search(text)
    if match:
        return unit_to_seconds(float(match.group(1)), match.group(2))
    return None
