"""Clients for the external APIs allowed by the problem statement."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import httpx

FRANKFURTER_BASE = "https://api.frankfurter.dev"
NOMINATIM_BASE = "https://nominatim.openstreetmap.org"
USER_AGENT = "BCF-2026-Hackathon/1.0 (educational project)"

_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _client() -> httpx.Client:
    return httpx.Client(timeout=15.0, headers={"User-Agent": USER_AGENT})


def _normalise_currency(code: str) -> str:
    code = (code or "").strip().upper()
    if not _CURRENCY_RE.match(code):
        raise ValueError(f"Invalid currency code: {code!r}")
    return code


@lru_cache(maxsize=256)
def get_exchange_rate(base: str, target: str, date: str | None = None) -> dict[str, Any]:
    """Return the exchange rate from ``base`` to ``target``.

    If ``date`` (YYYY-MM-DD) is supplied, the historical rate for that date is
    used; otherwise the latest available rate is used.
    """
    base = _normalise_currency(base)
    target = _normalise_currency(target)

    if date is not None:
        date = date.strip()
        if not _DATE_RE.match(date):
            raise ValueError(f"Invalid date: {date!r}; expected YYYY-MM-DD")
        url = f"{FRANKFURTER_BASE}/v1/{date}"
    else:
        url = f"{FRANKFURTER_BASE}/v1/latest"

    with _client() as client:
        response = client.get(url, params={"base": base, "symbols": target})
        response.raise_for_status()
        payload = response.json()

    rates = payload.get("rates") or {}
    rate = rates.get(target)
    if rate is None:
        raise ValueError(f"No rate available for {base} -> {target} on {date or 'latest'}")

    return {
        "base": base,
        "target": target,
        "date": payload.get("date"),
        "rate": float(rate),
    }


@lru_cache(maxsize=1)
def get_supported_currencies() -> dict[str, Any]:
    """Return all currency codes supported by Frankfurter and their full names."""
    with _client() as client:
        response = client.get(f"{FRANKFURTER_BASE}/v1/currencies")
        response.raise_for_status()
        payload = response.json()

    return {"count": len(payload), "currencies": payload}


@lru_cache(maxsize=128)
def get_location(place: str) -> dict[str, Any]:
    """Return the best matching latitude/longitude for a place name."""
    place = (place or "").strip()
    if not place:
        raise ValueError("Place name is empty")

    with _client() as client:
        response = client.get(
            f"{NOMINATIM_BASE}/search",
            params={"q": place, "format": "json", "limit": 1},
        )
        response.raise_for_status()
        payload = response.json()

    if not payload:
        raise ValueError(f"No location found for {place!r}")

    best = payload[0]
    return {
        "query": place,
        "display_name": best.get("display_name"),
        "lat": float(best["lat"]),
        "lon": float(best["lon"]),
    }
