"""
Thin client for Leaguepedia's Cargo API (https://lol.fandom.com/api.php).

Leaguepedia is the community-maintained esports wiki that most LoL esports
tooling (including Oracle's Elixir) sources data from. It exposes a
MediaWiki "Cargo" query API that lets us pull structured tables of
historical pro games, picks/bans, rosters, and players.

This client is deliberately conservative: the public endpoint is
rate-limited and shared across everyone hitting it, so every query is
disk-cached and requests are throttled with backoff. Don't remove the
throttling to "make it faster" -- it will start returning HTTP 200s with
a `ratelimited` error body instead of data.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

API_URL = "https://lol.fandom.com/api.php"
USER_AGENT = "lol-draft-predictor/0.1 (personal research tool; contact via GitHub issues)"

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# Cargo caps `limit` at 500 rows per request; page past that with `offset`.
MAX_PAGE_SIZE = 500

# Minimum spacing between outgoing requests, regardless of cache hits.
MIN_REQUEST_INTERVAL_SEC = 1.5

_last_request_time = 0.0


class LeaguepediaError(RuntimeError):
    pass


def _cache_path(cache_key: str) -> Path:
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / f"{digest}.json"


def _throttle() -> None:
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < MIN_REQUEST_INTERVAL_SEC:
        time.sleep(MIN_REQUEST_INTERVAL_SEC - elapsed)
    _last_request_time = time.monotonic()


def _request_with_backoff(params: dict[str, Any]) -> dict[str, Any]:
    # Leaguepedia's shared public endpoint can be bursty under load from
    # other users; a lone personal machine will usually see far fewer
    # rate-limit hits than this was tuned against, but keep the budget
    # generous since a failed fetch means a stale/missing dataset.
    max_attempts = 7
    backoff = 4.0
    for attempt in range(1, max_attempts + 1):
        _throttle()
        resp = requests.get(
            API_URL,
            params=params,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            code = payload["error"].get("code", "")
            if code == "ratelimited" and attempt < max_attempts:
                time.sleep(backoff)
                backoff *= 2
                continue
            raise LeaguepediaError(f"Cargo API error: {payload['error']}")
        return payload
    raise LeaguepediaError("Cargo API: exceeded retry budget while rate-limited")


def cargoquery(
    tables: str,
    fields: str,
    where: str | None = None,
    join_on: str | None = None,
    order_by: str | None = None,
    limit: int = 500,
    cache_ttl_sec: int = 6 * 3600,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Run a Cargo query, transparently paginating past the 500-row cap.

    Returns a flat list of row dicts (already unwrapped from the
    `{"cargoquery": [{"title": {...}}]}` envelope MediaWiki uses).
    """
    cache_key = json.dumps(
        {"tables": tables, "fields": fields, "where": where, "join_on": join_on,
         "order_by": order_by, "limit": limit},
        sort_keys=True,
    )
    cache_file = _cache_path(cache_key)
    if use_cache and cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < cache_ttl_sec:
            return json.loads(cache_file.read_text())

    # Cargo renders underscored field names with spaces in the response
    # (e.g. `DateTime_UTC` comes back as the key "DateTime UTC") unless each
    # field is explicitly aliased to itself. Auto-alias every field so
    # callers can just name fields and get matching dict keys back.
    aliased_fields = ",".join(
        part if "=" in part else f"{part}={part}"
        for part in (p.strip() for p in fields.split(","))
        if part
    )

    rows: list[dict[str, Any]] = []
    offset = 0
    remaining = limit
    while remaining > 0:
        page_size = min(MAX_PAGE_SIZE, remaining)
        params = {
            "action": "cargoquery",
            "format": "json",
            "tables": tables,
            "fields": aliased_fields,
            "limit": page_size,
            "offset": offset,
        }
        if where:
            params["where"] = where
        if join_on:
            params["join_on"] = join_on
        if order_by:
            params["order_by"] = order_by

        payload = _request_with_backoff(params)
        page_rows = [entry["title"] for entry in payload.get("cargoquery", [])]
        rows.extend(page_rows)

        if len(page_rows) < page_size:
            break  # fewer rows than requested => reached the end
        offset += page_size
        remaining -= page_size

    if use_cache:
        cache_file.write_text(json.dumps(rows))
    return rows
