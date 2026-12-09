"""Bounded HTTP retries; no partial pagination result is returned."""

from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from agile.config import Settings


class HttpClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = requests.Session()
        retry = Retry(
            total=settings.http.retries,
            backoff_factor=settings.http.backoff_seconds,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            respect_retry_after_header=True,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def get(self, url: str, params: dict | None = None) -> dict:
        response = self.session.get(url, params=params, timeout=self.settings.http.timeout_seconds)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        return payload

    def pages(self, url: str, params: dict | None = None) -> list[dict]:
        rows: list[dict] = []
        seen: set[str] = set()
        expected: int | None = None
        host = urlparse(url).netloc
        while url:
            if url in seen or urlparse(url).netloc != host:
                raise ValueError("Invalid pagination link")
            seen.add(url)
            page = self.get(url, params)
            if expected is None:
                expected = int(page["count"])
            rows.extend(page["results"])
            url, params = page["next"], None
        if len(rows) != expected:
            raise ValueError(f"Pagination incomplete: expected {expected}, got {len(rows)}")
        return rows
