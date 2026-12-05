"""
Client for the Finnish Basketball Association's results service (tulospalvelu.basket.fi), which is built on
TorneoPal. The site is a single-page app that calls a JSON API; this calls the same API the way the page does.

How it authenticates, and why nothing secret is stored here: the web page ships a client key in its own
JavaScript and sends it as the Accept header ("json/<key>") together with the page's Origin and Referer.
Every visitor's browser receives it. This client reads it from the page's JavaScript at run time rather than
keeping a copy, so no key is written to the repository, and a rotated key is picked up automatically.
The use is personal analysis at a polite rate (one request a second), cached on disk so nothing is fetched twice.

Raw responses are cached in .cache/finland/raw/ (git-ignored).
"""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from urllib.parse import urljoin

import requests

from predict_nba.finland import CACHE_DIR

BASE = "https://tulospalvelu.basket.fi"
API = "https://koripallo-api.torneopal.net/taso/rest"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"}
CACHE = CACHE_DIR / "raw"
DELAY = 1.0                       # seconds between requests
SCRAPED_PREFIX = "finland/scraped/"
SCRAPED_SEASONS = ["2022-2023", "2023-2024", "2024-2025", "2025-2026", "2026-2027"]
SCRAPED_MAX_H = 36


class TorneoPal:
    def __init__(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self._key = None
        self._last = 0.0
        self._bundles = None

    def key(self):
        """The client key, read from the page's own JavaScript (not stored)."""
        if self._key is None:
            # Look through every script the page loads: the bundle layout changes when the site is rebuilt
            # (October 2026 it moved from /js/chunk-vendors.*.js to /assets/index-*.js).
            index = self.session.get(BASE + "/", headers=UA, timeout=30).text
            # December 2026 the scripts moved to absolute CDN URLs (cdn.torneopal.net), so match any .js URL.
            scripts = re.findall(r'(?:src|href)="([^"]+\.js)"', index)
            for path in sorted(scripts, key=lambda p: ("index" not in p and "vendor" not in p, p)):
                code = self.session.get(urljoin(BASE + "/", path), headers=UA, timeout=90).text
                m = re.search(r'json/([a-z0-9]{12,})', code)
                if m:
                    self._key = m.group(1)
                    break
            if self._key is None:
                raise RuntimeError("client key not found in the results page's scripts")
        return self._key

    def scraped(self, method, params):
        """
        The same response read from the bundles the box saves to R2 (finland/scraped/<season>.json).

        Since about 3 Nov 2026 the results page signs its API requests and direct calls get 403. The jarvis box now
        opens the public pages in a real browser once a day and saves the JSON the page receives
        (~/.local/share/finland-scrape/scrape.mjs). Returns None when no bundle covers the call. A current-season
        bundle older than SCRAPED_MAX_H raises, so the daily rebuild fails visibly instead of republishing old results.
        """
        if self._bundles is None:
            from predict_nba.utils.s3_client import S3Client
            s3 = S3Client()
            self._bundles = {}
            for season in SCRAPED_SEASONS:
                body = s3.download(f"{SCRAPED_PREFIX}{season}.json")
                if body:
                    self._bundles[season] = json.loads(body)
        if method == "getCategories":
            b = self._bundles.get(params.get("season_id"))
            if not b:
                return None
            self._check_age(b)
            return {"call": {"status": "ok"}, "categories": b["categories"]}
        if method == "getMatches":
            key = f"{params.get('category_id')}!{params.get('competition_id')}"
            for b in self._bundles.values():
                if key in b["matches"]:
                    self._check_age(b)
                    return {"call": {"status": "ok"}, "matches": b["matches"][key]}
        return None

    @staticmethod
    def _check_age(bundle):
        if bundle["season"] != SCRAPED_SEASONS[-1]:
            return
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(bundle["fetched_at"].replace("Z", "+00:00"))).total_seconds() / 3600
        if age > SCRAPED_MAX_H:
            raise RuntimeError(f"scraped {bundle['season']} bundle is {age:.0f} h old; is the box scraper running?")

    def call(self, method, refresh=False, **params):
        """One API call, cached by method and parameters. Scraped bundles in R2 come first (see scraped())."""
        tag = hashlib.sha1(json.dumps([method, sorted(params.items())]).encode()).hexdigest()[:16]
        path = CACHE / f"{method}_{tag}.json"
        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))
        data = self.scraped(method, params)
        if data is not None:
            path.write_text(json.dumps({"params": params, "method": method, "data": data}), encoding="utf-8")
            return {"params": params, "method": method, "data": data}
        wait = self._last + DELAY - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            self._last = time.monotonic()
            try:
                r = self.session.get(f"{API}/{method}", params=params, timeout=40,
                                     headers={**UA, "Accept": f"json/{self.key()}", "Origin": BASE, "Referer": BASE + "/"})
                if r.status_code == 200:
                    data = r.json()
                    if str(data.get("call", {}).get("status")).lower() == "ok":
                        path.write_text(json.dumps({"params": params, "method": method, "data": data}), encoding="utf-8")
                        return {"params": params, "method": method, "data": data}
                time.sleep(2 + attempt * 3)
            except Exception:
                time.sleep(2 + attempt * 3)
        raise RuntimeError(f"{method} {params} failed after retries")
