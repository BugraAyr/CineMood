"""
Serializd (TV "Letterboxd") integration.

Serializd has NO official public API. This module reads the same public, logged-out
JSON that a user's public profile page loads (diary / watched / watchlist), for ONE
username the user enters themself, with:
  * an honest User-Agent (no browser spoofing),
  * a small page cap and a 6-hour cache (a handful of requests per connect),
  * no login, no private data.
It is unofficial and may stop working at any time; set ENABLE_SERIALIZD=0 in .env to
turn it off. The app also lets you log/rate shows locally, so TV recommendations work
without Serializd. Not affiliated with or endorsed by Serializd.

Serializd ratings are on a 1–10 scale (half stars) and showId is the TMDB TV id.
"""
import json
import re
import time

import httpx

from . import config

BASE = "https://www.serializd.com/api/user/"
CACHE = config.CACHE_DIR / "serializd"
CACHE.mkdir(parents=True, exist_ok=True)
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{2,40}$")
MAX_PAGES = 5
TTL = 6 * 3600


async def _get(client, url):
    key = re.sub(r"[^A-Za-z0-9]+", "_", url[len(BASE):])[:150]
    f = CACHE / f"{key}.json"
    if f.exists() and time.time() - f.stat().st_mtime < TTL:
        return json.loads(f.read_text(encoding="utf-8"))
    r = await client.get(url)
    if r.status_code == 404:
        raise LookupError("user_not_found")
    if r.status_code != 200:
        raise ConnectionError(f"serializd_http_{r.status_code}")
    data = r.json()
    f.write_text(json.dumps(data), encoding="utf-8")
    return data


async def _paged(client, username, kind):
    items, page, total = [], 1, 1
    while page <= min(total, MAX_PAGES):
        d = await _get(client, f"{BASE}{username}/{kind}/{page}?sort_by=date_added_desc")
        items += d.get("items", [])
        total = d.get("totalPages", 1) or 1
        page += 1
    return items


async def fetch_user(username: str):
    if not config.ENABLE_SERIALIZD:
        raise PermissionError("serializd_disabled")
    if not USERNAME_RE.match(username or ""):
        raise ValueError("invalid_username")
    headers = {"User-Agent": config.USER_AGENT, "Accept": "application/json"}
    async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT, headers=headers, follow_redirects=True) as c:
        diary = await _get(c, f"{BASE}{username}/diary")
        watched = await _paged(c, username, "watchedpage_v2")
        try:
            watchlist = await _paged(c, username, "watchlistpage_v2")
        except Exception:
            watchlist = []

    shows = {}

    def touch(sid, name, date=None, poster=None):
        s = shows.setdefault(sid, {"tmdb_id": sid, "title": name, "rating": None, "ratings": [], "liked": False,
                                   "watched_date": None, "seasons": set(), "review": None, "source": "serializd"})
        s["title"] = s["title"] or name
        if date and (s["watched_date"] or "") < date[:10]:
            s["watched_date"] = date[:10]
        return s

    for r in diary.get("reviews", []):
        sid = r.get("showId")
        if not sid:
            continue
        s = touch(sid, r.get("showName"), r.get("backdate") or r.get("dateAdded"))
        if r.get("rating"):
            s["ratings"].append(r["rating"] / 2.0)
        if r.get("seasonName"):
            s["seasons"].add(r["seasonName"])
        if r.get("reviewText") and not r.get("containsSpoilers") and not s["review"]:
            s["review"] = r["reviewText"][:600]
    for w in watched:
        if w.get("showId"):
            touch(w["showId"], w.get("showName"), w.get("dateAdded"))
    for s in shows.values():
        s["rating"] = round(sum(s["ratings"]) / len(s["ratings"]) * 2) / 2 if s["ratings"] else None
        s["seasons"] = sorted(s["seasons"])
        s.pop("ratings")
    wl = {w["showId"]: {"tmdb_id": w["showId"], "title": w.get("showName"), "source": "serializd"}
          for w in watchlist if w.get("showId") and w["showId"] not in shows}
    return {"shows": shows, "watchlist": wl}
