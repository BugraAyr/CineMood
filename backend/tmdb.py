"""
Thin async TMDB v3 client with an on-disk cache.

Usage terms (personal, non-commercial): https://www.themoviedb.org/api-terms-of-use
 - The UI shows "This product uses the TMDB API but is not endorsed or certified by TMDB."
 - Watch-provider data comes from JustWatch through TMDB and is attributed to JustWatch in the UI.
 - Responses are cached locally (7 days) to keep request volume low.
"""
import asyncio
import hashlib
import json
import time

import httpx

from . import config

BASE = "https://api.themoviedb.org/3"
IMG = "https://image.tmdb.org/t/p/"


def img(path, size="w500"):
    return f"{IMG}{size}{path}" if path else None


class TMDB:
    def __init__(self, api_key=config.TMDB_API_KEY):
        self.api_key = api_key
        self.cache_dir = config.CACHE_DIR / "tmdb"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.sem = asyncio.Semaphore(config.TMDB_MAX_CONCURRENCY)
        self.client = None
        self.available = bool(api_key)
        self._mem = {}

    async def _probe(self, retries=3):
        if not self.api_key or self.client is None:
            self.available = False
            return False
        self._last_probe = time.time()
        last_err = None
        for attempt in range(retries):
            try:
                r = await self.client.get(BASE + "/configuration", params={"api_key": self.api_key})
                if r.status_code == 200:
                    data = r.json()
                    self._mem[self._key("/configuration", {})] = data
                    self.available = True
                    return True
                if r.status_code == 401:
                    print("   ⚠ TMDB API key rejected (HTTP 401)")
                    self.available = False
                    return False
                last_err = f"HTTP {r.status_code}"
            except (httpx.HTTPError, ValueError) as ex:
                last_err = f"{type(ex).__name__}: {ex}"
            if attempt + 1 < retries:
                await asyncio.sleep(0.6 * (attempt + 1))
        if last_err:
            print(f"   ⚠ TMDB check failed: {last_err}")
        self.available = False
        return False

    async def start(self):
        self.client = httpx.AsyncClient(timeout=config.HTTP_TIMEOUT, headers={"User-Agent": config.USER_AGENT})
        return await self._probe(retries=3)

    async def ensure_available(self):
        """If TMDB failed transiently at startup, automatically re-check on page refresh (throttled to every 15s)."""
        if self.available or not self.api_key or self.client is None:
            return self.available
        if time.time() - getattr(self, "_last_probe", 0) < 15:
            return False
        return await self._probe(retries=1)

    async def set_key(self, api_key: str) -> bool:
        """Validate a new TMDB v3 API key and activate it live without restarting."""
        key = (api_key or "").strip()
        if not key or self.client is None:
            return False
        try:
            r = await self.client.get(BASE + "/configuration", params={"api_key": key})
            if r.status_code != 200:
                return False
            data = r.json()
        except (httpx.HTTPError, ValueError):
            return False
        self.api_key = key
        self.available = True
        cfg_key = self._key("/configuration", {})
        self._mem[cfg_key] = data
        return True

    async def close(self):
        if self.client:
            await self.client.aclose()

    def _key(self, path, params):
        raw = path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        return hashlib.sha1(raw.encode()).hexdigest()

    async def get(self, path, ttl=config.CACHE_TTL_SECONDS, **params):
        if not self.api_key or self.client is None:
            return None
        params = {k: v for k, v in params.items() if v is not None}
        key = self._key(path, params)
        if key in self._mem:
            return self._mem[key]
        f = self.cache_dir / f"{key}.json"
        if f.exists() and time.time() - f.stat().st_mtime < ttl:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                self._mem[key] = data
                return data
            except Exception:
                pass
        async with self.sem:
            for attempt in range(3):
                try:
                    r = await self.client.get(BASE + path, params={**params, "api_key": self.api_key})
                    if r.status_code == 429:  # rate limited -> back off politely
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    if r.status_code != 200:
                        return None
                    data = r.json()
                    f.write_text(json.dumps(data), encoding="utf-8")
                    self._mem[key] = data
                    return data
                except (httpx.HTTPError, ValueError):
                    await asyncio.sleep(0.5)
            return None

    # ------------------------------------------------------------------ helpers
    async def details(self, tmdb_id, lang="en-US"):
        return await self.get(
            f"/movie/{tmdb_id}", language=lang,
            append_to_response="credits,videos,watch/providers,external_ids,keywords,release_dates",
            include_video_language=f"{lang.split('-')[0]},en,null",
        )

    async def light(self, tmdb_id, lang="en-US"):
        """Smaller payload used for ranking (runtime, genres, imdb id)."""
        return await self.get(f"/movie/{tmdb_id}", language=lang, append_to_response="external_ids,watch/providers,keywords")

    async def recommendations(self, tmdb_id, lang="en-US", page=1):
        d = await self.get(f"/movie/{tmdb_id}/recommendations", language=lang, page=page)
        return (d or {}).get("results", [])

    async def similar(self, tmdb_id, lang="en-US"):
        d = await self.get(f"/movie/{tmdb_id}/similar", language=lang, page=1)
        return (d or {}).get("results", [])

    async def discover(self, genre_ids, lang="en-US", page=1, min_votes=400, sort="vote_average.desc", genres_and=False, **extra):
        d = await self.get(
            "/discover/movie", language=lang, page=page, sort_by=sort,
            with_genres=("," if genres_and else "|").join(str(g) for g in genre_ids) if genre_ids else None,
            **{"vote_count.gte": min_votes, "include_adult": "false"}, **extra,
        )
        return (d or {}).get("results", [])

    async def trending(self, lang="en-US"):
        d = await self.get("/trending/movie/week", language=lang, ttl=6 * 3600)
        return (d or {}).get("results", [])

    async def search(self, query, year=None, lang="en-US"):
        d = await self.get("/search/movie", query=query, language=lang, include_adult="false",
                           primary_release_year=year)
        res = (d or {}).get("results", [])
        if not res and year:  # Letterboxd years sometimes differ by one from TMDB primary release
            d = await self.get("/search/movie", query=query, language=lang, include_adult="false", year=year)
            res = (d or {}).get("results", [])
        return res

    # ------------------------------------------------------------------ TV
    async def tv_details(self, tv_id, lang="en-US"):
        return await self.get(
            f"/tv/{tv_id}", language=lang,
            append_to_response="aggregate_credits,videos,watch/providers,external_ids,keywords,content_ratings",
            include_video_language=f"{lang.split('-')[0]},en,null",
        )

    async def tv_light(self, tv_id, lang="en-US"):
        return await self.get(f"/tv/{tv_id}", language=lang, append_to_response="external_ids,watch/providers,keywords")

    async def tv_recommendations(self, tv_id, lang="en-US"):
        d = await self.get(f"/tv/{tv_id}/recommendations", language=lang, page=1)
        return (d or {}).get("results", [])

    async def tv_discover(self, genre_ids, lang="en-US", page=1, min_votes=200, sort="vote_average.desc", **extra):
        d = await self.get(
            "/discover/tv", language=lang, page=page, sort_by=sort,
            with_genres="|".join(str(g) for g in genre_ids) if genre_ids else None,
            **{"vote_count.gte": min_votes}, **extra,
        )
        return (d or {}).get("results", [])

    async def tv_trending(self, lang="en-US"):
        d = await self.get("/trending/tv/week", language=lang, ttl=6 * 3600)
        return (d or {}).get("results", [])

    async def tv_search(self, query, lang="en-US"):
        d = await self.get("/search/tv", query=query, language=lang, include_adult="false")
        return (d or {}).get("results", [])

    # ------------------------------------------------------------------ people (actors & directors)
    async def person_search(self, query, lang="en-US"):
        d = await self.get("/search/person", query=query, language=lang, include_adult="false", ttl=24 * 3600)
        return (d or {}).get("results", [])

    async def person_info(self, person_id, lang="en-US"):
        return await self.get(f"/person/{int(person_id)}", language=lang, ttl=30 * 24 * 3600)

    async def person_movie_credits(self, person_id, lang="en-US"):
        return await self.get(f"/person/{int(person_id)}/movie_credits", language=lang, ttl=7 * 24 * 3600)

    async def person_tv_credits(self, person_id, lang="en-US"):
        return await self.get(f"/person/{int(person_id)}/tv_credits", language=lang, ttl=7 * 24 * 3600)

    async def keyword_ids(self, *names):
        """TMDB keyword ids for words like 'romance' or 'soccer' (cached for a month)."""
        ids = []
        for n in names:
            nl = (n or "").strip().lower()
            if not nl:
                continue
            d = await self.get("/search/keyword", query=nl, page=1, ttl=30 * 24 * 3600)
            results = (d or {}).get("results", [])[:15]
            exact = [k["id"] for k in results if (k.get("name") or "").lower() == nl]
            if exact:
                ids.extend(exact)
            else:
                # Fallback for TMDB parenthetical/compound keywords like "football (soccer)" or "basketball player"
                close = [k for k in results if nl in (k.get("name") or "").lower()]
                close.sort(key=lambda k: len(k.get("name") or ""))
                ids.extend(k["id"] for k in close[:2])
        return list(dict.fromkeys(ids))
