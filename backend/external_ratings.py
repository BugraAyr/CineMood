"""
External ratings:
 - IMDb: official non-commercial dataset (title.ratings.tsv.gz) from https://datasets.imdbws.com/
   "Information courtesy of IMDb (https://www.imdb.com). Used with permission." (personal/non-commercial use only)
 - OMDb (optional, needs OMDB_API_KEY): Rotten Tomatoes + Metacritic scores.
"""
import gzip
import threading
import time

import httpx

from . import config

IMDB_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"


class IMDbRatings:
    def __init__(self):
        self.path = config.CACHE_DIR / "title.ratings.tsv.gz"
        self.data = {}
        self.ready = False

    def start_background(self):
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            fresh = self.path.exists() and time.time() - self.path.stat().st_mtime < 7 * 24 * 3600
            if not fresh and config.DOWNLOAD_IMDB_RATINGS:
                with httpx.stream("GET", IMDB_URL, timeout=60, headers={"User-Agent": config.USER_AGENT},
                                  follow_redirects=True) as r:
                    if r.status_code == 200:
                        tmp = self.path.with_suffix(".part")
                        with open(tmp, "wb") as f:
                            for chunk in r.iter_bytes():
                                f.write(chunk)
                        tmp.replace(self.path)
            if not self.path.exists():
                return
            data = {}
            with gzip.open(self.path, "rt", encoding="utf-8") as f:
                next(f)
                for line in f:
                    t, rating, votes = line.rstrip("\n").split("\t")
                    data[t] = (float(rating), int(votes))
            self.data = data
            self.ready = True
            print(f"   ✓ IMDb ratings loaded ({len(data):,} titles)")
        except Exception as e:  # network blocked etc. -> app keeps working without IMDb scores
            print(f"   ⚠ IMDb ratings unavailable: {e}")

    def get(self, imdb_id):
        if not imdb_id:
            return None
        r = self.data.get(imdb_id)
        return {"rating": r[0], "votes": r[1]} if r else None


class OMDb:
    def __init__(self, key=config.OMDB_API_KEY):
        self.key = key
        self.cache = {}

    async def get(self, client: httpx.AsyncClient, imdb_id):
        if not self.key or not imdb_id or client is None:
            return {}
        if imdb_id in self.cache:
            return self.cache[imdb_id]
        try:
            r = await client.get("https://www.omdbapi.com/", params={"i": imdb_id, "apikey": self.key})
            d = r.json() if r.status_code == 200 else {}
        except Exception:
            d = {}
        out = {}
        for item in d.get("Ratings", []):
            if item.get("Source") == "Rotten Tomatoes":
                out["rotten_tomatoes"] = item.get("Value")
            elif item.get("Source") == "Metacritic":
                out["metacritic"] = item.get("Value")
        self.cache[imdb_id] = out
        return out
