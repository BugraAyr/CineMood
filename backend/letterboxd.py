"""
Letterboxd integration — uses ONLY sanctioned, user-owned data channels:

 1. Public RSS feed  https://letterboxd.com/<username>/rss/
    (official feed; contains the ~50 most recent diary entries incl. rating, like and TMDB id)
 2. The user's own data export (Settings ▸ Data ▸ Export your data -> ZIP with
    ratings.csv, watched.csv, diary.csv, watchlist.csv, likes/films.csv) or a single
    exported watchlist CSV (Watchlist page ▸ Export).

No HTML scraping is done (Letterboxd's terms do not allow it). This project is not
affiliated with or endorsed by Letterboxd.
"""
import csv
import io
import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

import httpx

from . import config

PROFILE_DIR = config.CACHE_DIR / "profiles"
PROFILE_DIR.mkdir(parents=True, exist_ok=True)
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{2,40}$")


def norm_title(t):
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t.startswith(("the ", "a ", "an ")):
        t = t.split(" ", 1)[1]
    return t


def film_key(title, year):
    return f"{norm_title(title)}|{year or ''}"


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _to_float(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# RSS
# ---------------------------------------------------------------------------
async def fetch_rss(username: str):
    if not USERNAME_RE.match(username or ""):
        raise ValueError("invalid_username")
    url = f"https://letterboxd.com/{username}/rss/"
    async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT, follow_redirects=True,
                                 headers={"User-Agent": config.USER_AGENT}) as c:
        r = await c.get(url)
    if r.status_code == 404:
        raise LookupError("user_not_found")
    if r.status_code != 200:
        raise ConnectionError(f"letterboxd_http_{r.status_code}")
    return parse_rss(r.text)


def parse_rss(xml_text: str):
    root = ET.fromstring(xml_text)
    channel = root.find("channel")
    display = None
    films = []
    if channel is not None:
        t = channel.findtext("title") or ""
        display = t.replace("Letterboxd -", "").strip() or None
        for item in channel.findall("item"):
            f = {}
            for child in item:
                f[_local(child.tag)] = (child.text or "").strip()
            if not f.get("filmTitle"):
                continue  # list entries etc.
            poster = None
            m = re.search(r'<img src="([^"]+)"', f.get("description", ""))
            if m:
                poster = m.group(1)
            review = re.sub(r"<[^>]+>", " ", f.get("description", ""))
            review = re.sub(r"\s+", " ", review).strip()
            films.append({
                "title": f["filmTitle"],
                "year": _to_int(f.get("filmYear")),
                "rating": _to_float(f.get("memberRating")),
                "liked": f.get("memberLike", "").lower() == "yes",
                "rewatch": f.get("rewatch", "").lower() == "yes",
                "watched_date": f.get("watchedDate") or None,
                "tmdb_id": _to_int(f.get("movieId")),
                "lb_url": f.get("link"),
                "lb_poster": poster,
                "review": review if "review" in f.get("guid", "") and len(review) > 0 else None,
                "source": "rss", "kind": "rss",
            })
    return {"display_name": display, "films": films}


# ---------------------------------------------------------------------------
# Data export (ZIP or CSV)
# ---------------------------------------------------------------------------
def _read_csv(text):
    return list(csv.DictReader(io.StringIO(text)))


def _rows_to_films(rows, kind):
    out = []
    for r in rows:
        name = r.get("Name") or r.get("Title")
        if not name:
            continue
        out.append({
            "title": name,
            "year": _to_int(r.get("Year")),
            "rating": _to_float(r.get("Rating")) if kind in ("ratings", "diary") else None,
            "liked": kind == "likes",
            "rewatch": (r.get("Rewatch") or "").lower() == "yes",
            "watched_date": r.get("Watched Date") or (r.get("Date") if kind in ("watched", "diary") else None),
            "tmdb_id": None,
            "lb_url": r.get("Letterboxd URI"),
            "source": "export", "kind": kind,
        })
    return out


def parse_export(filename: str, content: bytes):
    """Returns {'films': [...], 'watchlist': [...], 'username': str|None}"""
    films, watchlist, username = [], [], None
    files = {}
    if filename.lower().endswith(".zip") or content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            for n in z.namelist():
                if n.lower().endswith(".csv") and "deleted" not in n.lower() and "orphaned" not in n.lower():
                    files[n.lower()] = z.read(n).decode("utf-8-sig", errors="ignore")
    else:
        files[filename.lower()] = content.decode("utf-8-sig", errors="ignore")

    for name, text in files.items():
        base = name.rsplit("/", 1)[-1]
        rows = _read_csv(text)
        if not rows:
            continue
        if base == "profile.csv":
            username = rows[0].get("Username")
        elif "likes/" in name and base == "films.csv":
            films += _rows_to_films(rows, "likes")
        elif base == "ratings.csv":
            films += _rows_to_films(rows, "ratings")
        elif base == "diary.csv":
            films += _rows_to_films(rows, "diary")
        elif base == "watched.csv":
            films += _rows_to_films(rows, "watched")
        elif "watchlist" in base:
            watchlist += _rows_to_films(rows, "watchlist")
        elif "Rating" in rows[0] and "Name" in rows[0]:   # renamed ratings export
            films += _rows_to_films(rows, "ratings")
        elif "Name" in rows[0] and "Year" in rows[0]:     # unknown list -> treat as watchlist
            watchlist += _rows_to_films(rows, "watchlist")
    return {"films": films, "watchlist": watchlist, "username": username}


# ---------------------------------------------------------------------------
# Profile store
# ---------------------------------------------------------------------------
def new_profile(pid, username=None, display_name=None):
    return {"id": pid, "username": username, "display_name": display_name or username,
            "films": {}, "watchlist": {}, "sources": [], "updated": time.time()}


def merge_films(target: dict, films: list):
    """Merge film entries into a dict keyed by title|year; newest rating wins, likes are OR-ed."""
    for f in films:
        k = film_key(f["title"], f["year"])
        cur = target.get(k)
        if cur is None:
            target[k] = dict(f)
            if f.get("rating") is not None:
                target[k]["_rating_rank"] = {"rss": 3, "ratings": 2, "local": 4}.get(f.get("kind") or f.get("source"), 1)
            continue
        for fld in ("tmdb_id", "lb_url", "lb_poster", "review"):
            if f.get(fld) and not cur.get(fld):
                cur[fld] = f[fld]
        if f.get("rating") is not None:
            # which rating is the user's current one: RSS (newest) > ratings.csv > diary (oldest snapshot)
            rank = {"rss": 3, "ratings": 2, "local": 4}.get(f.get("kind") or f.get("source"), 1)
            cur_rank = cur.get("_rating_rank", 0 if cur.get("rating") is None else 1)
            if rank > cur_rank or (rank == cur_rank and (f.get("watched_date") or "") >= (cur.get("watched_date") or "")):
                cur["rating"] = f["rating"]
                cur["_rating_rank"] = rank
        cur["liked"] = cur.get("liked") or f.get("liked")
        if (f.get("watched_date") or "") > (cur.get("watched_date") or ""):
            cur["watched_date"] = f["watched_date"]
        cur["rewatch"] = cur.get("rewatch") or f.get("rewatch")


def save_profile(p):
    from . import storage
    p["updated"] = time.time()
    path = PROFILE_DIR / f"{p['id']}.json"
    path.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
    storage.backup(path)


def load_profile(pid):
    if not re.match(r"^[A-Za-z0-9_\-]{2,60}$", pid or ""):
        return None
    f = PROFILE_DIR / f"{pid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return None
