"""
Async recommendation service: glues the offline engine (MovieLens/SVD/TF-IDF/context)
with live data (TMDB, IMDb dataset, Letterboxd profile).
"""
import asyncio
import math
import re
from collections import Counter

import numpy as np
from scipy import sparse
import scipy.sparse.linalg  # noqa: F401

from . import letterboxd as lb
from .context import (BAD_PRIMARY, GENRE_NAME_TO_ID, TMDB_GENRE_IDS, genre_share, is_superhero, mood_fit,
                      mood_keyword_hit, mood_keyword_ids, normalize_genres, taste_genre_factor)
from .engine import Engine, pct_rank, weighted_rating
from .filters import Filters, provider_ids
from .tmdb import TMDB, img


def _year(date_str):
    try:
        return int(str(date_str)[:4])
    except (TypeError, ValueError):
        return None


import re as _re_title
_ROMAN_OR_NUM_TAIL = _re_title.compile(r"\s+(?:part\s+)?(?:[2-9]|ii|iii|iv|v|vi|vii|viii|ix|x)$", _re_title.I)


def _franchise_stem(title):
    """Coarse normalized stem so MMR avoids packing 3 sequels of the same trilogy into one list."""
    t = str(title or "").strip().lower()
    if not t:
        return ""
    for sep in (":", " - ", " – ", " — "):
        if sep in t:
            head = t.split(sep, 1)[0].strip()
            if len(head) >= 5:
                t = head
                break
    t = _ROMAN_OR_NUM_TAIL.sub("", t)
    t = _re_title.sub(r"^(the|a|an)\s+", "", t)
    t = _re_title.sub(r"[^a-z0-9\u00c0-\u024f ]+", "", t).strip()
    return t


THEME_KW_MOODS = {"cry", "mindfuck", "survival", "true_story", "dark_comedy", "crime_noir", "psych_thriller", "inspiring"}


def _sort_person_items(items, mode):
    if mode == "newest":
        return sorted(items, key=lambda c: (c.get("year") or 0, str(c.get("release_date") or c.get("first_air") or ""), c["score"]), reverse=True)
    if mode == "oldest":
        return sorted(items, key=lambda c: (c.get("year") if c.get("year") else 9999, str(c.get("release_date") or c.get("first_air") or "9999"), -c["score"]))
    if mode == "popular":
        return sorted(items, key=lambda c: (0.0 if _nan(c.get("popularity")) else float(c.get("popularity") or 0), c["score"]), reverse=True)
    return sorted(items, key=lambda c: -c["score"])


def apply_genre_override(ctx, f):
    """Genres picked in the filter are what the user explicitly wants: they replace the mood's genre rule
    (picking "Drama" while the mood is "Funny" must give dramas, not comedies). The mood still tunes the ranking."""
    ctx["chosen_genres"] = list(f.genres or [])
    if f.genres:
        ctx["mood_core"] = [g for g in ctx["boost"] if g not in f.genres]   # the mood still counts, as a tie-breaker
        ctx["boost"] = list(f.genres)
        ctx["extra"] = []
        ctx["avoid"] = [a for a in ctx["avoid"] if a not in f.genres]
        ctx["genre_override"] = True


def is_latin(text):
    """True if the text is (mostly) Latin script, i.e. readable for a TR/EN user."""
    letters = [ch for ch in str(text) if ch.isalpha()]
    return not letters or sum(ord(ch) < 0x250 for ch in letters) / len(letters) > 0.7


def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


class UserModel:
    def __init__(self):
        self.kind = "guest"
        self.name = None
        self.films = []            # dicts with tmdb_id, title, rating, liked, weight, vec
        self.watched = set()
        self.watchlist = {}        # tmdb_id -> entry
        self.taste = None          # 1 x F sparse, L2-normalised
        self.cf_vec = None
        self.n_cf = 0
        self.median_year = None
        self.genre_share = {}      # genre -> share of the user's history (empty if too small)
        self.superhero_share = None  # fraction of watched films that are superhero movies (None if history too small)

    @property
    def has_profile(self):
        return bool(self.films) or bool(self.watchlist)


class Recommender:
    def __init__(self, engine: Engine, tmdb: TMDB, imdb, omdb, llm=None):
        self.e = engine
        self.tmdb = tmdb
        self.imdb = imdb
        self.omdb = omdb
        self.llm = llm
        self.profiles = {}

    # =================================================================== profiles
    async def _resolve_entry(self, f):
        """Attach tmdb_id + light metadata to a Letterboxd film entry."""
        if f.get("tmdb_id") and f.get("meta"):
            return
        if not f.get("tmdb_id"):
            row = self.e.match_local(f["title"], f.get("year"))
            if row is not None:
                f["tmdb_id"] = int(row["tmdbId"])
            elif self.tmdb.available:
                res = await self.tmdb.search(f["title"], f.get("year"))
                if res:
                    r = res[0]
                    f["tmdb_id"] = r["id"]
                    f["meta"] = {"title": r.get("title"), "overview": r.get("overview"),
                                 "genres": [TMDB_GENRE_IDS.get(g) for g in r.get("genre_ids", []) if g in TMDB_GENRE_IDS],
                                 "poster_path": r.get("poster_path"), "year": _year(r.get("release_date")),
                                 "vote_average": r.get("vote_average")}
        if f.get("tmdb_id") and not f.get("meta") and self.e.row_by_tmdb(f["tmdb_id"]) is None and self.tmdb.available:
            d = await self.tmdb.get(f"/movie/{f['tmdb_id']}", language="en-US")
            if d:
                f["meta"] = {"title": d.get("title"), "overview": d.get("overview"),
                             "genres": [g["name"] for g in d.get("genres", [])],
                             "poster_path": d.get("poster_path"), "year": _year(d.get("release_date")),
                             "vote_average": d.get("vote_average"), "runtime": d.get("runtime")}

    async def resolve_profile(self, p):
        entries = list(p["films"].values()) + list(p["watchlist"].values())
        await asyncio.gather(*(self._resolve_entry(f) for f in entries))
        await self._sync_tv_entries(p)
        lb.save_profile(p)
        self.profiles[p["id"]] = p
        return p

    async def _sync_tv_entries(self, p):
        """Letterboxd also lists TV miniseries (Squid Game, The Queen's Gambit…). They are not movies, so the
        movie search finds nothing; look them up as TV shows and copy them into the series profile instead."""
        if not self.tmdb.available:
            return
        from . import tv as tvmod
        todo = [(f, False) for f in p["films"].values() if not f.get("tmdb_id") and not f.get("tv_checked_v2")]
        todo += [(f, True) for f in p["watchlist"].values() if not f.get("tmdb_id") and not f.get("tv_checked_v2")]
        if not todo:
            return

        async def find(f):
            res = await self.tmdb.tv_search(f["title"])
            yr = str(f.get("year") or "")
            pick = next((r for r in res if yr and (r.get("first_air_date") or "")[:4] in (yr, str(int(yr) - 1) if yr else "")), None)
            pick = pick or (res[0] if res and lb.norm_title(res[0].get("name", "")) == lb.norm_title(f["title"]) else None)
            if not pick and ":" in f["title"]:
                # single episodes are logged as "Show: Episode" (e.g. "Black Mirror: San Junipero")
                show = f["title"].split(":")[0].strip()
                res = await self.tmdb.tv_search(show)
                pick = next((r for r in res if lb.norm_title(r.get("name", "")) == lb.norm_title(show)), None)
            return pick

        found = await asyncio.gather(*(find(f) for f, _ in todo))
        tp = tvmod.load_profile(p["id"]) or {"id": p["id"], "username": None, "display_name": p.get("display_name") or p["id"],
                                              "shows": {}, "watchlist": {}, "sources": []}
        n = 0
        ep_ratings = {}
        for (f, is_wl), show in zip(todo, found):
            f["tv_checked_v2"] = True
            if not show:
                continue
            f["tv_id"] = show["id"]
            key = str(show["id"])
            if is_wl:
                tp["watchlist"].setdefault(key, {"tmdb_id": show["id"], "title": show.get("name"), "source": "letterboxd"})
            else:
                cur = tp["shows"].get(key, {"tmdb_id": show["id"], "title": show.get("name")})
                if f.get("rating") and cur.get("source") != "local":
                    ep_ratings.setdefault(key, []).append(f["rating"])
                    vals = ep_ratings[key]                       # several episodes -> average, rounded to ½
                    cur["rating"] = round(sum(vals) / len(vals) * 2) / 2
                cur.setdefault("watched_date", f.get("watched_date"))
                cur.setdefault("source", "letterboxd")
                tp["shows"][key] = cur
            n += 1
        if n:
            if "letterboxd" not in tp["sources"]:
                tp["sources"].append("letterboxd")
            tv_rec = getattr(self, "tv", None)
            if tv_rec is not None:
                await tv_rec._resolve(tp)       # fetches show metadata + saves
            else:
                tvmod.save_profile(tp)
            p["tv_profile_id"] = p["id"]

    async def connect_letterboxd(self, username):
        username = username.strip().lstrip("@")
        rss = await lb.fetch_rss(username)
        pid = username.lower()
        p = lb.load_profile(pid) or lb.new_profile(pid, username, rss["display_name"])
        p["display_name"] = rss["display_name"] or p.get("display_name") or username
        p["username"] = username
        lb.merge_films(p["films"], rss["films"])
        if "rss" not in p["sources"]:
            p["sources"].append("rss")
        return await self.resolve_profile(p)

    async def import_export(self, filename, content, profile_id=None):
        parsed = lb.parse_export(filename, content)
        pid = (profile_id or parsed["username"] or "").lower()
        if not pid:
            pid = "me"
        p = lb.load_profile(pid) or lb.new_profile(pid, parsed["username"] or profile_id)
        lb.merge_films(p["films"], parsed["films"])
        lb.merge_films(p["watchlist"], parsed["watchlist"])
        if "export" not in p["sources"]:
            p["sources"].append("export")
        return await self.resolve_profile(p)

    async def log_movie(self, pid, tmdb_id, rating=None, liked=False, status="watched"):
        """'I've seen this' from inside CineMood: stored in the profile (source=local) so the film is
        excluded from future recommendations and (if rated) feeds the taste profile."""
        p = self.get_profile(pid)
        if not p:
            raise LookupError("profile_not_found")
        tmdb_id = int(tmdb_id)
        for store in (p["films"], p["watchlist"]):
            for k in [k for k, f in store.items() if f.get("tmdb_id") == tmdb_id and (status == "remove" or store is p["watchlist"])]:
                if status == "remove" and store is p["films"] and store[k].get("source") != "local":
                    continue  # never delete Letterboxd data, only local marks
                store.pop(k)
        if status in ("watched", "watchlist"):
            row = self.e.row_by_tmdb(tmdb_id)
            if row is not None:
                title, year = row["title"], None if _nan(row["year"]) else int(row["year"])
            else:
                d = await self.tmdb.get(f"/movie/{tmdb_id}", language="en-US") if self.tmdb.available else None
                title, year = (d or {}).get("title") or str(tmdb_id), _year((d or {}).get("release_date"))
            entry = {"title": title, "year": year, "rating": rating, "liked": liked, "rewatch": False,
                     "watched_date": __import__("time").strftime("%Y-%m-%d") if status == "watched" else None,
                     "tmdb_id": tmdb_id, "lb_url": None, "source": "local"}
            target = p["films"] if status == "watched" else p["watchlist"]
            key = lb.film_key(title, year)
            if key in target and status == "watched":
                target[key].update({k: v for k, v in entry.items() if v is not None and k != "source"})
            else:
                target[key] = entry
            await self._resolve_entry(target[key])
        lb.save_profile(p)
        self.profiles[p["id"]] = p
        return p

    def get_profile(self, pid):
        if not pid:
            return None
        if pid in self.profiles:
            return self.profiles[pid]
        p = lb.load_profile(pid)
        if p:
            self.profiles[pid] = p
        return p

    def _film_vec(self, tmdb_id, meta):
        row = self.e.row_by_tmdb(tmdb_id) if tmdb_id else None
        if row is not None:
            return self.e.X[int(row.name)], row
        if meta and (meta.get("overview") or meta.get("genres")):
            return self.e.vectorize(normalize_genres(meta.get("genres") or []), meta.get("overview")), None
        return None, None

    def build_group(self, profile_ids):
        """Group recommendation ("watch together"): fuse several Letterboxd profiles.
        Taste = normalised sum of members' taste vectors (average strategy), CF vector = mean,
        watched / watchlist = union, so nobody gets a film they've already seen."""
        members = [self.build_user(pid) for pid in profile_ids if pid]
        members = [m for m in members if m.has_profile]
        if len(members) < 2:
            return members[0] if members else UserModel()
        g = UserModel()
        g.kind, g.name = "group", " + ".join(m.name or "?" for m in members)
        for m in members:
            g.films += m.films
            g.watched |= m.watched
            g.watchlist.update(m.watchlist)
        tastes = [m.taste for m in members if m.taste is not None]
        g.member_tastes = tastes
        if tastes:
            t = sum(tastes)
            n = sparse.linalg.norm(t)
            g.taste = t / n if n > 0 else None
        cfs = [m.cf_vec for m in members if m.cf_vec is not None]
        if cfs:
            g.cf_vec = (np.mean([c[0] for c in cfs], axis=0), float(np.mean([c[1] for c in cfs])))
            g.n_cf = min(m.n_cf for m in members if m.cf_vec is not None)
        years = [m.median_year for m in members if m.median_year]
        g.median_year = int(np.mean(years)) if years else None
        shs = [m.superhero_share for m in members if m.superhero_share is not None]
        g.superhero_share = float(np.mean(shs)) if shs else None
        g.films.sort(key=lambda f: -f["weight"])
        return g

    def build_user(self, profile_id=None, ml_user_id=None):
        key = None
        if profile_id:
            p = self.get_profile(profile_id)
            key = (profile_id, p.get("updated") if p else None, len(p["films"]) if p else 0, len(p["watchlist"]) if p else 0)
            cache = getattr(self, "_um_cache", {})
            if key in cache:
                return cache[key]
        um = self._build_user(profile_id, ml_user_id)
        if key:
            self._um_cache = {key: um, **{k: v for k, v in getattr(self, "_um_cache", {}).items() if k[0] != profile_id}}
        return um

    def _build_user(self, profile_id=None, ml_user_id=None):
        um = UserModel()
        e = self.e
        entries = []
        if profile_id:
            p = self.get_profile(profile_id)
            if p:
                um.kind, um.name = "letterboxd", p.get("display_name") or p.get("username")
                entries = [f for f in p["films"].values() if f.get("tmdb_id")]
                for w in p["watchlist"].values():
                    if w.get("tmdb_id"):
                        um.watchlist[int(w["tmdb_id"])] = w
        elif ml_user_id is not None:
            ur = e.ratings[e.ratings["userId"] == int(ml_user_id)]
            if len(ur):
                um.kind, um.name = "movielens", f"MovieLens #{ml_user_id}"
                for mid, r in zip(ur["movieId"], ur["rating"]):
                    if mid in e.ml_index.index:
                        row = e.catalog.loc[int(e.ml_index[mid])]
                        entries.append({"tmdb_id": int(row["tmdbId"]), "title": row["title"],
                                        "year": row["year"], "rating": float(r), "liked": False})
                um.cf_vec = e.ml_user_vector(ml_user_id)
                um.n_cf = len(ur)

        rated = [f["rating"] for f in entries if f.get("rating")]
        # Bayesian-shrunk baseline toward neutral 3.0★ (clamped to [2.5, 3.6]): prevents 1-rating profiles from
        # zeroing out (r - mean == 0) and prevents selective raters from getting negative weights on 4★/4.5★ favourites
        mean = float(np.clip((sum(rated) + 8 * 3.0) / (len(rated) + 8), 2.5, 3.6)) if rated else 3.0
        std = max(float(np.std(rated)) if len(rated) > 4 else 0.75, 0.5)
        vecs, weights, years, ml_pairs = [], [], [], []
        for f in entries:
            tid = int(f["tmdb_id"])
            um.watched.add(tid)
            vec, row = self._film_vec(tid, f.get("meta"))
            r = f.get("rating")
            if r:
                w = float(np.clip((r - mean) / std, -1.5, 1.5))
                if f.get("liked"):
                    w += 0.3
            else:
                w = 0.6 if f.get("liked") else 0.15   # liked-but-unrated = mild positive, not a top favourite
            if row is not None and r:
                ml_pairs.append((int(row["movieId"]), r))
            y = f.get("year") or (f.get("meta") or {}).get("year")
            if y and not _nan(y):
                years.append(int(y))
            if vec is not None and abs(w) > 1e-6:
                vecs.append(vec)
                weights.append(w)
                um.films.append({"tmdb_id": tid, "title": f.get("title"), "rating": r, "liked": f.get("liked"),
                                 "weight": w, "vec": vec})
        wl_w = min(0.15, 2.0 / max(1, len(um.watchlist))) if um.watchlist else 0.0
        for tid, w in um.watchlist.items():
            vec, _ = self._film_vec(tid, w.get("meta"))
            if vec is not None:
                vecs.append(vec)
                weights.append(wl_w)
        if vecs:
            M = sparse.vstack(vecs)
            t = sparse.csr_matrix(np.asarray(M.T @ np.array(weights)).reshape(1, -1))
            n = sparse.linalg.norm(t)
            um.taste = t / n if n > 0 else None
        if um.kind == "letterboxd" and len(ml_pairs) >= 3:
            um.cf_vec = e.fold_in(ml_pairs)
            um.n_cf = len(ml_pairs)
        um.median_year = int(np.median(years)) if years else None
        gl = []
        sh_cnt = 0
        for f in entries:
            row = e.row_by_tmdb(int(f["tmdb_id"]))
            gl.append(list(row["genre_list"]) if row is not None else normalize_genres((f.get("meta") or {}).get("genres") or []))
            kw = list(row["kw"]) if row is not None else []
            if is_superhero(f.get("title"), kw):
                sh_cnt += 1
        um.genre_share = genre_share(gl)
        um.superhero_share = (sh_cnt / len(entries)) if len(entries) >= 15 else None
        um.films.sort(key=lambda f: -f["weight"])
        return um

    # =================================================================== candidates
    def _cand_from_row(self, i, row):
        return {"tmdb_id": int(row["tmdbId"]), "row": int(i), "title": row["title"],
                "year": None if _nan(row["year"]) else int(row["year"]), "genres": row["genre_list"],
                "overview": row["overview"] if isinstance(row["overview"], str) else "",
                "runtime": None if _nan(row["runtime"]) else float(row["runtime"]),
                "poster_path": row["poster_path"] if isinstance(row["poster_path"], str) else None,
                "backdrop_path": None, "vote_average": row["vote_average"], "vote_count": row["vote_count"],
                "popularity": row["popularity"], "imdb_id": row["imdb"], "sources": {"catalog"}, "seeds": [],
                "countries": row["countries"], "lang": row["original_language"],
                "kw": row["kw"]}

    def _cand_from_tmdb(self, r, source, seed=None):
        row = self.e.row_by_tmdb(r["id"])
        if row is not None:
            c = self._cand_from_row(row.name, row)
            c["poster_path"] = r.get("poster_path") or c["poster_path"]
            c["backdrop_path"] = r.get("backdrop_path")
            c["vote_average"], c["vote_count"] = r.get("vote_average"), r.get("vote_count")
            c["popularity"] = r.get("popularity")
        else:
            gids = r.get("genre_ids") or [g["id"] for g in r.get("genres", [])]
            c = {"tmdb_id": r["id"], "row": None, "title": r.get("title"), "year": _year(r.get("release_date")),
                 "genres": [TMDB_GENRE_IDS[g] for g in gids if g in TMDB_GENRE_IDS],
                 "overview": r.get("overview") or "", "runtime": r.get("runtime"),
                 "poster_path": r.get("poster_path"), "backdrop_path": r.get("backdrop_path"),
                 "vote_average": r.get("vote_average"), "vote_count": r.get("vote_count"),
                 "popularity": r.get("popularity"), "imdb_id": None, "sources": set(), "seeds": [],
                 "countries": r.get("origin_country") or [x["iso_3166_1"] for x in r.get("production_countries", [])] or None,
                 "lang": r.get("original_language")}
        c["release_date"] = r.get("release_date")
        c["sources"].add(source)
        if seed:
            c["seeds"].append(seed)
        return c

    def _watchlist_candidates(self, um):
        out = []
        for tid, w in um.watchlist.items():
            m = w.get("meta") or {}
            row = self.e.row_by_tmdb(tid)
            if row is not None:
                c = self._cand_from_row(row.name, row)
            else:
                c = {"tmdb_id": tid, "row": None, "title": m.get("title") or w["title"], "year": m.get("year") or w.get("year"),
                     "genres": normalize_genres(m.get("genres") or []), "overview": m.get("overview") or "",
                     "runtime": m.get("runtime"), "poster_path": m.get("poster_path"), "backdrop_path": None,
                     "vote_average": m.get("vote_average"), "vote_count": 500, "popularity": 10, "imdb_id": None,
                     "sources": set(), "seeds": []}
            c["sources"].add("watchlist")
            out.append(c)
        return out

    async def resolve_person_names(self, f: Filters):
        ids = list(dict.fromkeys((f.actors or []) + (f.directors or [])))
        provided = {str(k): str(v).strip() for k, v in (f.person_names or {}).items() if v}
        out = {pid: provided[str(pid)] for pid in ids if str(pid) in provided}
        missing = [pid for pid in ids if pid not in out]
        if missing and self.tmdb.available:
            infos = await asyncio.gather(*(self.tmdb.person_info(pid) for pid in missing))
            for pid, info in zip(missing, infos):
                out[pid] = (info or {}).get("name") or f"#{pid}"
        for pid in missing:
            out.setdefault(pid, f"#{pid}")
        return out

    async def _person_movie_pool(self, f: Filters, lang="en-US"):
        """Exact filmography lookup for selected actors and/or directors via TMDB /person/{id}/movie_credits."""
        if not f.people_active or not self.tmdb.available:
            return None
        names = await self.resolve_person_names(f)
        uniq_ids = list(dict.fromkeys(f.actors + f.directors))
        raw_credits = await asyncio.gather(*(self.tmdb.person_movie_credits(pid, "en-US") for pid in uniq_ids))
        by_id = dict(zip(uniq_ids, raw_credits))
        loc_map = {}
        if lang and not lang.startswith("en"):
            loc_credits = await asyncio.gather(*(self.tmdb.person_movie_credits(pid, lang) for pid in uniq_ids))
            for cr_l in loc_credits:
                for r_l in ((cr_l or {}).get("cast") or []) + ((cr_l or {}).get("crew") or []):
                    if r_l.get("id") and r_l["id"] not in loc_map:
                        loc_map[int(r_l["id"])] = r_l
        want_doc = "Documentary" in (f.genres or []) or f.person_scope == "all"
        all_scope = f.person_scope == "all"

        per_sets = []
        actor_hits = {}     # tid -> list[(name, order)]
        director_hits = {}  # tid -> list[name]
        raw_movies = {}     # tid -> tmdb movie dict

        for aid in f.actors:
            cr = by_id.get(aid) or {}
            tids = set()
            best_order = {}
            for r in cr.get("cast") or []:
                if r.get("adult") or not r.get("id"):
                    continue
                ch = (r.get("character") or "").strip().lower()
                if "archive footage" in ch or (not all_scope and "uncredited" in ch):
                    continue
                gids = r.get("genre_ids") or []
                if 99 in gids and any(tok in ch for tok in ("self", "himself", "herself")) and not ("Documentary" in (f.genres or [])):
                    continue
                if not want_doc and 99 in gids and (not ch or any(tok in ch for tok in ("narrator", "host"))):
                    continue
                tid = int(r["id"])
                tids.add(tid)
                ord_val = int(r.get("order")) if isinstance(r.get("order"), int) else 99
                if tid not in best_order or ord_val < best_order[tid]:
                    best_order[tid] = ord_val
                if tid not in raw_movies or (r.get("vote_count") or 0) > (raw_movies[tid].get("vote_count") or 0):
                    raw_movies[tid] = r
            per_sets.append(tids)
            for tid, ord_val in best_order.items():
                actor_hits.setdefault(tid, []).append((names[aid], ord_val))

        for did in f.directors:
            cr = by_id.get(did) or {}
            tids = set()
            for r in cr.get("crew") or []:
                if r.get("adult") or not r.get("id"):
                    continue
                if (r.get("job") or "") not in ("Director", "Co-Director"):
                    continue
                tid = int(r["id"])
                tids.add(tid)
                if tid not in raw_movies or (r.get("vote_count") or 0) > (raw_movies[tid].get("vote_count") or 0):
                    raw_movies[tid] = r
            per_sets.append(tids)
            for tid in tids:
                if names[did] not in director_hits.setdefault(tid, []):
                    director_hits[tid].append(names[did])

        if not per_sets:
            return {}
        valid = set.intersection(*per_sets) if f.people_mode == "all" else set.union(*per_sets)
        out = {}
        for tid in valid:
            acts = sorted(actor_hits.get(tid, []), key=lambda x: x[1])
            dirs = director_hits.get(tid, [])
            rl = loc_map.get(tid) or {}
            out[tid] = {
                "raw": raw_movies[tid],
                "loc_title": rl.get("title"),
                "loc_orig": rl.get("original_title"),
                "loc_overview": rl.get("overview"),
                "loc_poster": rl.get("poster_path"),
                "picked_actors": acts,
                "picked_directors": dirs,
                "match_count": len(acts) + len(dirs),
            }
        return out

    async def _external_candidates(self, um: UserModel, ctx, lang, f: Filters, rnd=0):
        """rnd = how many times "recommend different" was pressed: each round digs into deeper TMDB pages,
        so the pool never runs dry while already-shown films are being excluded."""
        if not self.tmdb.available:
            return []
        tasks, meta = [], []
        seeds = [x for x in um.films if x["weight"] > 0]
        seeds = (seeds[12 * rnd:12 * rnd + 12] or seeds[:12]) if rnd else seeds[:12]   # more favourite seeds -> stronger personalisation
        if f.only_watchlist:
            seeds = []
        for x in seeds:
            tasks.append(self.tmdb.recommendations(x["tmdb_id"], page=1 + (rnd % 2)))
            meta.append(("tmdb_rec", x["title"]))
        if f.only_watchlist:
            return self._watchlist_candidates(um)
        src_genres = f.genres or ctx["boost"]
        gids = [GENRE_NAME_TO_ID[g] for g in src_genres if g in GENRE_NAME_TO_ID]
        if not f.genres:
            gids = gids[:4]
        extra = f.tmdb_params()
        if f.exclude_genres:
            extra["without_genres"] = ",".join(str(GENRE_NAME_TO_ID[g]) for g in f.exclude_genres if g in GENRE_NAME_TO_ID)
        mv = 15 if (f.runtime_mode == "short" or f.providers) else (25 if f.countries else (100 if f.active else 300))
        k = 5 if (f.active or ctx["boost"]) else 3
        # every "recommend different" round digs deeper but KEEPS the earlier pages (cached), so titles that were
        # on page 1 but not shown yet are never lost; capped at 15 pages
        for page in range(1, min(k * (rnd + 1), 15) + 1):
            tasks.append(self.tmdb.discover(gids, page=page, min_votes=mv, **extra))
            meta.append(("discover", None))
        for page in range(1, min(2 * (rnd + 1), 8) + 1):  # popularity order = a different slice of the same filters
            tasks.append(self.tmdb.discover(gids, page=page, min_votes=mv, sort="popularity.desc", **extra))
            meta.append(("discover", None))
        if ctx.get("discovery") == "gems":
            for page in (1, 2):
                tasks.append(self.tmdb.discover(gids, page=page, min_votes=150,
                                                **{**extra, "vote_count.lte": 2500, "vote_average.gte": max(7.0, f.min_rating or 0)}))
                meta.append(("discover", None))
        if f.genres and len(f.genres) >= 2:
            # multi-genre filter: explicitly fetch films carrying ALL chosen genres together too
            and_gids = [GENRE_NAME_TO_ID[g] for g in f.genres if g in GENRE_NAME_TO_ID][:3]
            if len(and_gids) >= 2:
                for page in range(1, min(3 * (rnd + 1), 8) + 1):
                    tasks.append(self.tmdb.discover(and_gids, page=page, min_votes=max(10, mv // 2), genres_and=True, **extra))
                    meta.append(("discover", None))
        if f.genres and ctx.get("mood_core"):
            # genre filter + mood: also fetch films that are BOTH (e.g. Drama AND Comedy = comedy-dramas)
            both = [GENRE_NAME_TO_ID[g] for g in f.genres if g in GENRE_NAME_TO_ID][:2]
            for mg in ctx["mood_core"][:2]:
                if mg in GENRE_NAME_TO_ID and both:
                    for page in range(1, min(2 * (rnd + 1), 8) + 1):
                        tasks.append(self.tmdb.discover(both + [GENRE_NAME_TO_ID[mg]], page=page, min_votes=max(10, mv // 2),
                                                        genres_and=True, **extra))
                        meta.append(("discover", None))
        kids = mood_keyword_ids(ctx.get("effective_mood"))
        if kids:
            # films that really deliver the mood: genre + "feel" keywords (grief / slapstick / haunted house ...)
            kgids = gids if f.genres else ([GENRE_NAME_TO_ID["Drama"]] if ctx["effective_mood"] in ("sad", "cry") else gids)
            kw = {**extra, "with_keywords": "|".join(str(x) for x in kids)}
            for page in range(1, min(3 * (rnd + 1), 12) + 1):
                tasks.append(self.tmdb.discover(kgids, page=page, min_votes=max(10, mv // 2), **kw))
                meta.append(("moodkw", None))
            for page in range(1, min(2 * (rnd + 1), 6) + 1):
                tasks.append(self.tmdb.discover(kgids, page=page, min_votes=max(10, mv // 2), sort="popularity.desc", **kw))
                meta.append(("moodkw", None))
        recent = dict(extra)
        recent.setdefault("primary_release_date.gte", "2019-01-01")
        tasks.append(self.tmdb.discover(gids, sort="popularity.desc", min_votes=max(10, mv // 2), **recent))
        meta.append(("discover", None))
        if not f.active:
            tasks.append(self.tmdb.trending())
            meta.append(("trending", None))
        results = await asyncio.gather(*tasks)
        out = []
        for (src, seed), res in zip(meta, results):
            for r in res or []:
                if r.get("adult"):
                    continue
                c = self._cand_from_tmdb(r, "discover" if src == "moodkw" else src, seed)
                if src == "moodkw":
                    c["mood_kw"] = True
                    src = "discover"
                if src == "discover":
                    c["filter_ok"] = True      # TMDB already applied runtime / country / provider filters to this query
                if src == "discover" and f.providers:
                    c["provider_ids"] = list(f.providers)   # discover already filtered by these services in this region
                out.append(c)
        out += self._watchlist_candidates(um)
        return out

    # =================================================================== scoring
    def effective_rating(self, c):
        """Most trustworthy 0–10 rating we have: IMDb (>=1000 votes) > TMDB (>=150 votes) > None.
        New releases often have an inflated TMDB score from a handful of votes."""
        im = self.imdb.get(c.get("imdb_id")) if c.get("imdb_id") else None
        if im and im["votes"] >= 1000:
            return im["rating"]
        va = c.get("vote_average")
        if not _nan(va) and va is not None and (c.get("vote_count") or 0) >= 150:
            return float(va)
        thin_tmdb = float(va) if (not _nan(va) and va is not None and (c.get("vote_count") or 0) >= 20) else None
        if im and thin_tmdb is not None:
            return min(im["rating"], thin_tmdb)   # two weak signals that disagree -> be conservative
        if im:
            return im["rating"]
        return thin_tmdb              # few votes, but a clearly low score is still a warning sign

    def match_percent(self, finals, pool):
        """Match % = how high the film ranks in the whole scored pool, capped by its real quality,
        so a weak film can never show a 95% match."""
        scores = np.array([c["score"] for c in pool])
        out = []
        for c in finals:
            pct = float((scores <= c["score"]).mean()) if len(scores) else 1.0
            m = 60 + 38 * pct
            eff = self.effective_rating(c)
            if eff is not None:
                m = min(m, 72 if eff < 6.0 else 80 if eff < 6.5 else 88 if eff < 7.0 else 99)
            out.append(int(round(m)))
        return out

    def _score(self, cands, um: UserModel, ctx):
        e = self.e
        n = len(cands)
        vecs = [e.X[c["row"]] if c["row"] is not None else e.vectorize(c["genres"], c["overview"]) for c in cands]
        V = sparse.vstack(vecs).tocsr()
        quality = pct_rank(weighted_rating([c["vote_average"] for c in cands], [c["vote_count"] for c in cands]))
        pop = pct_rank([math.log1p(c["popularity"] or 0) if not _nan(c["popularity"]) else 0 for c in cands])
        ext = pct_rank([min(len(c["seeds"]), 3) / 3 + (0.15 if "discover" in c["sources"] else 0) for c in cands])
        seed_sig = pct_rank([min(len(c["seeds"]), 4) / 4 for c in cands])

        pplan = ctx.get("prompt_plan")
        if um.has_profile and um.taste is not None and not pplan:
            cb_raw = np.asarray((V @ um.taste.T).todense()).ravel()
            cb = pct_rank(cb_raw)
            if getattr(um, "member_tastes", None):   # group: average + least-misery aggregation
                per = np.vstack([pct_rank(np.asarray((V @ t.T).todense()).ravel()) for t in um.member_tastes])
                cb = 0.5 * per.mean(axis=0) + 0.5 * per.min(axis=0)
            rows = np.array([c["row"] if c["row"] is not None else 0 for c in cands])
            cf_raw = e.cf_predict_rows(rows, um.cf_vec)
            cf_raw[[c["row"] is None for c in cands]] = np.nan
            # for newer TMDB films outside the MovieLens matrix, fall back to personal taste (cb) rather than flat 0.5
            cf_valid = pct_rank(np.nan_to_num(cf_raw, nan=np.nanmean(cf_raw) if np.isfinite(cf_raw).any() else 3))
            cf = np.where(np.isnan(cf_raw), cb, cf_valid)
            conf = min(1.0, um.n_cf / 25) if um.cf_vec is not None else 0.0
            w_cf, w_cb = 0.28 * conf, 0.39 + 0.28 * (1 - conf)
            base = w_cf * cf + w_cb * cb + 0.16 * seed_sig + 0.15 * quality + 0.02 * pop
        else:
            cb_raw = np.zeros(n)
            cf_raw = np.full(n, np.nan)
            cf = np.full(n, 0.5)
            base = 0.6 * quality + 0.25 * pop + 0.15 * ext

        pos = [f for f in um.films[:60] if f["weight"] > 0][:40]
        sim_pos = np.asarray((V @ sparse.vstack([f["vec"] for f in pos]).T).todense()) if pos else None
        # "not interested" feedback: films very similar to the ones you dismissed sink
        dis = ctx.get("dislike")
        sim_dis = pct_rank(np.asarray((V @ dis.T).todense()).ravel()) if dis is not None else np.zeros(n)
        pvec = ctx.get("prompt_vec")
        sim_prompt_raw = np.asarray((V @ pvec.T).todense()).ravel() if pvec is not None else np.zeros(n)
        sim_prompt = pct_rank(sim_prompt_raw) if pvec is not None else np.zeros(n)
        finals, reasons_all = [], []
        for k, c in enumerate(cands):
            reasons = []
            b = base[k]
            in_wl = c["tmdb_id"] in um.watchlist or "watchlist" in c["sources"]
            if in_wl:
                b += 0.04
                reasons.append(("watchlist", None))
            if not pplan and um.median_year and c["year"]:
                b *= 1 - 0.12 * min(1, abs(c["year"] - um.median_year) / 30)
            eff = self.effective_rating(c)
            if not (in_wl and ctx.get("only_watchlist")) and eff is not None:  # poorly / mediocrity-rated films sink smoothly
                if eff < 6.0:
                    b *= 0.35
                elif eff < 7.0:
                    b *= 0.65 + 0.35 * (eff - 6.0)
            if not pplan and set(c["genres"] or []) and set(c["genres"]) <= {"Music", "Documentary"}:
                b *= 0.75                                 # concert films / docs only when they really fit
            mult, ctx_reasons = (1.0, []) if pplan else e.context.score(ctx, c["genres"], c["runtime"], c["year"])
            final = b * mult
            if not pplan:
                final *= taste_genre_factor(getattr(um, "genre_share", None), c["genres"], ctx.get("chosen_genres", ()))
                # superhero / comic-book franchise gate: if the user rarely watches superhero films, don't flood their list
                sh_share = getattr(um, "superhero_share", None)
                if sh_share is not None and sh_share < 0.04 and is_superhero(c.get("title"), c.get("kw")):
                    final *= 0.55
            mood = ctx.get("effective_mood")
            strong_kw = {"sad", "cry", "angry", "mindfuck", "survival", "true_story", "dark_comedy", "psych_thriller", "crime_noir", "inspiring"}
            if mood in ("scifi_epic", "epic") and is_superhero(c.get("title"), c.get("kw")):
                final *= 0.55
            if mood_keyword_ids(mood):   # keywords show the film really delivers the mood (e.g. "cry" = makes you cry)
                if c.get("mood_kw") or mood_keyword_hit(mood, c.get("kw")):
                    final *= 1.85 if mood in ("cry", "survival", "true_story", "mindfuck") else (1.55 if mood in strong_kw else 1.3)
                    ctx_reasons = [("tearjerker", None) if mood in ("sad", "cry") else ("mood_kw", mood)] + ctx_reasons
                else:
                    final *= 0.55 if mood in ("cry", "true_story", "survival", "mindfuck") else (0.76 if mood in strong_kw else 0.92)
            rec_idx = ctx.get("recent_idx") or {}
            if c["tmdb_id"] in rec_idx:
                total_r = max(1, len(rec_idx) - 1)
                age = (len(rec_idx) - 1 - rec_idx[c["tmdb_id"]]) / total_r   # 0.0 = most recent, 1.0 = oldest
                final *= 0.25 + 0.60 * age                                   # newest -> 0.25x, oldest -> 0.85x
            if sim_dis[k] > 0.7:       # the 30 % most similar to dismissed films lose up to 35 %
                final *= 1 - 0.35 * (sim_dis[k] - 0.7) / 0.3
            disc = ctx.get("discovery", "balanced")
            if disc == "gems":          # hidden gems: well rated but not mainstream
                final *= 1.2 - 0.7 * pop[k]
                if quality[k] > 0.6 and pop[k] < 0.5:
                    ctx_reasons = ctx_reasons + [("gem", None)]
            elif disc == "popular":
                final *= 0.7 + 0.6 * pop[k]
            if ctx.get("seed"):         # "recommend again": deterministic per (seed, film) jitter -> a fresh mix
                jitter = 1 + 0.22 * float(np.random.default_rng((int(ctx["seed"]) * 1000003 + c["tmdb_id"]) % (2**32)).standard_normal())
                final *= max(0.55, min(1.55, jitter))
            # explanations ------------------------------------------------
            if not pplan:
                if sim_pos is not None and cb_raw[k] > 0:
                    j = int(np.argmax(sim_pos[k]))
                    if sim_pos[k, j] > 0.12:
                        reasons.append(("because", pos[j]["title"]))
                if c["seeds"] and not any(r[0] == "because" for r in reasons):
                    reasons.append(("tmdb_rec", c["seeds"][0]))
                if not np.isnan(cf_raw[k]) and cf[k] > 0.8 and cf_raw[k] >= 3.8:
                    reasons.append(("cf", round(float(cf_raw[k]), 1)))
                reasons += ctx_reasons
                dirs = getattr(um, "directors", None) or {}
                hit = max(((dirs[d], d) for d in c.get("directors") or [] if d in dirs), default=None)
                if hit:
                    final *= 1 + 0.2 * hit[0]
                    if not c.get("picked_directors"):
                        reasons.insert(0, ("director", hit[1]))
            if c.get("picked_actors") and not c.get("picked_directors"):
                min_ord = min(o for _, o in c["picked_actors"])
                final *= 1.06 if min_ord <= 5 else (0.92 if min_ord <= 12 else 0.68)
            if c.get("person_matches", 0) >= 2:
                final *= 1.45 * (1 + 0.12 * (c["person_matches"] - 2))
            if c.get("picked_actors"):
                reasons.insert(0, ("picked_actor", ", ".join(a for a, _ in c["picked_actors"][:2])))
            if c.get("picked_directors"):
                reasons.insert(0, ("picked_director", ", ".join(c["picked_directors"][:2])))
            if pplan:
                pkws = set(pplan.get("keywords") or [])
                pgenres = set(pplan.get("genres") or [])
                kw_hit = bool(c.get("prompt_kw")) or (bool(pkws) and any(str(k).lower() in pkws for k in (c.get("kw") or [])))
                if c.get("prompt_seed"):
                    final *= 5.0
                    c["prompt_tier"] = 1
                    c["prompt_hit"] = True
                    reasons.insert(0, ("prompt_match", pplan["reason_label"]))
                elif c.get("prompt_primary_kw"):
                    final *= 2.4
                    c["prompt_tier"] = 2
                    c["prompt_hit"] = True
                    reasons.insert(0, ("prompt_match", pplan["reason_label"]))
                elif kw_hit:
                    genre_ok = (not pgenres) or bool(set(c["genres"]) & pgenres)
                    final *= 1.55 if genre_ok else 0.70
                    c["prompt_tier"] = 3 if genre_ok else 4
                    c["prompt_hit"] = genre_ok
                    if genre_ok:
                        reasons.insert(0, ("prompt_match", pplan["reason_label"]))
                elif sim_prompt_raw[k] >= 0.16 and ((not pgenres) or bool(set(c["genres"]) & pgenres)):
                    final *= 1.0 + 0.50 * sim_prompt[k]
                    c["prompt_tier"] = 3
                    c["prompt_hit"] = True
                    reasons.insert(0, ("prompt_match", pplan["reason_label"]))
                else:
                    final *= 0.35
                    c["prompt_tier"] = 4
                    c["prompt_hit"] = False
            if ctx.get("rewatch_fallback") and c["tmdb_id"] in um.watched:
                reasons.append(("rewatch_pick", None))
            if quality[k] > 0.9:
                reasons.append(("acclaimed", None))
            if "trending" in c["sources"]:
                reasons.append(("trending", None))
            c["score"] = float(final)
            c["pred_rating"] = None if np.isnan(cf_raw[k]) else round(float(cf_raw[k]), 2)
            c["_vec"] = V[k]
            reasons_all.append(reasons)
            c["reasons"] = reasons
            finals.append(final)
        return np.array(finals)

    @staticmethod
    def _mood_gate(cands, ctx, n, soft=False):
        """Hard guarantee: with a mood picked, only films that really fit it are shown
        (a core genre, and not a primary genre that contradicts the mood), unless that leaves too few."""
        if not ctx["boost"]:
            return cands
        bad = set() if ctx.get("genre_override") else BAD_PRIMARY.get(ctx["effective_mood"], set())
        avoid = set(ctx["avoid"])
        tiers = [
            [c for c in cands if mood_fit(ctx, c["genres"]) >= 0.75 and (c["genres"] or [None])[0] not in bad
             and not set(c["genres"]) & avoid],
            [c for c in cands if mood_fit(ctx, c["genres"]) > 0 and (c["genres"] or [None])[0] not in bad
             and not set(c["genres"]) & avoid],
            [c for c in cands if mood_fit(ctx, c["genres"]) > 0],
        ]
        chosen_g = set(ctx.get("chosen_genres") or [])
        if len(chosen_g) >= 2:
            t_pool = tiers[0] if len(tiers[0]) >= n else tiers[1]
            multi = [c for c in t_pool if len(set(c["genres"] or []) & chosen_g) >= min(2, len(chosen_g))]
            if len(multi) >= n:
                return multi
            if len(multi) >= 3:
                m_ids = {c["tmdb_id"] for c in multi}
                rest = sorted([c for c in t_pool if c["tmdb_id"] not in m_ids], key=lambda c: -c["score"])[: n - len(multi)]
                return multi + rest
        mc = set(ctx.get("mood_core") or []) if ctx.get("genre_override") else set()
        if mc:
            # genre filter + mood: films that fit both come first (Drama + funny -> comedy-dramas)
            t = tiers[0] if len(tiers[0]) >= n else tiers[1]
            both = [c for c in t if set(c["genres"] or []) & mc]
            if len(both) >= n:
                return both
            if len(both) >= max(3, n // 3):
                rest = sorted([c for c in t if c not in both], key=lambda c: -c["score"])[: n - len(both)]
                return both + rest
        for t in tiers[:2]:
            if len(t) >= n:
                eff_m = ctx.get("effective_mood")
                if not soft and not ctx.get("genre_override") and eff_m in THEME_KW_MOODS:
                    kw_only = [c for c in t if c.get("mood_kw") or mood_keyword_hit(eff_m, c.get("kw"))]
                    if len(kw_only) >= n:
                        return kw_only
                    if len(kw_only) >= max(4, n // 3):
                        kw_ids = {c["tmdb_id"] for c in kw_only}
                        rest = sorted([c for c in t if c["tmdb_id"] not in kw_ids], key=lambda c: -c["score"])[: n - len(kw_only)]
                        return kw_only + rest
                return t
        if soft:
            # when constrained to a chosen actor/director's filmography, show mood matches first,
            # but fall back to their best remaining titles if they have very few films in this mood
            if len(tiers[1]) >= 3:
                return tiers[1]
            ordered = list(tiers[1])
            seen_ids = {c["tmdb_id"] for c in ordered}
            for pool_tier in (tiers[2], sorted(cands, key=lambda c: -c["score"])):
                for c in pool_tier:
                    if c["tmdb_id"] not in seen_ids:
                        ordered.append(c)
                        seen_ids.add(c["tmdb_id"])
                if len(ordered) >= min(n, len(cands)):
                    break
            return ordered
        # never pad with films whose main genre contradicts the mood (e.g. a drama for "funny"):
        # a shorter list is better than a wrong one
        return tiers[1]

    @staticmethod
    def _cap_watchlist(cands, n, in_wl, share=0.15):
        """A big watchlist must not dominate normal discovery: at most ~15 % of the results
        (2–3 films out of 19) come from it unless there are not enough other films."""
        cap = max(1, int(round(n * share)))
        ranked = sorted(cands, key=lambda c: -c["score"])
        wl = [c for c in ranked if in_wl(c)]
        other = [c for c in ranked if not in_wl(c)]
        if len(other) + cap >= n:
            keep = wl[:cap] + other
        else:
            keep = wl[:n - len(other)] + other
        return sorted(keep, key=lambda c: -c["score"])

    @staticmethod
    def _mmr(cands, n, lam=0.8, diversify_franchises=True):
        if not cands:
            return []
        pool = sorted(cands, key=lambda c: -c["score"])[: max(n * 4, 40)]
        top = pool[0]["score"] or 1
        M = sparse.vstack([c["_vec"] for c in pool]).tocsr()
        S = np.asarray((M @ M.T).todense())
        rel = np.array([c["score"] / top for c in pool])
        stems = [_franchise_stem(c.get("title")) for c in pool] if diversify_franchises else [""] * len(pool)
        stem_counts = Counter()
        if stems[0]:
            stem_counts[stems[0]] += 1
        chosen = [0]
        maxsim = S[0].copy()
        left = set(range(1, len(pool)))
        while left and len(chosen) < n:
            idx = np.array(sorted(left))
            vals = lam * rel[idx] - (1 - lam) * maxsim[idx]
            if diversify_franchises:
                pen = np.array([0.38 * stem_counts[stems[i]] if stems[i] and stem_counts[stems[i]] else 0.0 for i in idx])
                vals = vals - pen
            j = int(idx[int(np.argmax(vals))])
            chosen.append(j)
            left.discard(j)
            if stems[j]:
                stem_counts[stems[j]] += 1
            maxsim = np.maximum(maxsim, S[j])
        return [pool[i] for i in chosen]

    async def _prompt_candidates(self, plan, f: Filters, rnd=0):
        """Resolve LLM seed titles + TMDB keyword discovery + seed recommendation graph for a free-text prompt."""
        if not plan:
            return []
        out = []
        seed_ids = []
        if self.tmdb.available:
            # 1) Resolve LLM-suggested seed titles on TMDB (parse optional "(YYYY)" so e.g. "Hustle (2022)" never matches "Kung Fu Hustle"!)
            parsed_seeds = []
            for raw_t in (plan.get("seed_titles") or [])[:18]:
                ym = re.search(r"\((\d{4})\)\s*$", raw_t)
                s_yr = int(ym.group(1)) if ym else None
                s_title = raw_t[:ym.start()].strip() if ym else raw_t.strip()
                if s_title:
                    parsed_seeds.append((s_title, s_yr))
            searches = await asyncio.gather(*(self.tmdb.search(t, year=yr) for t, yr in parsed_seeds))
            for (s_title, s_yr), res in zip(parsed_seeds, searches):
                if res:
                    r = res[0]
                    if r.get("adult"):
                        continue
                    c = self._cand_from_tmdb(r, "discover")
                    c["prompt_seed"] = True
                    out.append(c)
                    seed_ids.append((r["id"], r.get("title")))
            # 2) Expand candidate pool via PRIMARY TMDB keyword (most specific) + seed recommendations
            tasks, meta = [], []
            for sid, stitle in seed_ids[:5]:
                tasks.append(self.tmdb.recommendations(sid, page=1 + (rnd % 2)))
                meta.append(("pseed_rec", stitle))
            if plan.get("keywords"):
                # Keep only specific topic keywords (skip decade/era words like '1990s' already handled by year_from/year_to)
                topic_kws = [k for k in plan["keywords"][:2] if not re.match(r"^(?:19|20)?\d0s$|^nostalgia$|^sports$|^drama$|^comedy$", k)]
                if not topic_kws:
                    topic_kws = plan["keywords"][:1]
                primary_kids = await self.tmdb.keyword_ids(*topic_kws)
                if primary_kids:
                    extra = f.tmdb_params()
                    if f.exclude_genres:
                        extra["without_genres"] = ",".join(str(GENRE_NAME_TO_ID[g]) for g in f.exclude_genres if g in GENRE_NAME_TO_ID)
                    gids = [GENRE_NAME_TO_ID[g] for g in (f.genres or []) if g in GENRE_NAME_TO_ID][:3]
                    kw_extra = {**extra, "with_keywords": "|".join(str(x) for x in primary_kids[:4])}
                    for page in range(1, min(4 * (rnd + 1), 8) + 1):
                        tasks.append(self.tmdb.discover(gids, page=page, min_votes=20, **kw_extra))
                        meta.append(("pkw_primary", None))
                    tasks.append(self.tmdb.discover(gids, page=1, min_votes=20, sort="popularity.desc", **kw_extra))
                    meta.append(("pkw_primary", None))
            if tasks:
                results = await asyncio.gather(*tasks)
                for (src, seed), res in zip(meta, results):
                    for r in res or []:
                        if r.get("adult"):
                            continue
                        c = self._cand_from_tmdb(r, "discover", seed if src == "pseed_rec" else None)
                        if src == "pkw_primary":
                            c["prompt_primary_kw"] = True
                            c["prompt_kw"] = True
                            c["filter_ok"] = True
                            if f.providers:
                                c["provider_ids"] = list(f.providers)
                        elif src == "pseed_rec":
                            c["prompt_kw"] = True
                        out.append(c)
        else:
            # Offline fallback: resolve seed titles against local catalog
            for title in (plan.get("seed_titles") or [])[:10]:
                row = self.e.match_local(title, None)
                if row is None:
                    df_m = self.e.search_local(title, limit=1)
                    row = df_m.iloc[0] if len(df_m) else None
                if row is not None:
                    c = self._cand_from_row(int(row.name), row)
                    c["prompt_seed"] = True
                    out.append(c)
        return out

    async def recommend(self, profile_id=None, ml_user_id=None, mood="normal", strategy="match", device="desktop",
                        companion="alone", hour=20, weekday=6, month=1, n=20, lang="en-US", region="TR",
                        exclude=(), filters: Filters = None, partner_id=None, weather=None,
                        discovery="balanced", seed=None, round_=0, disliked=(), recent=(), prompt=None):
        e = self.e
        f = filters or Filters()
        f.region = region
        prompt_text = (prompt or "").strip()
        prompt_plan = None
        if prompt_text:
            from .llm import heuristic_plan
            prompt_plan = await self.llm.plan(prompt_text, media="movie", lang=lang) if self.llm else heuristic_plan(prompt_text, "movie", lang)
            if prompt_plan:
                # Apply LLM-extracted constraints ONLY where the user hasn't set an explicit filter
                if not f.countries and prompt_plan.get("countries"):
                    f.countries = list(prompt_plan["countries"])
                if not f.year_from and prompt_plan.get("year_from"):
                    f.year_from = prompt_plan["year_from"]
                if not f.year_to and prompt_plan.get("year_to"):
                    f.year_to = prompt_plan["year_to"]
                if f.runtime_mode == "any" and not f.max_runtime and prompt_plan.get("max_runtime"):
                    f.max_runtime = prompt_plan["max_runtime"]
                if not f.exclude_genres and prompt_plan.get("exclude_genres"):
                    f.exclude_genres = [g for g in prompt_plan["exclude_genres"] if g not in (f.genres or [])]
        all_person_mode = bool(f.people_active and f.person_scope == "all")
        um = self.build_group([profile_id, partner_id]) if partner_id else self.build_user(profile_id, ml_user_id)
        # When a free-text prompt is active, let the prompt's seeds/keywords drive ranking without mood_gate fighting them
        req_mood = prompt_plan["mood"] if (prompt_plan and not prompt_plan.get("seed_titles")) else ("normal" if prompt_plan else mood)
        eff_req_mood = req_mood if (not all_person_mode or f.person_sort == "score") else "normal"
        ctx = e.context.build(eff_req_mood, strategy, device, companion, hour, weekday, month, weather)
        ctx["discovery"], ctx["seed"], ctx["only_watchlist"] = discovery, (None if all_person_mode else seed), f.only_watchlist
        if prompt_plan:
            ctx["prompt_plan"] = prompt_plan
            ctx["prompt_vec"] = e.vectorize(prompt_plan.get("genres") or [],
                                            f"{prompt_plan.get('summary', '')} {' '.join(prompt_plan.get('keywords') or [])}",
                                            prompt_plan.get("keywords") or [])
        apply_genre_override(ctx, f)
        recent_list = [] if f.people_active else [int(x) for x in list(recent)[-80:]]
        ctx["recent"] = set(recent_list)
        ctx["recent_idx"] = {tid: i for i, tid in enumerate(recent_list)}
        base_excl = set() if all_person_mode else set(int(x) for x in exclude)
        excl = set() if all_person_mode else (base_excl | um.watched)
        rnd = max(0, min(int(round_ or 0), 10))           # "recommend different" round

        person_pool = await self._person_movie_pool(f, lang=lang)
        watched_hidden = 0
        if person_pool is not None:
            today_check = __import__("datetime").date.today()
            released_pool_ids = {
                tid for tid, pi in person_pool.items()
                if not (_year(pi["raw"].get("release_date")) and _year(pi["raw"].get("release_date")) > today_check.year)
                and not (pi["raw"].get("release_date") and pi["raw"].get("release_date") > today_check.isoformat())
            }
            if not all_person_mode:
                watched_hidden = sum(1 for tid in released_pool_ids if tid in um.watched and tid not in base_excl)
                if not any(tid not in excl for tid in released_pool_ids) and any(tid not in base_excl for tid in released_pool_ids):
                    excl = base_excl
                    watched_hidden = 0
                    ctx["rewatch_fallback"] = True
            else:
                n = min(max(n, len(released_pool_ids), 20), 180)

        # ---- 1) catalog pool (vectorised pre-ranking)
        cat = e.catalog
        if f.only_watchlist:
            mask = cat["tmdbId"].isin(list(um.watchlist)) & ~cat["tmdbId"].isin(excl)
        elif person_pool is not None:
            mask = cat["tmdbId"].isin(list(person_pool.keys())) & ~cat["tmdbId"].isin(excl)
        else:
            mask = (~cat["tmdbId"].isin(excl)) & (cat["vote_count"].fillna(0) >= 30)
        if f.only_watchlist and person_pool is not None:
            mask &= cat["tmdbId"].isin(list(person_pool.keys()))
        if f.active:
            if not hasattr(self, "_cat_records"):
                self._cat_records = [{"genres": g, "year": None if _nan(y) else int(y), "vote_average": v,
                                      "countries": cs, "lang": l, "runtime": None if _nan(r) else r}
                                     for g, y, v, cs, l, r in zip(cat["genre_list"], cat["year"], cat["vote_average"],
                                                                 cat["countries"], cat["original_language"], cat["runtime"])]
            mask &= np.array([f.check(rec, strict=False) for rec in self._cat_records])
        if ctx["boost"]:   # mood picked: pre-select only catalog films that really fit it
            if not hasattr(self, "_cat_genres"):
                self._cat_genres = list(cat["genre_list"])
            bad = set() if ctx.get("genre_override") else BAD_PRIMARY.get(ctx["effective_mood"], set())
            avoid = set(ctx["avoid"])
            mm = np.array([mood_fit(ctx, g) > 0 and (g or [None])[0] not in bad and not set(g) & avoid
                           for g in self._cat_genres])
            if (mask.to_numpy() & mm).sum() >= 150:
                mask &= mm
        idx = np.where(mask.to_numpy())[0]
        q = weighted_rating(cat["vote_average"].to_numpy()[idx], cat["vote_count"].to_numpy()[idx])
        pre = pct_rank(q)
        if um.taste is not None:
            if getattr(um, "member_tastes", None):
                per = np.vstack([pct_rank(np.asarray((e.X[idx] @ t.T).todense()).ravel()) for t in um.member_tastes])
                cbp = 0.5 * per.mean(axis=0) + 0.5 * per.min(axis=0)
            else:
                cbp = pct_rank(np.asarray((e.X[idx] @ um.taste.T).todense()).ravel())
            pre = 0.6 * cbp + 0.25 * pre
            if um.cf_vec is not None:
                cfp = e.cf_predict_rows(idx, um.cf_vec)
                pre += 0.15 * np.where(np.isnan(cfp), 0.5, pct_rank(np.nan_to_num(cfp, nan=3)))
        top = idx[np.argsort(-pre)[:500]]
        pool = {}
        for i in top:
            c = self._cand_from_row(i, cat.loc[i])
            if person_pool is not None and c["tmdb_id"] in person_pool:
                pinfo = person_pool[c["tmdb_id"]]
                c["picked_actors"] = pinfo["picked_actors"]
                c["picked_directors"] = pinfo["picked_directors"]
                c["person_matches"] = pinfo["match_count"]
                for lk in ("loc_title", "loc_orig", "loc_overview", "loc_poster"):
                    if pinfo.get(lk):
                        c[lk] = pinfo[lk]
            m, _ = e.context.score(ctx, c["genres"], c["runtime"], c["year"])
            c["_pre"] = m * pre[np.where(idx == i)[0][0]]
            if mood_keyword_hit(ctx.get("effective_mood"), c.get("kw")):
                c["_pre"] *= 1.65 if ctx.get("effective_mood") in ("cry", "true_story", "survival", "mindfuck") else 1.4
            pool[c["tmdb_id"]] = c
        pool = dict(sorted(pool.items(), key=lambda kv: -kv[1]["_pre"])[:(300 if (f.active or rnd) else 160)])

        # ---- 2) live TMDB pool  (short films / small countries / one service / chosen person have far fewer votes)
        min_votes = (0 if all_person_mode else 1) if person_pool is not None else (5 if f.providers else (10 if (f.runtime_mode == "short" or f.countries) else 50))
        if person_pool is not None:
            ext_cands = []
            wl_cands = {c["tmdb_id"]: c for c in self._watchlist_candidates(um)}
            target_ids = (set(wl_cands.keys()) & set(person_pool.keys())) if f.only_watchlist else set(person_pool.keys())
            for tid in target_ids:
                pinfo = person_pool[tid]
                c = self._cand_from_tmdb(pinfo["raw"], "watchlist" if tid in wl_cands else "discover")
                if tid in wl_cands:
                    c["sources"].add("watchlist")
                c["picked_actors"] = pinfo["picked_actors"]
                c["picked_directors"] = pinfo["picked_directors"]
                c["person_matches"] = pinfo["match_count"]
                for lk in ("loc_title", "loc_orig", "loc_overview", "loc_poster"):
                    if pinfo.get(lk):
                        c[lk] = pinfo[lk]
                ext_cands.append(c)
        else:
            if prompt_plan and not f.only_watchlist:
                ext_cands = await self._prompt_candidates(prompt_plan, f, rnd)
            else:
                ext_cands = await self._external_candidates(um, ctx, lang, f, rnd)
        for c in ext_cands:
            if c["tmdb_id"] in excl or not f.check(c):
                continue
            # items from unfiltered sources (seed recommendations, trending) with unknown runtime / country
            # would crowd out the filtered discover results -> skip them when such a filter is active
            if person_pool is None and not c.get("filter_ok") and not c.get("prompt_seed") and not c.get("prompt_kw") and c["row"] is None and "watchlist" not in c["sources"] and (
                    (f.runtime_mode != "any" and c["runtime"] is None) or (f.countries and not c.get("countries"))):
                continue
            if c["tmdb_id"] in pool:
                pool[c["tmdb_id"]]["sources"] |= c["sources"]
                pool[c["tmdb_id"]]["seeds"] += c["seeds"]
                pool[c["tmdb_id"]]["mood_kw"] = pool[c["tmdb_id"]].get("mood_kw") or c.get("mood_kw", False)
                pool[c["tmdb_id"]]["prompt_seed"] = pool[c["tmdb_id"]].get("prompt_seed") or c.get("prompt_seed", False)
                pool[c["tmdb_id"]]["prompt_primary_kw"] = pool[c["tmdb_id"]].get("prompt_primary_kw") or c.get("prompt_primary_kw", False)
                pool[c["tmdb_id"]]["prompt_kw"] = pool[c["tmdb_id"]].get("prompt_kw") or c.get("prompt_kw", False)
                if c.get("filter_ok"):
                    pool[c["tmdb_id"]]["filter_ok"] = True
                if c.get("provider_ids") and pool[c["tmdb_id"]].get("provider_ids") is None:
                    pool[c["tmdb_id"]]["provider_ids"] = c["provider_ids"]
                for k in ("poster_path", "backdrop_path"):
                    pool[c["tmdb_id"]][k] = pool[c["tmdb_id"]][k] or c[k]
                for k in ("picked_actors", "picked_directors", "person_matches", "loc_title", "loc_orig", "loc_overview", "loc_poster"):
                    if c.get(k) and not pool[c["tmdb_id"]].get(k):
                        pool[c["tmdb_id"]][k] = c[k]
            elif (c["vote_count"] or 0) >= min_votes or "watchlist" in c["sources"] or person_pool is not None or c.get("prompt_seed"):
                pool[c["tmdb_id"]] = c
        today = __import__("datetime").date.today()
        this_year, today_s = today.year, today.isoformat()
        cands = [c for c in pool.values() if f.check(c) and not (c["year"] and c["year"] > this_year)
                 and not (c.get("release_date") and c["release_date"] > today_s)
                 and not ("trending" in c["sources"] and len(c["sources"]) == 1 and um.has_profile
                          and (c["vote_count"] or 0) < 300)]
        if not cands:
            ctx_empty = {k: v for k, v in ctx.items() if k not in ("dislike", "recent", "recent_idx", "prompt_vec", "prompt_plan")}
            res_empty = {"items": [], "context": ctx_empty, "user": self._user_summary(um)}
            if prompt_plan:
                res_empty["prompt_plan"] = {
                    "summary": prompt_plan["summary"],
                    "reason_label": prompt_plan["reason_label"],
                    "source": prompt_plan["source"],
                    "keywords": prompt_plan["keywords"],
                }
            if person_pool is not None:
                res_empty["person_stats"] = {"total": watched_hidden, "shown": 0, "watched_hidden": watched_hidden, "scope": f.person_scope}
            return res_empty

        # ---- 3) score, fetch runtimes for the best external ones, re-score
        ctx["dislike"] = None if all_person_mode else await self._dislike_vector(disliked)
        self._score(cands, um, ctx)
        if f.providers and self.tmdb.available:
            # prioritise TMDB discover candidates already known to be on the chosen streaming services
            verified = sorted([c for c in cands if c.get("provider_ids") is not None or c.get("filter_ok")], key=lambda c: -c["score"])
            unverified = sorted([c for c in cands if c.get("provider_ids") is None and not c.get("filter_ok")], key=lambda c: -c["score"])
            best = verified[:200] + unverified[:max(50, 250 - min(len(verified), 200))]
        else:
            cap_best = 260 if (f.countries or f.people_active or f.runtime_mode != "any" or f.min_rating or prompt_plan) else 180
            best = sorted(cands, key=lambda c: -c["score"])[:cap_best]
        strict_detail_needed = bool(f.countries or f.providers or f.runtime_mode != "any")
        need = [c for c in best if c["runtime"] is None or c["imdb_id"] is None or (f.countries and not c.get("countries"))
                or (f.providers and c.get("provider_ids") is None)]
        if all_person_mode and not strict_detail_needed and len(need) > 24:
            need = need[:24]
        if need and self.tmdb.available:
            details = await asyncio.gather(*(self.tmdb.light(c["tmdb_id"]) for c in need))
            for c, d in zip(need, details):
                if d:
                    c["provider_ids"] = provider_ids(d, region)
            for c, d in zip(need, details):
                if d:
                    c["runtime"] = d.get("runtime") or c["runtime"]
                    c["imdb_id"] = (d.get("external_ids") or {}).get("imdb_id") or d.get("imdb_id") or c["imdb_id"]
                    if not c["genres"]:
                        c["genres"] = [g["name"] for g in d.get("genres", [])]
                    c["countries"] = [x["iso_3166_1"] for x in d.get("production_countries", [])] or c.get("countries")
                    c["lang"] = d.get("original_language") or c.get("lang")
                    kws = [k["name"] for k in (d.get("keywords") or {}).get("keywords", [])]
                    if kws:
                        c["kw"] = kws
        if self.tmdb.available and um.has_profile and not f.directors and not prompt_plan:
            # favourite directors: credits of the strongest candidates vs. directors of the films you rated highest
            await self._user_directors(um)
            if um.directors:
                top = sorted(best, key=lambda c: -c["score"])[:(30 if all_person_mode else 80)]
                credits = await asyncio.gather(*(self.tmdb.get(f"/movie/{c['tmdb_id']}/credits") for c in top))
                for c, cr in zip(top, credits):
                    c["directors"] = [x["name"] for x in (cr or {}).get("crew", []) if x.get("job") == "Director"]
        if self.tmdb.available:
            self._score(best, um, ctx)
        strict_chk = self.tmdb.available and (not all_person_mode or strict_detail_needed)
        best = [c for c in best if f.check(c, strict=strict_chk)]
        if not all_person_mode:
            # hard floor: clearly weak films are never shown (unless only_watchlist) - fewer results beat bad ones
            rating_floor = 4.8 if f.people_active else 6.0
            floored = [c for c in best if (self.effective_rating(c) or 7) >= rating_floor
                       or (f.only_watchlist and ("watchlist" in c["sources"] or c["tmdb_id"] in um.watchlist))]
            best = floored if (floored or not f.people_active) else best
        if f.min_rating:
            best = [c for c in best if (self.effective_rating(c) or c["vote_average"] or 0) >= f.min_rating]
        prompt_gated = False
        if prompt_plan and not all_person_mode:
            t1 = sorted([c for c in best if c.get("prompt_tier") == 1], key=lambda c: -c["score"])
            t2 = sorted([c for c in best if c.get("prompt_tier") == 2], key=lambda c: -c["score"])
            t3 = sorted([c for c in best if c.get("prompt_tier") == 3], key=lambda c: -c["score"])
            # Guarantee ONLY genuine theme matches (t1 seeds + t2 primary-keyword topic hits) appear — never pad with unrelated t3 recs
            strong = t1 + t2
            if strong:
                if t1 and t2:
                    t2_max = max(c["score"] for c in t2)
                    t1_min = min(c["score"] for c in t1)
                    if t1_min <= t2_max:
                        lift = (t2_max / max(t1_min, 1e-6)) * 1.15
                        for c in t1:
                            c["score"] *= lift
                best = strong
                prompt_gated = True
            elif exclude:
                # On "more / reroll", when all genuine prompt matches have been shown, return empty so UI cleanly reshuffles
                best = []
                prompt_gated = True
            elif t3:
                best = t3
                prompt_gated = True
        if not all_person_mode and not prompt_gated:
            best = self._mood_gate(best, ctx, n, soft=bool(f.people_active or prompt_plan))
        if not f.only_watchlist and not f.people_active:
            best = self._cap_watchlist(best, n, lambda c: c["tmdb_id"] in um.watchlist or "watchlist" in c["sources"])
        if all_person_mode:
            final = _sort_person_items(best, f.person_sort)[:n]
        else:
            final = self._mmr(best, n, diversify_franchises=not f.people_active)
            if len(final) >= 2 and (self.effective_rating(final[0]) or 7.0) < 7.0:
                for idx_swap in range(1, min(5, len(final))):
                    if (self.effective_rating(final[idx_swap]) or 0) >= 7.0 and final[idx_swap]["score"] >= 0.80 * final[0]["score"]:
                        final[0], final[idx_swap] = final[idx_swap], final[0]
                        break

        # ---- 4) localised enrichment
        items = await asyncio.gather(*(
            self._card(c, lang, region, fast=(all_person_mode and idx_c >= 24))
            for idx_c, c in enumerate(final)
        ))
        user_ratings = {}
        if profile_id:
            p_obj = self.get_profile(profile_id)
            if p_obj:
                user_ratings = {int(ef["tmdb_id"]): ef.get("rating") for ef in p_obj["films"].values() if ef.get("tmdb_id")}
        elif um.films:
            user_ratings = {int(ef["tmdb_id"]): ef.get("rating") for ef in um.films if ef.get("tmdb_id") and ef.get("rating")}
        for it, m in zip(items, self.match_percent(final, best)):
            it["match"] = m
            if it["tmdb_id"] in um.watched:
                it["watched"] = True
                if user_ratings.get(it["tmdb_id"]):
                    it["rating"] = user_ratings[it["tmdb_id"]]
        ctx_clean = {k: v for k, v in ctx.items() if k not in ("dislike", "recent", "recent_idx", "prompt_vec", "prompt_plan")}
        out_payload = {"items": items, "context": ctx_clean, "user": self._user_summary(um)}
        if prompt_plan:
            out_payload["prompt_plan"] = {
                "summary": prompt_plan["summary"],
                "reason_label": prompt_plan["reason_label"],
                "source": prompt_plan["source"],
                "keywords": prompt_plan["keywords"],
            }
        if person_pool is not None:
            total_avail = len(best) if all_person_mode else (len(best) + watched_hidden)
            out_payload["person_stats"] = {
                "total": total_avail,
                "shown": len(items),
                "watched_hidden": 0 if all_person_mode else watched_hidden,
                "scope": f.person_scope,
            }
        return out_payload

    async def _user_directors(self, um):
        """Directors of the films the user rated highest (needs >=2 loved films or one 5-star)."""
        if getattr(um, "directors", None) is not None:
            return
        um.directors = {}
        loved = [f for f in um.films if f["weight"] >= 0.6 and f.get("tmdb_id")][:70]
        if not loved:
            return
        credits = await asyncio.gather(*(self.tmdb.get(f"/movie/{f['tmdb_id']}/credits") for f in loved))
        score, count = {}, {}
        for f, cr in zip(loved, credits):
            for x in (cr or {}).get("crew", []):
                if x.get("job") == "Director":
                    score[x["name"]] = score.get(x["name"], 0) + f["weight"]
                    count[x["name"]] = count.get(x["name"], 0) + 1
        keep = {d: v for d, v in score.items() if count[d] >= 2 or v >= 1.2}
        top = max(keep.values(), default=1)
        um.directors = {d: v / top for d, v in keep.items()}

    async def _dislike_vector(self, disliked):
        """Centroid of the films the user marked "not interested" (last 40)."""
        vecs = []
        ids = [int(x) for x in list(disliked)[-40:]]
        ext = []
        for tid in ids:
            row = self.e.row_by_tmdb(tid)
            if row is not None:
                vecs.append(self.e.X[int(row.name)])
            elif self.tmdb.available:
                ext.append(tid)
        if ext:
            for d in await asyncio.gather(*(self.tmdb.light(t) for t in ext)):
                if d:
                    vecs.append(self.e.vectorize([g["name"] for g in d.get("genres", [])], d.get("overview")))
        if not vecs:
            return None
        t = sparse.csr_matrix(np.asarray(sparse.vstack(vecs).mean(axis=0)))
        nrm = sparse.linalg.norm(t)
        return t / nrm if nrm > 0 else None

    def _user_summary(self, um):
        return {"kind": um.kind, "name": um.name, "films": len(um.watched), "watchlist": len(um.watchlist),
                "cf_ratings": um.n_cf, "median_year": um.median_year}

    # =================================================================== presentation
    @staticmethod
    def _providers(d, region):
        wp = ((d or {}).get("watch/providers") or {}).get("results", {}).get(region) or {}
        def conv(lst):
            return [{"name": p["provider_name"], "logo": img(p.get("logo_path"), "w92"), "id": p["provider_id"]}
                    for p in sorted(lst or [], key=lambda x: x.get("display_priority", 99))]
        return {"link": wp.get("link"), "flatrate": conv(wp.get("flatrate")), "rent": conv(wp.get("rent")),
                "buy": conv(wp.get("buy")), "free": conv((wp.get("free") or []) + (wp.get("ads") or []))}

    async def _card(self, c, lang, region, fast=False):
        d = (await self.tmdb.light(c["tmdb_id"], lang)) if (self.tmdb.available and not fast) else None
        imdb_id = c.get("imdb_id") or ((d or {}).get("external_ids") or {}).get("imdb_id")
        raw_title = (d or {}).get("title") or c.get("loc_title") or c["title"] or ""
        orig_title = (d or {}).get("original_title") or c.get("loc_orig")
        title = raw_title.strip("\u200e\u200f\u202a\u202c ")
        if not lang.startswith("en") and orig_title and title == orig_title and not is_latin(title):
            if c.get("title") and is_latin(c["title"]):
                title = c["title"]
            elif self.tmdb.available and not fast:
                en = await self.tmdb.light(c["tmdb_id"], "en-US")   # no Turkish title -> English instead of 千と千尋…
                title = (en or {}).get("title") or title
        return {
            "tmdb_id": c["tmdb_id"], "title": title, "year": c["year"],
            "original_title": orig_title,
            "overview": (d or {}).get("overview") or c.get("loc_overview") or c["overview"],
            "genres": c["genres"], "runtime": c["runtime"],
            "poster": img((d or {}).get("poster_path") or c.get("loc_poster") or c["poster_path"], "w500"),
            "backdrop": img((d or {}).get("backdrop_path") or c.get("backdrop_path"), "w1280"),
            "tmdb_rating": round(float(c["vote_average"]), 1) if not _nan(c["vote_average"]) else None,
            "imdb": self.imdb.get(imdb_id), "imdb_id": imdb_id,
            "pred_rating": c.get("pred_rating"), "score": round(c["score"], 4),
            "reasons": [{"code": k, "value": v} for k, v in c["reasons"]][:4],
            "providers": self._providers(d, region) if d else None,
            "sources": sorted(c["sources"]),
        }

    async def movie_details(self, tmdb_id, lang="en-US", region="TR", profile_id=None):
        tmdb_id = int(tmdb_id)
        row = self.e.row_by_tmdb(tmdb_id)
        d = await self.tmdb.details(tmdb_id, lang) if self.tmdb.available else None
        if d and not d.get("overview") and lang != "en-US":
            en = await self.tmdb.get(f"/movie/{tmdb_id}", language="en-US")
            d["overview"] = (en or {}).get("overview")
        if d is None and row is None:
            return None
        out = {"tmdb_id": tmdb_id, "tmdb_available": d is not None}
        if d:
            credits = d.get("credits") or {}
            vids = [v for v in (d.get("videos") or {}).get("results", []) if v.get("site") == "YouTube"]
            vids.sort(key=lambda v: (v.get("type") != "Trailer", not v.get("official"), -(v.get("size") or 0),
                                     v.get("iso_639_1") not in (lang[:2], "en")))
            imdb_id = (d.get("external_ids") or {}).get("imdb_id") or d.get("imdb_id")
            cert = None
            for rd in (d.get("release_dates") or {}).get("results", []):
                if rd.get("iso_3166_1") in (region, "US"):
                    for x in rd.get("release_dates", []):
                        if x.get("certification"):
                            cert = x["certification"]
                            break
                if cert and rd.get("iso_3166_1") == region:
                    break
            out.update({
                "title": d.get("title"), "original_title": d.get("original_title"), "tagline": d.get("tagline"),
                "overview": d.get("overview"), "year": _year(d.get("release_date")), "release_date": d.get("release_date"),
                "runtime": d.get("runtime"), "genres": [g["name"] for g in d.get("genres", [])],
                "poster": img(d.get("poster_path"), "w500"), "backdrop": img(d.get("backdrop_path"), "original"),
                "tmdb_rating": round(d.get("vote_average") or 0, 1), "tmdb_votes": d.get("vote_count"),
                "imdb_id": imdb_id, "certification": cert,
                "budget": d.get("budget"), "revenue": d.get("revenue"),
                "languages": [l.get("english_name") for l in d.get("spoken_languages", [])],
                "countries": [c.get("name") for c in d.get("production_countries", [])],
                "companies": [c.get("name") for c in d.get("production_companies", [])][:4],
                "keywords": [k["name"] for k in (d.get("keywords") or {}).get("keywords", [])][:14],
                "directors": [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"],
                "director_list": [{"id": c.get("id"), "name": c["name"], "photo": img(c.get("profile_path"), "w185")}
                                  for c in credits.get("crew", []) if c.get("job") == "Director"],
                "writers": list(dict.fromkeys(c["name"] for c in credits.get("crew", [])
                                              if c.get("department") == "Writing"))[:3],
                "cast": [{"id": c.get("id"), "name": c["name"], "character": c.get("character"),
                          "photo": img(c.get("profile_path"), "w185")}
                         for c in credits.get("cast", [])[:15]],
                "trailer": vids[0]["key"] if vids else None,
                "videos": [{"key": v["key"], "name": v["name"], "type": v["type"], "lang": v.get("iso_639_1")} for v in vids[:6]],
                "providers": self._providers(d, region),
                "collection": (d.get("belongs_to_collection") or {}).get("name"),
            })
        else:  # offline fallback from local dataset
            out.update({
                "title": row["title"], "year": None if _nan(row["year"]) else int(row["year"]),
                "overview": row["overview"] if isinstance(row["overview"], str) else "",
                "tagline": row["tagline"] if isinstance(row["tagline"], str) else None,
                "runtime": None if _nan(row["runtime"]) else int(row["runtime"]), "genres": row["genre_list"],
                "poster": img(row["poster_path"]) if isinstance(row["poster_path"], str) else None,
                "tmdb_rating": None if _nan(row["vote_average"]) else float(row["vote_average"]),
                "imdb_id": row["imdb"], "cast": [], "keywords": row["kw"][:14], "providers": None, "trailer": None,
            })
        if d and not lang.startswith("en") and out.get("title") == out.get("original_title") and not is_latin(out.get("title")):
            en = await self.tmdb.light(tmdb_id, "en-US")
            out["title"] = (en or {}).get("title") or out["title"]
        out["imdb"] = self.imdb.get(out.get("imdb_id"))
        out.update(await self.omdb.get(self.tmdb.client, out.get("imdb_id")))
        if row is not None and not _nan(row["ml_count"]):
            out["movielens"] = {"avg": round(float(row["ml_avg"]), 2), "count": int(row["ml_count"])}
        out["letterboxd_url"] = f"https://letterboxd.com/tmdb/{tmdb_id}/"
        out["tmdb_url"] = f"https://www.themoviedb.org/movie/{tmdb_id}"
        out["imdb_url"] = f"https://www.imdb.com/title/{out['imdb_id']}/" if out.get("imdb_id") else None
        p = self.get_profile(profile_id)
        if p:
            for f in p["films"].values():
                if f.get("tmdb_id") == tmdb_id:
                    out["user"] = {"rating": f.get("rating"), "liked": f.get("liked"),
                                   "watched_date": f.get("watched_date"), "review": f.get("review")}
            out["in_watchlist"] = any(w.get("tmdb_id") == tmdb_id for w in p["watchlist"].values())
            um = self.build_user(profile_id)
            if row is not None and um.cf_vec is not None:
                pr = self.e.cf_predict_rows(np.array([int(row.name)]), um.cf_vec)[0]
                if not np.isnan(pr):
                    out["pred_rating"] = round(float(pr), 1)
        return out

    async def similar(self, tmdb_id, lang="en-US", region="TR", profile_id=None, n=12):
        tmdb_id = int(tmdb_id)
        e = self.e
        row = e.row_by_tmdb(tmdb_id)
        um = self.build_user(profile_id)
        if row is not None:
            v = e.X[int(row.name)]
        else:
            d = await self.tmdb.get(f"/movie/{tmdb_id}", language="en-US") if self.tmdb.available else None
            if not d:
                return []
            v = e.vectorize([g["name"] for g in d.get("genres", [])], d.get("overview"))
        sims = np.asarray((e.X @ v.T).todense()).ravel()
        order = np.argsort(-sims)[:80]
        pool = {}
        for i in order:
            r = e.catalog.loc[i]
            if int(r["tmdbId"]) == tmdb_id or (r["vote_count"] or 0) < 30:
                continue
            c = self._cand_from_row(i, r)
            c["sim"] = float(sims[i])
            pool[c["tmdb_id"]] = c
        if self.tmdb.available:
            for r in await self.tmdb.recommendations(tmdb_id):
                c = self._cand_from_tmdb(r, "tmdb_rec")
                if c["tmdb_id"] == tmdb_id:
                    continue
                c["sim"] = float((e.vectorize(c["genres"], c["overview"]) @ v.T).toarray()[0, 0]) + 0.15
                cur = pool.setdefault(c["tmdb_id"], c)
                cur["sim"] = max(cur.get("sim", 0), c["sim"])
        cands = [c for c in pool.values() if c["tmdb_id"] not in um.watched]
        if not cands:
            return []
        sim = pct_rank([c["sim"] for c in cands])
        qual = pct_rank(weighted_rating([c["vote_average"] for c in cands], [c["vote_count"] for c in cands]))
        pers = np.full(len(cands), 0.5)
        if um.taste is not None:
            V = sparse.vstack([e.X[c["row"]] if c["row"] is not None else e.vectorize(c["genres"], c["overview"])
                               for c in cands])
            pers = pct_rank(np.asarray((V @ um.taste.T).todense()).ravel())
        for k, c in enumerate(cands):
            c["score"] = 0.55 * sim[k] + 0.25 * qual[k] + 0.20 * pers[k]
            c["reasons"] = []
        cands = sorted(cands, key=lambda c: -c["score"])[:n * 3]
        need = [c for c in cands if not c.get("imdb_id")]
        if need and self.tmdb.available:     # IMDb id -> trustworthy rating for the quality floor
            for c, d in zip(need, await asyncio.gather(*(self.tmdb.light(c["tmdb_id"]) for c in need))):
                if d:
                    c["imdb_id"] = (d.get("external_ids") or {}).get("imdb_id")
        cands = [c for c in cands if (self.effective_rating(c) or 7) >= 6.0]
        for c in cands:
            eff = self.effective_rating(c)
            if eff is not None and eff < 6.5:
                c["score"] *= 0.7
        best = sorted(cands, key=lambda c: -c["score"])[:n]
        return await asyncio.gather(*(self._card(c, lang, region) for c in best))

    async def search(self, q, lang="en-US"):
        out, seen = [], set()
        if self.tmdb.available:
            for r in (await self.tmdb.search(q, lang=lang))[:16]:
                seen.add(r["id"])
                out.append({"tmdb_id": r["id"], "title": r.get("title"), "year": _year(r.get("release_date")),
                            "poster": img(r.get("poster_path"), "w342"), "tmdb_rating": r.get("vote_average")})
        for _, r in self.e.search_local(q).iterrows():
            if int(r["tmdbId"]) in seen:
                continue
            out.append({"tmdb_id": int(r["tmdbId"]), "title": r["title"],
                        "year": None if _nan(r["year"]) else int(r["year"]),
                        "poster": img(r["poster_path"], "w342") if isinstance(r["poster_path"], str) else None,
                        "tmdb_rating": None if _nan(r["vote_average"]) else float(r["vote_average"])})
        return out[:24]

    async def search_people(self, q, role="any", lang="en-US"):
        q = (q or "").strip()
        if len(q) < 2 or not self.tmdb.available:
            return []
        raw = await self.tmdb.person_search(q, lang=lang)
        ql = q.lower()
        scored = []
        seen = set()
        for p in raw or []:
            pid = p.get("id")
            name = (p.get("name") or "").strip()
            if not pid or not name or pid in seen:
                continue
            seen.add(pid)
            dept = p.get("known_for_department") or ""
            known = []
            for k in (p.get("known_for") or []):
                t = (k.get("title") or k.get("name") or "").strip()
                if t and t not in known:
                    known.append(t)
            nl = name.lower()
            s = math.log1p(max(0.0, float(p.get("popularity") or 0)))
            if nl == ql:
                s += 2.6
            elif nl.startswith(ql) or any(w.startswith(ql) for w in nl.split()):
                s += 1.4
            if role == "director" and dept == "Directing":
                s += 1.8
            elif role == "actor" and dept == "Acting":
                s += 1.3
            if p.get("profile_path"):
                s += 0.5
            if known:
                s += 0.4
            scored.append((s, {
                "id": int(pid),
                "name": name,
                "department": dept,
                "photo": img(p.get("profile_path"), "w185"),
                "known_for": known[:3],
            }))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:12]]

    # =================================================================== profile page
    def _entry_view(self, f):
        tid = f.get("tmdb_id")
        row = self.e.row_by_tmdb(tid) if tid else None
        m = f.get("meta") or {}
        poster = m.get("poster_path") or (row["poster_path"] if row is not None and isinstance(row["poster_path"], str) else None)
        genres = normalize_genres(m.get("genres") or []) or (row["genre_list"] if row is not None else [])
        return {"tmdb_id": tid, "title": f["title"], "year": f.get("year"), "rating": f.get("rating"),
                "liked": f.get("liked"), "rewatch": f.get("rewatch"), "watched_date": f.get("watched_date"),
                "poster": img(poster, "w342") if poster else f.get("lb_poster"), "genres": genres,
                "lb_url": f.get("lb_url"), "review": f.get("review")}

    def profile_view(self, pid):
        p = self.get_profile(pid)
        if not p:
            return None
        films = [self._entry_view(f) for f in p["films"].values()]
        films.sort(key=lambda f: (f["watched_date"] or ""), reverse=True)
        wl = [self._entry_view(f) for f in p["watchlist"].values()]
        rated = [f["rating"] for f in films if f["rating"]]
        hist = Counter(rated)
        genres = Counter(g for f in films for g in f["genres"])
        rated_genres = {}
        for f in films:
            if f["rating"]:
                for g in f["genres"]:
                    rated_genres.setdefault(g, []).append(f["rating"])
        decades = Counter((f["year"] // 10) * 10 for f in films if f["year"])
        return {
            "id": p["id"], "username": p.get("username"), "display_name": p.get("display_name"),
            "tv_profile_id": p.get("tv_profile_id"),
            "sources": p.get("sources", []), "updated": p.get("updated"),
            "stats": {
                "films": len(films), "rated": len(rated), "liked": sum(1 for f in films if f["liked"]),
                "watchlist": len(wl), "avg_rating": round(float(np.mean(rated)), 2) if rated else None,
                "histogram": {str(k / 2): hist.get(k / 2, 0) for k in range(1, 11)},
                "top_genres": genres.most_common(8),
                "genre_avg": sorted(((g, round(float(np.mean(v)), 2), len(v)) for g, v in rated_genres.items()
                                     if len(v) >= 2), key=lambda x: -x[1])[:8],
                "decades": sorted(decades.items()),
                "resolved": sum(1 for f in films if f["tmdb_id"]),
            },
            "films": films, "watchlist": wl,
        }
