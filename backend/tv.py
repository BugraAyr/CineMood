"""
TV-series recommender.

There is no MovieLens-style rating matrix for TV, so the hybrid is built from:
  * content   : the same TF-IDF space as movies (genres + keywords + overview), user taste vector
                from Serializd / locally logged ratings, likes and watchlist
  * item-item : TMDB's /tv/{id}/recommendations graph seeded with the user's best-rated shows
                (an implicit collaborative signal: "people who watched X also watched Y")
  * quality   : Bayesian-averaged TMDB vote
  * context   : the same mood / survey / DePaul priors as movies (TV genres mapped to movie genres),
                device prior on *episode* length, late-night penalty for long episodes
  * MMR diversity re-ranking + explanations
"""
import asyncio
import json
import math
import re
import time

import numpy as np
from scipy import sparse
import scipy.sparse.linalg  # noqa: F401

from . import config
from .context import genre_share, is_superhero, mood_keyword_hit, mood_keyword_ids, taste_genre_factor
from .engine import pct_rank, weighted_rating
from .filters import Filters, provider_ids
from .tmdb import img

TV_GENRES = {10759: "Action & Adventure", 16: "Animation", 35: "Comedy", 80: "Crime", 99: "Documentary",
             18: "Drama", 10751: "Family", 10762: "Kids", 9648: "Mystery", 10763: "News", 10764: "Reality",
             10765: "Sci-Fi & Fantasy", 10766: "Soap", 10767: "Talk", 10768: "War & Politics", 37: "Western"}
TV_TO_MOVIE = {"Action & Adventure": ["Action", "Adventure"], "Sci-Fi & Fantasy": ["Science Fiction", "Fantasy"],
               "War & Politics": ["War", "History"], "Kids": ["Family", "Animation"], "Soap": ["Drama", "Romance"],
               "Reality": ["Documentary"], "Talk": ["Comedy"], "News": ["Documentary"]}
MOVIE_TO_TV_ID = {"Action": 10759, "Adventure": 10759, "Animation": 16, "Comedy": 35, "Crime": 80,
                  "Documentary": 99, "Drama": 18, "Family": 10751, "Fantasy": 10765, "Science Fiction": 10765,
                  "Mystery": 9648, "Thriller": 9648, "Horror": 9648, "War": 10768, "History": 10768,
                  "Western": 37, "Romance": 18, "Music": 35}
PROFILE_DIR = config.CACHE_DIR / "tv_profiles"
PROFILE_DIR.mkdir(parents=True, exist_ok=True)
# TMDB TV has no Romance / Horror / Thriller genre: derive them from a show's keywords
KEYWORD_GENRES = {   # exact TMDB keyword names (substring matching was far too loose: "love", "demon"...)
    "Romance": ("romance", "romantic comedy", "love triangle", "first love", "forbidden love", "love affair",
                "romantic drama", "unrequited love", "falling in love", "love story", "dating"),
    "Horror": ("horror", "supernatural horror", "psychological horror", "body horror", "zombie", "vampire",
               "haunted house", "slasher", "ghost story", "zombie apocalypse", "ghost", "demon", "possession",
               "paranormal", "cult", "survival horror", "monster"),
    "Thriller": ("psychological thriller", "suspense", "serial killer", "horror thriller", "survival",
                 "obsession", "paranoia", "stalker", "conspiracy", "manhunt", "kidnapping", "hostage"),
}
EPISODE_PRIOR = {"phone": (1.2, 1.0, 0.75), "tablet": (1.1, 1.0, 0.9), "desktop": (1, 1, 1), "tv": (0.95, 1.0, 1.1)}


def movie_genres(tv_genres):
    out = []
    for g in tv_genres:
        for m in TV_TO_MOVIE.get(g, [g]):
            if m not in out:
                out.append(m)
    return out


def _year(d):
    try:
        return int(str(d)[:4])
    except (TypeError, ValueError):
        return None


def _valid_pid(pid):
    return bool(re.match(r"^[A-Za-z0-9_.\-]{2,60}$", pid or ""))


def load_profile(pid):
    if not _valid_pid(pid):
        return None
    f = PROFILE_DIR / f"{pid}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def save_profile(p):
    from . import storage
    p["updated"] = time.time()
    path = PROFILE_DIR / f"{p['id']}.json"
    path.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
    storage.backup(path)


class TVRecommender:
    def __init__(self, engine, tmdb, imdb, llm=None):
        self.e = engine
        self.tmdb = tmdb
        self.imdb = imdb
        self.llm = llm

    # ------------------------------------------------------------- profile
    async def _meta(self, tv_id):
        d = await self.tmdb.get(f"/tv/{tv_id}", language="en-US", append_to_response="keywords")
        if not d:
            return None
        return {"title": d.get("name"), "overview": d.get("overview"), "genres": [g["name"] for g in d.get("genres", [])],
                "keywords": [k["name"] for k in (d.get("keywords") or {}).get("results", [])][:20],
                "poster_path": d.get("poster_path"), "year": _year(d.get("first_air_date")),
                "vote_average": d.get("vote_average"), "vote_count": d.get("vote_count"),
                "episode_run_time": (d.get("episode_run_time") or [None])[0], "seasons": d.get("number_of_seasons")}

    async def _resolve(self, p):
        todo = [s for s in list(p["shows"].values()) + list(p["watchlist"].values()) if not s.get("meta")]
        metas = await asyncio.gather(*(self._meta(s["tmdb_id"]) for s in todo))
        for s, m in zip(todo, metas):
            if m:
                s["meta"] = m
                s["title"] = s.get("title") or m["title"]
        save_profile(p)
        return p

    async def log_show(self, pid, tv_id, rating=None, liked=False, status="watched"):
        pid = (pid or "me").lower()
        if not _valid_pid(pid):
            raise ValueError("invalid_profile")
        p = load_profile(pid) or {"id": pid, "username": None, "display_name": pid, "shows": {}, "watchlist": {},
                                  "sources": ["local"]}
        key = str(int(tv_id))
        if status == "remove":
            p["shows"].pop(key, None)
            p["watchlist"].pop(key, None)
        elif status == "watchlist":
            p["watchlist"][key] = {"tmdb_id": int(tv_id), "title": None, "source": "local"}
        else:
            p["watchlist"].pop(key, None)
            cur = p["shows"].get(key, {"tmdb_id": int(tv_id), "title": None})
            cur.update({"rating": rating, "liked": liked, "source": "local",
                        "watched_date": cur.get("watched_date") or time.strftime("%Y-%m-%d")})
            p["shows"][key] = cur
        if "local" not in p["sources"]:
            p["sources"].append("local")
        return await self._resolve(p)

    async def import_csv(self, pid, content: bytes):
        """Generic TV list import (Serializd/TV Time/Trakt/self-made CSV): columns like
        title|name|show, optional year, rating (0.5–5 or 1–10), status (watched/watchlist)."""
        import csv, io
        pid = (pid or "me").lower()
        if not _valid_pid(pid):
            raise ValueError("invalid_profile")
        text = content.decode("utf-8-sig", errors="ignore")
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise ValueError("empty_csv")
        low = {k.lower().strip(): k for k in rows[0].keys() if k}
        col = lambda *names: next((low[n] for n in names if n in low), None)
        c_title = col("title", "name", "show", "show name", "series", "dizi", "showname")
        c_year, c_rating, c_status = col("year", "yil", "yıl", "first_air_year"), col("rating", "puan", "score", "my rating"), col("status", "list", "durum")
        c_id = col("tmdb_id", "tmdb", "tmdbid", "showid")
        if not c_title and not c_id:
            raise ValueError("no_title_column")
        p = load_profile(pid) or {"id": pid, "username": None, "display_name": pid, "shows": {}, "watchlist": {}, "sources": []}

        async def resolve(r):
            tid = None
            if c_id and str(r.get(c_id) or "").strip().isdigit():
                tid = int(r[c_id])
            elif c_title and (r.get(c_title) or "").strip():
                res = await self.tmdb.tv_search(r[c_title].strip())
                yr = str(r.get(c_year) or "")[:4] if c_year else ""
                pick = next((x for x in res if yr and (x.get("first_air_date") or "").startswith(yr)), res[0] if res else None)
                tid = pick["id"] if pick else None
            return tid

        ids = await asyncio.gather(*(resolve(r) for r in rows))
        n = 0
        for r, tid in zip(rows, ids):
            if not tid:
                continue
            rating = None
            try:
                v = float(str(r.get(c_rating) or "").replace(",", ".")) if c_rating else 0
                rating = (v / 2 if v > 5 else v) or None
            except ValueError:
                pass
            status = str(r.get(c_status) or "").lower() if c_status else ""
            key = str(tid)
            if "watchlist" in status or "plan" in status or "izlenecek" in status:
                p["watchlist"].setdefault(key, {"tmdb_id": tid, "title": r.get(c_title) if c_title else None, "source": "import"})
            else:
                cur = p["shows"].get(key, {"tmdb_id": tid, "title": r.get(c_title) if c_title else None})
                cur.update({"rating": rating or cur.get("rating"), "source": "import"})
                p["shows"][key] = cur
            n += 1
        if "import" not in p["sources"]:
            p["sources"].append("import")
        return await self._resolve(p)

    def profile_view(self, pid):
        p = load_profile(pid)
        if not p:
            return None
        def view(s):
            m = s.get("meta") or {}
            return {"tmdb_id": s["tmdb_id"], "title": s.get("title") or m.get("title"), "year": m.get("year"),
                    "rating": s.get("rating"), "liked": s.get("liked"), "watched_date": s.get("watched_date"),
                    "poster": img(m.get("poster_path"), "w342"), "genres": m.get("genres", []), "media": "tv",
                    "seasons": s.get("seasons"), "source": s.get("source")}
        shows = sorted((view(s) for s in p["shows"].values()), key=lambda x: x["watched_date"] or "", reverse=True)
        wl = [view(s) for s in p["watchlist"].values()]
        rated = [s["rating"] for s in shows if s["rating"]]
        from collections import Counter
        genres = Counter(g for s in shows for g in s["genres"])
        return {"id": p["id"], "username": p.get("username"), "display_name": p.get("display_name"),
                "sources": p.get("sources", []),
                "stats": {"shows": len(shows), "rated": len(rated), "watchlist": len(wl),
                          "avg_rating": round(float(np.mean(rated)), 2) if rated else None,
                          "top_genres": genres.most_common(8)},
                "shows": shows, "watchlist": wl}

    # ------------------------------------------------------------- user model
    def _vec(self, meta):
        return self.e.vectorize(movie_genres(meta.get("genres") or []), meta.get("overview"), meta.get("keywords") or [])

    def build_user(self, pid):
        p = load_profile(pid) if pid else None
        um = {"name": None, "watched": set(), "watchlist": set(), "films": [], "taste": None, "kind": "guest"}
        if not p:
            return um
        um["kind"], um["name"] = "tv", p.get("display_name")
        rated = [s["rating"] for s in p["shows"].values() if s.get("rating")]
        mean = float(np.clip((sum(rated) + 8 * 3.0) / (len(rated) + 8), 2.5, 3.6)) if rated else 3.0
        std = max(float(np.std(rated)) if len(rated) > 4 else 0.75, 0.5)
        vecs, ws = [], []
        for s in p["shows"].values():
            um["watched"].add(int(s["tmdb_id"]))
            m = s.get("meta")
            if not m:
                continue
            r = s.get("rating")
            w = float(np.clip((r - mean) / std, -1.5, 1.5)) if r else (0.6 if s.get("liked") else 0.15)
            if r and s.get("liked"):
                w += 0.3
            if abs(w) < 1e-6:
                w = 0.1
            v = self._vec(m)
            vecs.append(v)
            ws.append(w)
            um["films"].append({"tmdb_id": int(s["tmdb_id"]), "title": s.get("title") or m.get("title"), "weight": w, "vec": v})
        wl_w = min(0.15, 2.0 / max(1, len(p["watchlist"]))) if p["watchlist"] else 0.0
        for s in p["watchlist"].values():
            um["watchlist"].add(int(s["tmdb_id"]))
            if s.get("meta"):
                vecs.append(self._vec(s["meta"]))
                ws.append(wl_w)
        if vecs:
            t = sparse.csr_matrix(np.asarray(sparse.vstack(vecs).T @ np.array(ws)).reshape(1, -1))
            n = sparse.linalg.norm(t)
            um["taste"] = t / n if n > 0 else None
        # how often each genre / superhero appears in what you watch: TV history, or your Letterboxd films if that is small
        gl = [movie_genres((s.get("meta") or {}).get("genres") or []) for s in p["shows"].values()]
        share = genre_share(gl)
        sh_cnt = sum(1 for s in p["shows"].values() if is_superhero(s.get("title") or (s.get("meta") or {}).get("title"),
                                                                    (s.get("meta") or {}).get("keywords")))
        sh_share = (sh_cnt / len(p["shows"])) if len(p["shows"]) >= 15 else None
        if not share or sh_share is None:
            try:
                from . import letterboxd as lb
                from .context import normalize_genres
                lp = lb.load_profile(pid)
                if lp:
                    lfilms = list(lp.get("films", {}).values())
                    if not share:
                        share = genre_share([normalize_genres((f.get("meta") or {}).get("genres") or []) for f in lfilms])
                    if sh_share is None and len(lfilms) >= 15:
                        sh_share = sum(1 for f in lfilms if is_superhero(f.get("title"))) / len(lfilms)
            except Exception:
                pass
        um["genre_share"] = share
        um["superhero_share"] = sh_share
        um["films"].sort(key=lambda f: -f["weight"])
        return um

    # ------------------------------------------------------------- recommend
    def _cand(self, r, source, seed=None):
        gids = r.get("genre_ids") or [g["id"] for g in r.get("genres", [])]
        tvg = [TV_GENRES[g] for g in gids if g in TV_GENRES]
        return {"tmdb_id": r["id"], "title": r.get("name"), "year": _year(r.get("first_air_date")), "tv_genres": tvg,
                "genres": movie_genres(tvg), "overview": r.get("overview") or "", "poster_path": r.get("poster_path"),
                "backdrop_path": r.get("backdrop_path"), "vote_average": r.get("vote_average"),
                "vote_count": r.get("vote_count"), "popularity": r.get("popularity"),
                "lang": r.get("original_language"), "first_air": r.get("first_air_date"), "countries": r.get("origin_country") or None, "sources": {source}, "seeds": [seed] if seed else [],
                "episode_runtime": None}

    async def _person_tv_pool(self, f: Filters, lang="en-US"):
        """Exact TV credits lookup for selected actors and/or directors/creators via TMDB /person/{id}/tv_credits."""
        if not f.people_active or not self.tmdb.available:
            return None
        ids = list(dict.fromkeys((f.actors or []) + (f.directors or [])))
        provided = {str(k): str(v).strip() for k, v in (f.person_names or {}).items() if v}
        names = {pid: provided[str(pid)] for pid in ids if str(pid) in provided}
        missing = [pid for pid in ids if pid not in names]
        if missing:
            infos = await asyncio.gather(*(self.tmdb.person_info(pid) for pid in missing))
            for pid, info in zip(missing, infos):
                names[pid] = (info or {}).get("name") or f"#{pid}"
        raw_credits = await asyncio.gather(*(self.tmdb.person_tv_credits(pid, "en-US") for pid in ids))
        by_id = dict(zip(ids, raw_credits))
        loc_map = {}
        if lang and not lang.startswith("en"):
            loc_credits = await asyncio.gather(*(self.tmdb.person_tv_credits(pid, lang) for pid in ids))
            for cr_l in loc_credits:
                for r_l in ((cr_l or {}).get("cast") or []) + ((cr_l or {}).get("crew") or []):
                    if r_l.get("id") and r_l["id"] not in loc_map:
                        loc_map[int(r_l["id"])] = r_l
        want_doc = "Documentary" in (f.genres or []) or f.person_scope == "all"
        all_scope = f.person_scope == "all"
        skip_genres = {10763, 10767, 10764, 10766}

        per_sets = []
        actor_hits = {}     # tid -> list[(name, ep_count)]
        director_hits = {}  # tid -> list[name]
        raw_shows = {}      # tid -> tmdb tv dict

        for aid in f.actors:
            cr = by_id.get(aid) or {}
            tids = set()
            best_ep = {}
            for r in cr.get("cast") or []:
                if not r.get("id"):
                    continue
                gids = set(r.get("genre_ids") or [])
                if gids & skip_genres:
                    continue
                ch = (r.get("character") or "").strip().lower()
                if "archive footage" in ch or (not all_scope and "uncredited" in ch):
                    continue
                if any(tok in ch for tok in ("self", "himself", "herself", "guest")) and (not want_doc or 99 not in gids):
                    continue
                tid = int(r["id"])
                tids.add(tid)
                eps = int(r.get("episode_count") or 1)
                if tid not in best_ep or eps > best_ep[tid]:
                    best_ep[tid] = eps
                if tid not in raw_shows or (r.get("vote_count") or 0) > (raw_shows[tid].get("vote_count") or 0):
                    raw_shows[tid] = r
            per_sets.append(tids)
            for tid, eps in best_ep.items():
                actor_hits.setdefault(tid, []).append((names[aid], eps))

        for did in f.directors:
            cr = by_id.get(did) or {}
            tids = set()
            for r in cr.get("crew") or []:
                if not r.get("id") or (set(r.get("genre_ids") or []) & skip_genres):
                    continue
                job = (r.get("job") or "").strip()
                dept = (r.get("department") or "").strip()
                if job not in ("Creator", "Co-Creator", "Director", "Series Director", "Executive Producer") and dept != "Directing":
                    continue
                tid = int(r["id"])
                tids.add(tid)
                if tid not in raw_shows or (r.get("vote_count") or 0) > (raw_shows[tid].get("vote_count") or 0):
                    raw_shows[tid] = r
            per_sets.append(tids)
            for tid in tids:
                if names[did] not in director_hits.setdefault(tid, []):
                    director_hits[tid].append(names[did])

        if not per_sets:
            return {}
        valid = set.intersection(*per_sets) if f.people_mode == "all" else set.union(*per_sets)
        out = {}
        for tid in valid:
            acts = sorted(actor_hits.get(tid, []), key=lambda x: -x[1])
            dirs = director_hits.get(tid, [])
            rl = loc_map.get(tid) or {}
            out[tid] = {
                "raw": raw_shows[tid],
                "loc_title": rl.get("name"),
                "loc_orig": rl.get("original_name"),
                "loc_overview": rl.get("overview"),
                "loc_poster": rl.get("poster_path"),
                "picked_actors": acts,
                "picked_directors": dirs,
                "match_count": len(acts) + len(dirs),
            }
        return out

    async def _prompt_tv_candidates(self, plan, f: Filters, WG: str, rnd=0):
        if not plan or not self.tmdb.available:
            return []
        out = []
        seed_ids = []
        parsed_seeds = []
        for raw_t in (plan.get("seed_titles") or [])[:18]:
            ym = re.search(r"\((\d{4})\)\s*$", raw_t)
            s_title = raw_t[:ym.start()].strip() if ym else raw_t.strip()
            if s_title:
                parsed_seeds.append(s_title)
        searches = await asyncio.gather(*(self.tmdb.tv_search(t) for t in parsed_seeds))
        for res in searches:
            if res:
                r = res[0]
                if set(r.get("genre_ids") or []) & {10763, 10767, 10764, 10766}:
                    continue
                c = self._cand(r, "discover")
                c["prompt_seed"] = True
                out.append(c)
                seed_ids.append((r["id"], r.get("name")))
        tasks, meta = [], []
        for sid, sname in seed_ids[:5]:
            tasks.append(self.tmdb.tv_recommendations(sid))
            meta.append(("pseed_rec", sname))
        if plan.get("keywords"):
            primary_kids = await self.tmdb.keyword_ids(*plan["keywords"][:2])
            if primary_kids:
                extra = f.tmdb_params(tv=True)
                gids = list(dict.fromkeys(MOVIE_TO_TV_ID[g] for g in (f.genres or []) if g in MOVIE_TO_TV_ID))[:3]
                kw_extra = {**extra, "with_keywords": "|".join(str(x) for x in primary_kids[:4]), "without_genres": WG}
                for page in range(1, min(3 * (rnd + 1), 8) + 1):
                    tasks.append(self.tmdb.tv_discover(gids, page=page, min_votes=15, **kw_extra))
                    meta.append(("pkw_primary", None))
        if tasks:
            results = await asyncio.gather(*tasks)
            for (src, seed), res in zip(meta, results):
                for r in res or []:
                    if set(r.get("genre_ids") or []) & {10763, 10767, 10764, 10766}:
                        continue
                    c = self._cand(r, "discover", seed if src == "pseed_rec" else None)
                    c["prompt_kw"] = True
                    if src == "pkw_primary":
                        c["prompt_primary_kw"] = True
                        if f.providers:
                            c["provider_ids"] = list(f.providers)
                    out.append(c)
        return out

    async def recommend(self, profile_id=None, mood="normal", strategy="match", device="tv", companion="alone",
                        hour=20, weekday=6, month=1, n=20, lang="en-US", region="TR", exclude=(), filters: Filters = None,
                        weather=None, discovery="balanced", seed=None, round_=0, disliked=(), recent=(), prompt=None):
        f = filters or Filters()
        f.region = region
        if not self.tmdb.available:
            return {"items": [], "offline": True}
        prompt_text = (prompt or "").strip()
        prompt_plan = None
        if prompt_text:
            from .llm import heuristic_plan
            prompt_plan = await self.llm.plan(prompt_text, media="tv", lang=lang) if self.llm else heuristic_plan(prompt_text, "tv", lang)
            if prompt_plan:
                if not f.countries and prompt_plan.get("countries"):
                    f.countries = list(prompt_plan["countries"])
                if not f.year_from and prompt_plan.get("year_from"):
                    f.year_from = prompt_plan["year_from"]
                if not f.year_to and prompt_plan.get("year_to"):
                    f.year_to = prompt_plan["year_to"]
                if not f.exclude_genres and prompt_plan.get("exclude_genres"):
                    f.exclude_genres = [g for g in prompt_plan["exclude_genres"] if g not in (f.genres or [])]
        all_person_mode = bool(f.people_active and f.person_scope == "all")
        um = self.build_user(profile_id)
        req_mood = prompt_plan["mood"] if (prompt_plan and not prompt_plan.get("seed_titles")) else ("normal" if prompt_plan else mood)
        eff_req_mood = req_mood if (not all_person_mode or f.person_sort == "score") else "normal"
        ctx = self.e.context.build(eff_req_mood, strategy, device, companion, hour, weekday, month, weather)
        ctx["discovery"], ctx["seed"], ctx["only_watchlist"] = discovery, (None if all_person_mode else seed), f.only_watchlist
        if prompt_plan:
            ctx["prompt_plan"] = prompt_plan
            ctx["prompt_vec"] = self.e.vectorize(prompt_plan.get("genres") or [],
                                                 f"{prompt_plan.get('summary', '')} {' '.join(prompt_plan.get('keywords') or [])}",
                                                 prompt_plan.get("keywords") or [])
        from .recommender import apply_genre_override, _sort_person_items
        apply_genre_override(ctx, f)
        recent_list = [] if f.people_active else [int(x) for x in list(recent)[-80:]]
        ctx["recent"] = set(recent_list)
        ctx["recent_idx"] = {tid: i for i, tid in enumerate(recent_list)}
        base_excl = set() if all_person_mode else set(int(x) for x in exclude)
        excl = set() if all_person_mode else (base_excl | um["watched"])
        person_pool = await self._person_tv_pool(f, lang=lang)
        watched_hidden = 0
        if person_pool is not None:
            today_s_chk = __import__("datetime").date.today().isoformat()
            released_ids = {tid for tid, pi in person_pool.items() if not (pi["raw"].get("first_air_date") and pi["raw"]["first_air_date"] > today_s_chk)}
            if not all_person_mode:
                watched_hidden = sum(1 for tid in released_ids if tid in um["watched"] and tid not in base_excl)
                if not any(tid not in excl for tid in released_ids) and any(tid not in base_excl for tid in released_ids):
                    excl = base_excl
                    watched_hidden = 0
                    ctx["rewatch_fallback"] = True
            else:
                n = min(max(n, len(released_ids), 20), 180)
        gids = list(dict.fromkeys(MOVIE_TO_TV_ID[g] for g in (f.genres or ctx["boost"]) if g in MOVIE_TO_TV_ID))
        if not f.genres:
            gids = gids[:4]
        extra = f.tmdb_params(tv=True)
        # anime / cartoons only if you actually watch them (or picked Animation) - otherwise they flood the
        # highest-rated TV lists
        share = um.get("genre_share") or {}
        no_anim = bool(share) and share.get("Animation", 0) < 0.03 and "Animation" not in (f.genres or [])
        wg_ids = ["10763", "10767", "10764", "10766"]
        if no_anim:
            wg_ids.append("16")
        for g in (f.exclude_genres or []):
            if g not in KEYWORD_GENRES and g in MOVIE_TO_TV_ID:
                sid = str(MOVIE_TO_TV_ID[g])
                if sid not in wg_ids:
                    wg_ids.append(sid)
        WG = ",".join(wg_ids)
        mv = 10 if f.providers else (40 if f.countries else 200)
        rnd = max(0, min(int(round_ or 0), 10))
        tasks, meta = [], []
        if not f.only_watchlist and person_pool is None:
            seeds = [x for x in um["films"] if x["weight"] > 0]
            seeds = (seeds[12 * rnd:12 * rnd + 12] or seeds[:12]) if rnd else seeds[:12]
            for fl in seeds:
                tasks.append(self.tmdb.tv_recommendations(fl["tmdb_id"]))
                meta.append(("tmdb_rec", fl["title"]))
            for page in range(1, min(4 * (rnd + 1), 15) + 1):  # deeper pages on every round, earlier pages kept
                tasks.append(self.tmdb.tv_discover(gids, page=page, min_votes=mv, without_genres=WG, **extra))
                meta.append(("discover", None))
            for page in range(1, min(2 * (rnd + 1), 8) + 1):
                tasks.append(self.tmdb.tv_discover(gids, page=page, min_votes=mv, sort="popularity.desc",
                                                   without_genres=WG, **extra))
                meta.append(("discover", None))
            # TMDB has no Romance / Horror / Thriller genre for TV -> use keywords for those moods
            kw_genres = [g for g in (f.genres or ctx["boost"]) if g in KEYWORD_GENRES]
            for g in kw_genres[:2]:
                kids = await self.tmdb.keyword_ids(*KEYWORD_GENRES[g][:2])
                if kids:
                    for page in range(1, min(2 * (rnd + 1), 8) + 1):
                        tasks.append(self.tmdb.tv_discover([], page=page, min_votes=max(20, mv // 2), sort="vote_average.desc",
                                                           with_keywords="|".join(map(str, kids)),
                                                           without_genres="10763,10767,10764,10766,16" if g != "Romance" else WG,
                                                           **extra))
                        meta.append((f"kw:{g}", None))
            kids = mood_keyword_ids(ctx.get("effective_mood"))
            if kids:      # shows that really deliver the mood ("feel" keywords: grief, slapstick, haunted house ...)
                for page in range(1, min(2 * (rnd + 1), 8) + 1):
                    tasks.append(self.tmdb.tv_discover(gids if f.genres else [], page=page, min_votes=max(20, mv // 2),
                                                       with_keywords="|".join(map(str, kids)),
                                                       without_genres=WG, **extra))
                    meta.append(("moodkw", None))
            recent_p = {"first_air_date.gte": "2020-01-01", **extra}
            tasks.append(self.tmdb.tv_discover(gids, sort="popularity.desc", min_votes=max(20, mv // 2),
                                               without_genres=WG, **recent_p))
            meta.append(("discover", None))
            if not f.active:
                tasks.append(self.tmdb.tv_trending())
                meta.append(("trending", None))
        results = await asyncio.gather(*tasks)
        pool = {}
        if person_pool is not None and not f.only_watchlist:
            min_tv_votes = 0 if all_person_mode else 1
            for tid, pinfo in person_pool.items():
                if tid in excl:
                    continue
                r = pinfo["raw"]
                if (r.get("vote_count") or 0) < min_tv_votes:
                    continue
                c = self._cand(r, "discover")
                c["picked_actors"] = pinfo["picked_actors"]
                c["picked_directors"] = pinfo["picked_directors"]
                c["person_matches"] = pinfo["match_count"]
                for lk in ("loc_title", "loc_orig", "loc_overview", "loc_poster"):
                    if pinfo.get(lk):
                        c[lk] = pinfo[lk]
                if f.check(c, tv=True):
                    pool[tid] = c
        if prompt_plan and person_pool is None and not f.only_watchlist:
            for c in await self._prompt_tv_candidates(prompt_plan, f, WG, rnd):
                if c["tmdb_id"] in excl or not f.check(c, tv=True):
                    continue
                if c["tmdb_id"] in pool:
                    pool[c["tmdb_id"]]["prompt_seed"] = pool[c["tmdb_id"]].get("prompt_seed") or c.get("prompt_seed", False)
                    pool[c["tmdb_id"]]["prompt_primary_kw"] = pool[c["tmdb_id"]].get("prompt_primary_kw") or c.get("prompt_primary_kw", False)
                    pool[c["tmdb_id"]]["prompt_kw"] = pool[c["tmdb_id"]].get("prompt_kw") or c.get("prompt_kw", False)
                else:
                    pool[c["tmdb_id"]] = c
        for (src, seed), res in zip(meta, results):
            for r in res or []:
                if r["id"] in excl or (r.get("vote_count") or 0) < (5 if f.providers else (10 if (f.countries or f.runtime_mode == "short") else 30)):
                    continue
                if set(r.get("genre_ids") or []) & {10763, 10767, 10764, 10766}:
                    continue
                if f.runtime_mode == "short" and src not in ("discover", "moodkw") and not src.startswith("kw:"):
                    continue          # unknown episode length from unfiltered sources
                c = self._cand(r, "discover" if src == "moodkw" else (src.split(":")[0] if src.startswith("kw:") else src), seed)
                if src == "moodkw":
                    c["mood_kw"] = True
                    if f.providers:
                        c["provider_ids"] = list(f.providers)
                if src.startswith("kw:"):
                    c["sources"] = {"discover"}
                    if src[3:] not in c["genres"]:
                        c["genres"] = c["genres"] + [src[3:]]   # known from the keyword query
                if src.startswith("kw:") and f.providers:
                    c["provider_ids"] = list(f.providers)
                if src == "discover" and f.providers:
                    c["provider_ids"] = list(f.providers)
                if not f.check(c, tv=True):
                    continue
                if c["tmdb_id"] in pool:
                    pool[c["tmdb_id"]]["sources"] |= c["sources"]
                    pool[c["tmdb_id"]]["seeds"] += c["seeds"]
                    pool[c["tmdb_id"]]["mood_kw"] = pool[c["tmdb_id"]].get("mood_kw") or c.get("mood_kw", False)
                else:
                    pool[c["tmdb_id"]] = c
        wl = [t for t in um["watchlist"] - excl if (person_pool is None or t in person_pool)]
        missing = [t for t in wl if t not in pool]
        for tid, d in zip(missing, await asyncio.gather(*(self.tmdb.get(f"/tv/{t}", language="en-US") for t in missing))):
            if d:
                c = self._cand(d, "watchlist")
                if person_pool is not None and tid in person_pool:
                    pinfo = person_pool[tid]
                    c["picked_actors"] = pinfo["picked_actors"]
                    c["picked_directors"] = pinfo["picked_directors"]
                    c["person_matches"] = pinfo["match_count"]
                pool[tid] = c
        for tid in wl:
            if tid in pool:
                pool[tid]["sources"].add("watchlist")
        today_s = __import__("datetime").date.today().isoformat()
        cands = [c for c in pool.values() if f.check(c, tv=True) and not (c.get("first_air") and c["first_air"] > today_s)]
        if not cands:
            res_e = {"items": [], "context": {k: v for k, v in ctx.items() if k not in ("dislike", "recent", "recent_idx", "prompt_vec", "prompt_plan")}}
            if prompt_plan:
                res_e["prompt_plan"] = {
                    "summary": prompt_plan["summary"],
                    "reason_label": prompt_plan["reason_label"],
                    "source": prompt_plan["source"],
                    "keywords": prompt_plan["keywords"],
                }
            if person_pool is not None:
                res_e["person_stats"] = {"total": watched_hidden, "shown": 0, "watched_hidden": watched_hidden, "scope": f.person_scope}
            return res_e
        ctx["dislike"] = None if all_person_mode else await self._dislike_vector(disliked)
        self._score(cands, um, ctx)
        cap_tv = 180 if (f.people_active or f.providers or f.countries or prompt_plan) else 120
        best = sorted(cands, key=lambda c: -c["score"])[:cap_tv]
        strict_tv_detail = bool(f.countries or f.providers or f.runtime_mode != "any")
        light_targets = best[:24] if (all_person_mode and not strict_tv_detail and len(best) > 24) else best
        lights = await asyncio.gather(*(self.tmdb.tv_light(c["tmdb_id"]) for c in light_targets))
        for c, d in zip(light_targets, lights):
            if d:
                c["episode_runtime"] = (d.get("episode_run_time") or [None])[0]
                c["seasons"] = d.get("number_of_seasons")
                c["status"] = d.get("status")
                c["countries"] = d.get("origin_country") or c.get("countries")
                c["provider_ids"] = provider_ids(d, region)
                c["imdb_id"] = (d.get("external_ids") or {}).get("imdb_id")
                kws = {k["name"].lower().strip() for k in (d.get("keywords") or {}).get("results", [])}
                c["kw"] = list(kws)
                for g, words in KEYWORD_GENRES.items():
                    if g not in c["genres"] and kws & set(words):
                        c["genres"] = c["genres"] + [g]
        best = [c for c in best if f.check(c, strict=(not all_person_mode or strict_tv_detail), tv=True)]
        if not all_person_mode:
            tv_floor = 4.8 if f.people_active else 6.0
            floored = [c for c in best if (self._eff(c) or 7) >= tv_floor or (f.only_watchlist and "watchlist" in c["sources"])]
            best = floored if (floored or not f.people_active) else best
        if not best:
            res_e = {"items": [], "context": {k: v for k, v in ctx.items() if k not in ("dislike", "recent", "recent_idx", "prompt_vec", "prompt_plan")}}
            if prompt_plan:
                res_e["prompt_plan"] = {
                    "summary": prompt_plan["summary"],
                    "reason_label": prompt_plan["reason_label"],
                    "source": prompt_plan["source"],
                    "keywords": prompt_plan["keywords"],
                }
            if person_pool is not None:
                res_e["person_stats"] = {"total": watched_hidden, "shown": 0, "watched_hidden": watched_hidden, "scope": f.person_scope}
            return res_e
        self._score(best, um, ctx)
        from .recommender import Recommender
        prompt_gated = False
        if prompt_plan and not all_person_mode:
            t1 = sorted([c for c in best if c.get("prompt_tier") == 1], key=lambda c: -c["score"])
            t2 = sorted([c for c in best if c.get("prompt_tier") == 2], key=lambda c: -c["score"])
            t3 = sorted([c for c in best if c.get("prompt_tier") == 3], key=lambda c: -c["score"])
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
                best = []
                prompt_gated = True
            elif t3:
                best = t3
                prompt_gated = True
        if not all_person_mode and not prompt_gated:
            best = Recommender._mood_gate(best, ctx, n, soft=bool(f.people_active or prompt_plan))
        if not f.only_watchlist and not f.people_active:
            best = Recommender._cap_watchlist(best, n, lambda c: "watchlist" in c["sources"])
        if all_person_mode:
            final = _sort_person_items(best, f.person_sort)[:n]
        else:
            final = Recommender._mmr(best, n, diversify_franchises=not f.people_active)
            if len(final) >= 2 and (self._eff(final[0]) or 7.0) < 7.0:
                for idx_swap in range(1, min(5, len(final))):
                    if (self._eff(final[idx_swap]) or 0) >= 7.0 and final[idx_swap]["score"] >= 0.80 * final[0]["score"]:
                        final[0], final[idx_swap] = final[idx_swap], final[0]
                        break
        items = await asyncio.gather(*(
            self._card(c, lang, region, fast=(all_person_mode and idx_c >= 24))
            for idx_c, c in enumerate(final)
        ))
        tp_raw = load_profile(profile_id) if profile_id else None
        tv_user_ratings = {int(s["tmdb_id"]): s.get("rating") for s in (tp_raw["shows"].values() if tp_raw else []) if s.get("tmdb_id")}
        scores = np.array([c["score"] for c in best])
        for it, c in zip(items, final):
            m = 60 + 38 * float((scores <= c["score"]).mean())
            eff = self._eff(c, it)
            if eff is not None:
                m = min(m, 72 if eff < 6.0 else 80 if eff < 6.5 else 88 if eff < 7.0 else 99)
            it["match"] = int(round(m))
            if it["tmdb_id"] in um["watched"]:
                it["watched"] = True
                if tv_user_ratings.get(it["tmdb_id"]):
                    it["rating"] = tv_user_ratings[it["tmdb_id"]]
        ctx_clean = {k: v for k, v in ctx.items() if k not in ("dislike", "recent", "recent_idx", "prompt_vec", "prompt_plan")}
        out_payload = {"items": items, "context": ctx_clean,
                       "user": {"kind": um["kind"], "name": um["name"], "shows": len(um["watched"])}}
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

    async def _dislike_vector(self, disliked):
        ids = [int(x) for x in list(disliked or [])[-40:]]
        if not ids or not self.tmdb.available:
            return None
        vecs = []
        for d in await asyncio.gather(*(self.tmdb.tv_light(t) for t in ids)):
            if d:
                vecs.append(self.e.vectorize(movie_genres([g["name"] for g in d.get("genres", [])]), d.get("overview")))
        if not vecs:
            return None
        t = sparse.csr_matrix(np.asarray(sparse.vstack(vecs).mean(axis=0)))
        nrm = sparse.linalg.norm(t)
        return t / nrm if nrm > 0 else None

    def _eff(self, c, card=None):
        im = (card or {}).get("imdb") or (self.imdb.get(c.get("imdb_id")) if c.get("imdb_id") else None)
        if im and im.get("votes", 0) >= 500:
            return im["rating"]
        if c.get("vote_average") and (c.get("vote_count") or 0) >= 100:
            return float(c["vote_average"])
        if im:
            return im["rating"]
        return float(c["vote_average"]) if c.get("vote_average") and (c.get("vote_count") or 0) >= 20 else None

    def _score(self, cands, um, ctx):
        V = sparse.vstack([self.e.vectorize(c["genres"], c["overview"]) for c in cands]).tocsr()
        quality = pct_rank(weighted_rating([c["vote_average"] for c in cands], [c["vote_count"] for c in cands], m=150, c=7.0))
        pop = pct_rank([math.log1p(c["popularity"] or 0) for c in cands])
        ext = pct_rank([min(len(c["seeds"]), 3) / 3 + (0.15 if "discover" in c["sources"] else 0) for c in cands])
        seed_sig = pct_rank([min(len(c["seeds"]), 4) / 4 for c in cands])
        pplan = ctx.get("prompt_plan")
        if um["taste"] is not None and not pplan:
            cb_raw = np.asarray((V @ um["taste"].T).todense()).ravel()
            base = 0.56 * pct_rank(cb_raw) + 0.24 * seed_sig + 0.17 * quality + 0.03 * pop
        else:
            cb_raw = np.zeros(len(cands))
            base = 0.55 * quality + 0.25 * pop + 0.2 * ext
        pos = [f for f in um["films"] if f["weight"] > 0][:40]
        sim_pos = np.asarray((V @ sparse.vstack([f["vec"] for f in pos]).T).todense()) if pos else None
        dis = ctx.get("dislike")
        sim_dis = pct_rank(np.asarray((V @ dis.T).todense()).ravel()) if dis is not None else np.zeros(len(cands))
        pvec = ctx.get("prompt_vec")
        sim_prompt_raw = np.asarray((V @ pvec.T).todense()).ravel() if pvec is not None else np.zeros(len(cands))
        sim_prompt = pct_rank(sim_prompt_raw) if pvec is not None else np.zeros(len(cands))
        for k, c in enumerate(cands):
            reasons = []
            b = base[k]
            in_wl = c["tmdb_id"] in um["watchlist"] or "watchlist" in c["sources"]
            if in_wl:
                b += 0.04
                reasons.append(("watchlist", None))
            eff = self._eff(c)
            if eff is not None and eff < 7.0 and not (in_wl and ctx.get("only_watchlist")):
                b *= 0.4 if eff < 6.0 else (0.68 + 0.32 * (eff - 6.0))
            mult, ctx_reasons = (1.0, []) if pplan else self.e.context.score(ctx, c["genres"], None, c["year"])
            ep = c.get("episode_runtime")
            if ep and not pplan:
                short, mid, long_ = EPISODE_PRIOR.get(ctx["device"], (1, 1, 1))
                f = short if ep <= 35 else (mid if ep <= 55 else long_)
                if ctx["late"] and ep > 55:
                    f *= 0.9
                mult *= f
                if f > 1.05:
                    ctx_reasons.append(("episode", int(ep)))
            if not pplan:
                if sim_pos is not None and cb_raw[k] > 0:
                    j = int(np.argmax(sim_pos[k]))
                    if sim_pos[k, j] > 0.12:
                        reasons.append(("because", pos[j]["title"]))
                if c["seeds"] and not any(r[0] == "because" for r in reasons):
                    reasons.append(("tmdb_rec", c["seeds"][0]))
                reasons += [r for r in ctx_reasons if r[0] != "device"]
            if quality[k] > 0.9:
                reasons.append(("acclaimed", None))
            if "trending" in c["sources"] and not pplan:
                reasons.append(("trending", None))
            final = b * mult
            rec_idx = ctx.get("recent_idx") or {}
            if c["tmdb_id"] in rec_idx:
                total_r = max(1, len(rec_idx) - 1)
                age = (len(rec_idx) - 1 - rec_idx[c["tmdb_id"]]) / total_r
                final *= 0.25 + 0.60 * age
            if sim_dis[k] > 0.7:
                final *= 1 - 0.35 * (sim_dis[k] - 0.7) / 0.3
            if not pplan:
                final *= taste_genre_factor(um.get("genre_share"), c["genres"], ctx.get("chosen_genres", ()))
                sh_share = um.get("superhero_share")
                if sh_share is not None and sh_share < 0.04 and is_superhero(c.get("title"), c.get("kw")):
                    final *= 0.55
            mood = ctx.get("effective_mood")
            strong_kw = {"sad", "cry", "angry", "mindfuck", "survival", "true_story", "dark_comedy", "psych_thriller", "crime_noir", "inspiring"}
            if mood in ("scifi_epic", "epic") and is_superhero(c.get("title"), c.get("kw")):
                final *= 0.55
            if mood_keyword_ids(mood):
                if c.get("mood_kw") or mood_keyword_hit(mood, c.get("kw")):
                    final *= 1.85 if mood in ("cry", "survival", "true_story", "mindfuck") else (1.55 if mood in strong_kw else 1.3)
                    c_r = ("tearjerker", None) if mood in ("sad", "cry") else ("mood_kw", mood)
                    reasons.insert(0, c_r)
                else:
                    final *= 0.55 if mood in ("cry", "true_story", "survival", "mindfuck") else (0.76 if mood in strong_kw else 0.92)
            # TMDB lumps "Sci-Fi & Fantasy" together: separate sci-fi / thought-provoking from fantasy romances
            if mood in ("thoughtful", "mindfuck", "scifi_epic"):
                if "Fantasy" in c["genres"] and mood != "scifi_epic":
                    final *= 0.6
                if "Romance" in c["genres"]:
                    final *= 0.7
            elif mood == "fantasy_world" and mood_keyword_hit("scifi_epic", c.get("kw")) and not mood_keyword_hit("fantasy_world", c.get("kw")):
                final *= 0.7
            if ctx.get("effective_mood") == "scared" and "Horror" in c["genres"]:
                final *= 1.4                     # "scare me": real horror before crime thrillers
            if ctx.get("discovery") == "gems":
                final *= 1.2 - 0.7 * pop[k]
            elif ctx.get("discovery") == "popular":
                final *= 0.7 + 0.6 * pop[k]
            if ctx.get("seed"):
                jitter = 1 + 0.22 * float(np.random.default_rng((int(ctx["seed"]) * 1000003 + c["tmdb_id"]) % (2**32)).standard_normal())
                final *= max(0.55, min(1.55, jitter))
            if c.get("picked_actors") and not c.get("picked_directors"):
                max_eps = max(epc for _, epc in c["picked_actors"])
                final *= 1.08 if max_eps >= 4 else (0.94 if max_eps >= 2 else 0.65)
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
            if ctx.get("rewatch_fallback") and c["tmdb_id"] in um["watched"]:
                reasons.append(("rewatch_pick", None))
            c["score"] = float(final)
            c["reasons"] = reasons
            c["_vec"] = V[k]

    def _providers(self, d, region):
        from .recommender import Recommender
        return Recommender._providers(d, region)

    async def _card(self, c, lang, region, fast=False):
        d = (await self.tmdb.tv_light(c["tmdb_id"], lang)) if not fast else None
        imdb_id = c.get("imdb_id") or ((d or {}).get("external_ids") or {}).get("imdb_id")
        raw_title = (d or {}).get("name") or c.get("loc_title") or c["title"] or ""
        orig_title = (d or {}).get("original_name") or c.get("loc_orig")
        title = raw_title.strip("\u200e\u200f\u202a\u202c ")
        from .recommender import is_latin
        if not lang.startswith("en") and orig_title and title == orig_title and not is_latin(title):
            if c.get("title") and is_latin(c["title"]):
                title = c["title"]
            elif not fast:
                en = await self.tmdb.tv_light(c["tmdb_id"], "en-US")
                title = (en or {}).get("name") or title
        return {"tmdb_id": c["tmdb_id"], "media": "tv", "title": title, "year": c["year"],
                "overview": (d or {}).get("overview") or c.get("loc_overview") or c["overview"], "genres": c["genres"],
                "runtime": c.get("episode_runtime"), "seasons": c.get("seasons"), "status": c.get("status"),
                "poster": img((d or {}).get("poster_path") or c.get("loc_poster") or c["poster_path"]),
                "backdrop": img((d or {}).get("backdrop_path") or c.get("backdrop_path"), "w1280"),
                "tmdb_rating": round(float(c["vote_average"] or 0), 1) or None,
                "imdb": self.imdb.get(imdb_id), "imdb_id": imdb_id,
                "reasons": [{"code": k, "value": v} for k, v in c["reasons"]][:4],
                "providers": self._providers(d, region) if d else None, "score": round(c["score"], 4)}

    # ------------------------------------------------------------- details
    async def details(self, tv_id, lang="en-US", region="TR", profile_id=None):
        d = await self.tmdb.tv_details(tv_id, lang)
        if not d:
            return None
        if not d.get("overview") and lang != "en-US":
            en = await self.tmdb.get(f"/tv/{tv_id}", language="en-US")
            d["overview"] = (en or {}).get("overview")
        vids = [v for v in (d.get("videos") or {}).get("results", []) if v.get("site") == "YouTube"]
        vids.sort(key=lambda v: (v.get("type") != "Trailer", not v.get("official"), -(v.get("size") or 0),
                                 v.get("iso_639_1") not in (lang[:2], "en")))
        imdb_id = (d.get("external_ids") or {}).get("imdb_id")
        cert = next((r.get("rating") for r in (d.get("content_ratings") or {}).get("results", [])
                     if r.get("iso_3166_1") == region and r.get("rating")), None)
        cast = (d.get("aggregate_credits") or {}).get("cast", [])[:15]
        nxt = d.get("next_episode_to_air") or {}
        out = {
            "tmdb_id": tv_id, "media": "tv", "title": d.get("name"), "original_title": d.get("original_name"),
            "tagline": d.get("tagline"), "overview": d.get("overview"), "year": _year(d.get("first_air_date")),
            "release_date": d.get("first_air_date"), "last_air_date": d.get("last_air_date"),
            "runtime": (d.get("episode_run_time") or [None])[0], "genres": movie_genres([g["name"] for g in d.get("genres", [])]),
            "poster": img(d.get("poster_path")), "backdrop": img(d.get("backdrop_path"), "original"),
            "tmdb_rating": round(d.get("vote_average") or 0, 1), "tmdb_votes": d.get("vote_count"),
            "imdb_id": imdb_id, "imdb": self.imdb.get(imdb_id), "certification": cert,
            "seasons": d.get("number_of_seasons"), "episodes": d.get("number_of_episodes"), "status": d.get("status"),
            "networks": [{"name": n["name"], "logo": img(n.get("logo_path"), "w92")} for n in d.get("networks", [])][:3],
            "directors": [c["name"] for c in d.get("created_by", [])],
            "director_list": [{"id": c.get("id"), "name": c["name"], "photo": img(c.get("profile_path"), "w185")}
                              for c in d.get("created_by", [])],
            "languages": [l.get("english_name") for l in d.get("spoken_languages", [])],
            "keywords": [k["name"] for k in (d.get("keywords") or {}).get("results", [])][:14],
            "cast": [{"id": c.get("id"), "name": c["name"], "character": (c.get("roles") or [{}])[0].get("character"),
                      "photo": img(c.get("profile_path"), "w185")} for c in cast],
            "trailer": vids[0]["key"] if vids else None,
            "videos": [{"key": v["key"], "name": v["name"], "type": v["type"], "lang": v.get("iso_639_1")} for v in vids[:6]],
            "providers": self._providers(d, region),
            "season_list": [{"name": s["name"], "episodes": s.get("episode_count"), "year": _year(s.get("air_date")),
                             "poster": img(s.get("poster_path"), "w185")} for s in d.get("seasons", []) if s.get("season_number")],
            "next_episode": {"name": nxt.get("name"), "date": nxt.get("air_date"), "season": nxt.get("season_number"),
                             "episode": nxt.get("episode_number")} if nxt else None,
            "tmdb_url": f"https://www.themoviedb.org/tv/{tv_id}",
            "imdb_url": f"https://www.imdb.com/title/{imdb_id}/" if imdb_id else None,
        }
        from .recommender import is_latin
        if not lang.startswith("en") and out["title"] == out["original_title"] and not is_latin(out["title"]):
            en = await self.tmdb.tv_light(tv_id, "en-US")
            out["title"] = (en or {}).get("name") or out["title"]
        p = load_profile(profile_id) if profile_id else None
        if p:
            s = p["shows"].get(str(tv_id))
            if s:
                out["user"] = {"rating": s.get("rating"), "liked": s.get("liked"), "watched_date": s.get("watched_date"),
                               "review": s.get("review")}
            out["in_watchlist"] = str(tv_id) in p["watchlist"]
        return out

    async def similar(self, tv_id, lang="en-US", region="TR", profile_id=None, n=12):
        um = self.build_user(profile_id)
        res = await self.tmdb.tv_recommendations(tv_id) or []
        cands = [self._cand(r, "tmdb_rec") for r in res if r["id"] not in um["watched"] and r["id"] != tv_id]
        lights = await asyncio.gather(*(self.tmdb.tv_light(c["tmdb_id"]) for c in cands))
        for c, d in zip(cands, lights):
            if d:
                c["imdb_id"] = (d.get("external_ids") or {}).get("imdb_id")
        cands = [c for c in cands if (self._eff(c) or 7) >= 6.0][:n]     # same quality floor as recommendations
        for c in cands:
            c["score"], c["reasons"] = 0, []
        return await asyncio.gather(*(self._card(c, lang, region) for c in cands))

    async def search(self, q, lang="en-US"):
        return [{"tmdb_id": r["id"], "media": "tv", "title": r.get("name"), "year": _year(r.get("first_air_date")),
                 "poster": img(r.get("poster_path"), "w342"), "tmdb_rating": r.get("vote_average")}
                for r in (await self.tmdb.tv_search(q, lang))[:20]]
