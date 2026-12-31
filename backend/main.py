"""
CineMood API (FastAPI). Serves the web/PWA frontend and a JSON API that a future
mobile app can reuse unchanged.
"""
import asyncio
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .context import MOODS
from .engine import Engine
from .filters import Filters
from .external_ratings import IMDbRatings, OMDb
from .llm import LLMPlanner
from .recommender import Recommender
from .tmdb import TMDB
from .tv import TVRecommender
from . import weather as weather_api

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting CineMood…")
    from . import storage
    storage.restore()
    engine = Engine()
    engine.initialize()
    tmdb = TMDB()
    ok = await tmdb.start()
    if ok:
        print("   ✓ TMDB connected")
    elif not tmdb.api_key:
        print("   ⚠ TMDB_API_KEY not set – offline mode. Copy .env.example to .env and add your free key (https://www.themoviedb.org/settings/api) or enter it in the web UI.")
    else:
        print("   ⚠ TMDB unavailable (invalid key / no network) – offline mode")
    imdb = IMDbRatings()
    imdb.start_background()
    llm = LLMPlanner()
    await llm.start()
    llm_st = llm.status()
    if llm_st["configured"]:
        print(f"   ✓ LLM connected ({llm_st['provider']}: {llm_st['model']})")
    else:
        print("   ℹ LLM not configured – free-text search uses built-in heuristic matcher (configure Gemini / Ollama in UI or .env)")
    state["rec"] = Recommender(engine, tmdb, imdb, OMDb(), llm=llm)
    state["tv"] = TVRecommender(engine, tmdb, imdb, llm=llm)
    state["rec"].tv = state["tv"]
    state["tmdb"] = tmdb
    state["imdb"] = imdb
    state["llm"] = llm
    print("✅ Ready → http://127.0.0.1:8000")
    yield
    await llm.close()
    await tmdb.close()


app = FastAPI(title="CineMood API", version="2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def no_stale_assets(request, call_next):
    """Browsers heuristically cache files without Cache-Control and may keep an old app.js after an update."""
    response = await call_next(request)
    p = request.url.path
    if p.startswith("/assets/") or p in ("/sw.js", "/manifest.webmanifest"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.middleware("http")
async def password_gate(request, call_next):
    """Optional shared password (APP_PASSWORD) for internet-hosted instances. Only the JSON API is gated."""
    import hmac
    from fastapi.responses import JSONResponse
    path = request.url.path
    # /api/poster only redirects to public TMDB images, so it stays open (no password in image URLs)
    public = path in ("/api/health", "/api/auth") or path.startswith("/api/poster/")
    if path.startswith("/api/") and not public:
        if config.REQUIRE_PASSWORD and not config.APP_PASSWORD:
            return JSONResponse({"detail": "set_app_password"}, status_code=503)
        if config.APP_PASSWORD and not hmac.compare_digest(request.headers.get("x-cinemood-key", ""), config.APP_PASSWORD):
            return JSONResponse({"detail": "auth_required"}, status_code=401)
    return await call_next(request)


@app.post("/api/auth")
async def auth(req: dict):
    import hmac
    ok = not config.APP_PASSWORD or hmac.compare_digest(str(req.get("key", "")), config.APP_PASSWORD)
    if not ok:
        await asyncio.sleep(1.5)          # slows down password guessing
        raise HTTPException(401, "wrong_password")
    return {"ok": True}


def rec() -> Recommender:
    return state["rec"]


def lang_code(lang):
    return "tr-TR" if (lang or "").lower().startswith("tr") else "en-US"


# ----------------------------------------------------------------------------- models
class RecommendRequest(BaseModel):
    profile_id: Optional[str] = None
    partner_id: Optional[str] = None      # "watch together" second Letterboxd profile
    ml_user_id: Optional[int] = None
    mood: str = "normal"
    strategy: str = Field("match", pattern="^(match|lift)$")
    device: str = Field("tv", pattern="^(phone|tablet|desktop|tv)$")
    companion: str = Field("alone", pattern="^(alone|partner|friends|family)$")
    hour: int = Field(20, ge=0, le=23)
    weekday: int = Field(6, ge=1, le=7)       # ISO: 1=Mon … 7=Sun
    month: int = Field(1, ge=1, le=12)
    n: int = Field(20, ge=1, le=200)
    lang: str = "tr"
    region: str = config.DEFAULT_REGION
    exclude: List[int] = []
    max_runtime: Optional[int] = None
    only_new: bool = False
    runtime_mode: str = Field("any", pattern="^(any|short|lt90|90to120|gt120)$")
    genres: List[str] = []
    exclude_genres: List[str] = []
    countries: List[str] = []
    year_from: Optional[int] = Field(None, ge=1900, le=2100)
    year_to: Optional[int] = Field(None, ge=1900, le=2100)
    min_rating: Optional[float] = Field(None, ge=0, le=10)
    providers: List[int] = []
    actors: List[int] = []
    directors: List[int] = []
    people_mode: str = Field("any", pattern="^(any|all)$")
    person_scope: str = Field("recommend", pattern="^(recommend|all)$")
    person_sort: str = Field("score", pattern="^(score|popular|newest|oldest)$")
    person_names: dict = {}
    recent: List[int] = []                   # shown recently -> mildly pushed down, so a new request gives a fresh mix
    only_watchlist: bool = False
    disliked: List[int] = []                 # "not interested" films -> similar ones are pushed down
    weather_kind: Optional[str] = Field(None, pattern="^(sunny|cloudy|rainy|snowy|stormy|foggy)$")
    weather_temp: Optional[float] = None
    discovery: str = Field("balanced", pattern="^(popular|balanced|gems)$")
    prompt: Optional[str] = Field(None, max_length=300)
    seed: Optional[int] = Field(None, ge=0, le=2**31)
    round: int = Field(0, ge=0, le=50)       # how many times "recommend different" was pressed

    def weather(self):
        return {"kind": self.weather_kind, "temp": self.weather_temp} if self.weather_kind else None

    def filters(self):
        return Filters(runtime_mode=self.runtime_mode, genres=self.genres, exclude_genres=self.exclude_genres,
                       countries=[c.upper() for c in self.countries],
                       year_from=self.year_from or (2015 if self.only_new else None), year_to=self.year_to,
                       min_rating=self.min_rating, max_runtime=getattr(self, "max_runtime", None),
                       providers=self.providers, region=self.region.upper(), only_watchlist=self.only_watchlist,
                       actors=self.actors, directors=self.directors, people_mode=self.people_mode,
                       person_scope=self.person_scope, person_sort=self.person_sort,
                       person_names=self.person_names)


class ConnectRequest(BaseModel):
    username: str


class TVRecommendRequest(BaseModel):
    profile_id: Optional[str] = None
    mood: str = "normal"
    strategy: str = Field("match", pattern="^(match|lift)$")
    device: str = Field("tv", pattern="^(phone|tablet|desktop|tv)$")
    companion: str = Field("alone", pattern="^(alone|partner|friends|family)$")
    hour: int = Field(20, ge=0, le=23)
    weekday: int = Field(6, ge=1, le=7)
    month: int = Field(1, ge=1, le=12)
    n: int = Field(20, ge=1, le=200)
    lang: str = "tr"
    region: str = config.DEFAULT_REGION
    exclude: List[int] = []
    only_new: bool = False
    runtime_mode: str = Field("any", pattern="^(any|short|lt90|90to120|gt120)$")
    genres: List[str] = []
    exclude_genres: List[str] = []
    countries: List[str] = []
    year_from: Optional[int] = Field(None, ge=1900, le=2100)
    year_to: Optional[int] = Field(None, ge=1900, le=2100)
    min_rating: Optional[float] = Field(None, ge=0, le=10)
    providers: List[int] = []
    actors: List[int] = []
    directors: List[int] = []
    people_mode: str = Field("any", pattern="^(any|all)$")
    person_scope: str = Field("recommend", pattern="^(recommend|all)$")
    person_sort: str = Field("score", pattern="^(score|popular|newest|oldest)$")
    person_names: dict = {}
    recent: List[int] = []                   # shown recently -> mildly pushed down, so a new request gives a fresh mix
    only_watchlist: bool = False
    disliked: List[int] = []                 # "not interested" films -> similar ones are pushed down
    weather_kind: Optional[str] = Field(None, pattern="^(sunny|cloudy|rainy|snowy|stormy|foggy)$")
    weather_temp: Optional[float] = None
    discovery: str = Field("balanced", pattern="^(popular|balanced|gems)$")
    prompt: Optional[str] = Field(None, max_length=300)
    seed: Optional[int] = Field(None, ge=0, le=2**31)
    round: int = Field(0, ge=0, le=50)       # how many times "recommend different" was pressed

    def weather(self):
        return {"kind": self.weather_kind, "temp": self.weather_temp} if self.weather_kind else None

    def filters(self):
        return Filters(runtime_mode=self.runtime_mode, genres=self.genres, exclude_genres=self.exclude_genres,
                       countries=[c.upper() for c in self.countries],
                       year_from=self.year_from or (2015 if self.only_new else None), year_to=self.year_to,
                       min_rating=self.min_rating, max_runtime=getattr(self, "max_runtime", None),
                       providers=self.providers, region=self.region.upper(), only_watchlist=self.only_watchlist,
                       actors=self.actors, directors=self.directors, people_mode=self.people_mode,
                       person_scope=self.person_scope, person_sort=self.person_sort,
                       person_names=self.person_names)


class LogShowRequest(BaseModel):
    profile_id: Optional[str] = None
    tmdb_id: int
    rating: Optional[float] = Field(None, ge=0.5, le=5)
    liked: bool = False
    status: str = Field("watched", pattern="^(watched|watchlist|remove)$")


class TmdbSetupRequest(BaseModel):
    api_key: str


class LlmSetupRequest(BaseModel):
    provider: str = Field(..., pattern="^(gemini|ollama|openai|groq|none)$")
    api_key: str = ""
    model: str = ""
    base_url: str = ""


def _save_env_value(key: str, value: str):
    """Update or insert KEY=VALUE in ROOT_DIR/.env (creating it from .env.example if absent)."""
    env_path = config.ROOT_DIR / ".env"
    example_path = config.ROOT_DIR / ".env.example"
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    elif example_path.exists():
        lines = example_path.read_text(encoding="utf-8").splitlines()
    else:
        lines = []
    prefix = f"{key}="
    replaced = False
    out = []
    for line in lines:
        if line.lstrip().startswith(prefix) and not line.lstrip().startswith("#"):
            out.append(f"{key}={value}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"{key}={value}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- API
@app.get("/api/health")
async def health():
    r = rec()
    if not r.tmdb.available and r.tmdb.api_key:
        await r.tmdb.ensure_available()
    return {"ok": True, "version": "2.3", "auth": bool(config.APP_PASSWORD), "tmdb": r.tmdb.available,
            "tmdb_configured": bool(r.tmdb.api_key), "can_setup_tmdb": not config.REQUIRE_PASSWORD,
            "llm": state["llm"].status(), "can_setup_llm": not config.REQUIRE_PASSWORD,
            "imdb": r.imdb.ready, "omdb": bool(r.omdb.key),
            "catalog": len(r.e.catalog), "region": config.DEFAULT_REGION,
            "moods": list(MOODS.keys()), "ml_users": sorted(int(u) for u in r.e.ratings["userId"].unique())}


@app.get("/api/llm/local-models")
async def llm_local_models(request: Request):
    host = request.client.host if request.client else ""
    if config.REQUIRE_PASSWORD or host not in ("127.0.0.1", "::1", "localhost"):
        return []
    return await state["llm"].list_local_models()


@app.post("/api/setup/llm")
async def setup_llm(req: LlmSetupRequest, request: Request):
    """Allow local users to configure Gemini / Ollama / OpenAI / Groq live into .env (never committed to Git)."""
    host = request.client.host if request.client else ""
    if config.REQUIRE_PASSWORD or host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "setup_local_only")
    for field_val in (req.api_key, req.model, req.base_url):
        if "\n" in (field_val or "") or "\r" in (field_val or ""):
            raise HTTPException(400, "invalid_llm_key")
    ok, err, env_updates = await state["llm"].configure(req.provider, req.api_key, req.model, req.base_url)
    if not ok:
        raise HTTPException(400, err or "invalid_llm_key")
    for k, v in env_updates.items():
        _save_env_value(k, v)
    return {"ok": True, "llm": state["llm"].status()}


@app.post("/api/setup/tmdb")
async def setup_tmdb(req: TmdbSetupRequest, request: Request):
    """Allow local users to save their own TMDB API key into .env on first run."""
    host = request.client.host if request.client else ""
    if config.REQUIRE_PASSWORD or host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "setup_local_only")
    key = (req.api_key or "").strip()
    if not key or "\n" in key or "\r" in key:
        raise HTTPException(400, "invalid_tmdb_key")
    ok = await state["tmdb"].set_key(key)
    if not ok:
        raise HTTPException(400, "invalid_tmdb_key")
    _save_env_value("TMDB_API_KEY", key)
    return {"ok": True, "tmdb": True}


@app.post("/api/letterboxd/connect")
async def connect(req: ConnectRequest):
    try:
        p = await rec().connect_letterboxd(req.username)
    except ValueError:
        raise HTTPException(400, "invalid_username")
    except LookupError:
        raise HTTPException(404, "user_not_found")
    except Exception as ex:
        raise HTTPException(502, f"letterboxd_unreachable: {ex}")
    return rec().profile_view(p["id"])


@app.post("/api/letterboxd/import")
async def import_export(file: UploadFile = File(...), profile_id: Optional[str] = Form(None)):
    content = await file.read()
    if len(content) > 30 * 1024 * 1024:
        raise HTTPException(413, "file_too_large")
    try:
        p = await rec().import_export(file.filename or "upload.zip", content, profile_id)
    except Exception as ex:
        raise HTTPException(400, f"invalid_export: {ex}")
    return rec().profile_view(p["id"])


@app.get("/api/profile/{pid}")
async def profile(pid: str):
    v = rec().profile_view(pid)
    if not v:
        raise HTTPException(404, "profile_not_found")
    return v


@app.post("/api/profile/{pid}/refresh")
async def refresh(pid: str):
    p = rec().get_profile(pid)
    if not p or not p.get("username"):
        raise HTTPException(404, "profile_not_found")
    await rec().connect_letterboxd(p["username"])
    return rec().profile_view(pid)


@app.post("/api/recommend")
async def recommend(req: RecommendRequest):
    return await rec().recommend(
        profile_id=req.profile_id, ml_user_id=req.ml_user_id, mood=req.mood, strategy=req.strategy,
        device=req.device, companion=req.companion, hour=req.hour, weekday=req.weekday, month=req.month,
        n=req.n, lang=lang_code(req.lang), region=req.region.upper(), exclude=req.exclude, filters=req.filters(),
        partner_id=req.partner_id, weather=req.weather(), discovery=req.discovery, seed=req.seed,
        round_=req.round, disliked=req.disliked, recent=req.recent, prompt=req.prompt)


class LogMovieRequest(BaseModel):
    profile_id: str
    tmdb_id: int
    rating: Optional[float] = Field(None, ge=0.5, le=5)
    liked: bool = False
    status: str = Field("watched", pattern="^(watched|watchlist|remove)$")


@app.post("/api/movie/log")
async def movie_log(req: LogMovieRequest):
    try:
        p = await rec().log_movie(req.profile_id, req.tmdb_id, req.rating, req.liked, req.status)
    except LookupError:
        raise HTTPException(404, "profile_not_found")
    return rec().profile_view(p["id"])


@app.get("/api/movie/{tmdb_id}")
async def movie(tmdb_id: int, lang: str = "tr", region: str = config.DEFAULT_REGION, profile_id: Optional[str] = None):
    d = await rec().movie_details(tmdb_id, lang_code(lang), region.upper(), profile_id)
    if not d:
        raise HTTPException(404, "movie_not_found")
    return d


@app.get("/api/movie/{tmdb_id}/similar")
async def similar(tmdb_id: int, lang: str = "tr", region: str = config.DEFAULT_REGION,
                  profile_id: Optional[str] = None):
    return await rec().similar(tmdb_id, lang_code(lang), region.upper(), profile_id)


# Streaming services shown in the filter: subscription / free services only (no rent-or-buy stores),
# variants ("with Ads", channel add-ons) merged into one chip. Order = how popular they are in Turkey.
import re as _re
PROVIDER_GROUPS = [
    ("netflix", "Netflix", r"^netflix"),
    ("prime", "Amazon Prime Video", r"^amazon prime video"),
    ("disney", "Disney+", r"^disney"),
    ("hbomax", "HBO Max (BluTV)", r"^(hbo max|max)( |$)"),
    ("tabii", "tabii", r"^tabii"),
    ("bein", "beIN CONNECT", r"^bein"),   # in Turkey beIN CONNECT is now TOD
    ("tod", "TOD (beIN CONNECT)", r"^tod( |$)"),
    ("exxen", "Exxen", r"^exxen"),
    ("gain", "GAİN", r"^gain"),
    ("tvplus", "TV+", r"^(tv\+|tv plus|turkcell)"),
    ("blutv", "BluTV", r"^blu ?tv"),
    ("puhutv", "puhutv", r"^puhu"),
    ("tivibu", "Tivibu", r"tivibu"),
    ("dsmart", "D-Smart GO", r"^d-?smart"),
    ("appletv", "Apple TV+", r"^apple tv(\+| plus)"),
    ("mubi", "MUBI", r"^mubi"),
    ("youtube", "YouTube Premium", r"^youtube premium"),
    ("crunchyroll", "Crunchyroll", r"^crunchyroll"),
    ("paramount", "Paramount+", r"^paramount"),
    ("skyshowtime", "SkyShowtime", r"^skyshowtime"),
    ("hulu", "Hulu", r"^hulu$"),
    ("peacock", "Peacock", r"^peacock"),
    ("now", "NOW", r"^now( tv)?$"),
]


@app.get("/api/providers")
async def providers(region: str = config.DEFAULT_REGION, media: str = "movie"):
    t = state["tmdb"]
    if not t.available:
        return []
    region = region.upper()
    from .tmdb import img
    found = {}
    for kind in ("movie", "tv"):          # one list for movies and series
        d = await t.get(f"/watch/providers/{kind}", watch_region=region, ttl=7 * 24 * 3600)
        for p in (d or {}).get("results", []):
            name = (p.get("provider_name") or "").strip()
            if "channel" in name.lower() and not name.lower().startswith(("netflix", "hbo")):
                continue                    # "X Amazon Channel" add-ons
            for key, label, pattern in PROVIDER_GROUPS:
                if _re.search(pattern, name, _re.I):
                    g = found.setdefault(key, {"key": key, "name": label, "ids": [], "logo": None,
                                               "prio": (p.get("display_priorities") or {}).get(region, 999)})
                    if p["provider_id"] not in g["ids"]:
                        g["ids"].append(p["provider_id"])
                    if not g["logo"] or name.lower() == label.lower():
                        g["logo"] = img(p.get("logo_path"), "w92")
                    break
    order = [k for k, _, _ in PROVIDER_GROUPS]
    groups = sorted(found.values(), key=lambda g: order.index(g["key"]))
    return [{"key": g["key"], "name": g["name"], "ids": g["ids"], "logo": g["logo"], "id": g["ids"][0]} for g in groups]


@app.post("/api/letterboxd/partner")
async def partner(req: ConnectRequest):
    """Connect a second Letterboxd account for 'watch together' (group) recommendations."""
    try:
        p = await rec().connect_letterboxd(req.username)
    except LookupError:
        raise HTTPException(404, "user_not_found")
    except ValueError:
        raise HTTPException(400, "invalid_username")
    except Exception as ex:
        raise HTTPException(502, f"letterboxd_unreachable: {ex}")
    v = rec().profile_view(p["id"])
    return {"id": v["id"], "display_name": v["display_name"], "username": v["username"], "stats": v["stats"]}


@app.get("/api/poster/{tmdb_id}")
async def poster(tmdb_id: int, media: str = "movie", size: str = "w342"):
    """Fresh poster for items whose stored poster path is outdated (old Kaggle metadata)."""
    t = state["tmdb"]
    if size not in ("w185", "w342", "w500"):
        size = "w342"
    d = await t.get(f"/{'tv' if media == 'tv' else 'movie'}/{tmdb_id}", language="en-US") if t.available else None
    if d and d.get("poster_path"):
        return RedirectResponse(f"https://image.tmdb.org/t/p/{size}{d['poster_path']}", status_code=302,
                                headers={"Cache-Control": "public, max-age=604800"})
    return Response(status_code=404)


@app.get("/api/weather")
async def get_weather(lat: Optional[float] = None, lon: Optional[float] = None, city: Optional[str] = None,
                      lang: str = "tr"):
    try:
        w = await weather_api.current(lat, lon, city, lang)
    except Exception:
        w = None
    if not w:
        raise HTTPException(404, "weather_unavailable")
    return w


@app.get("/api/search")
async def search(q: str, lang: str = "tr"):
    return await rec().search(q, lang_code(lang))


@app.get("/api/person/search")
async def person_search(q: str, role: str = "any", lang: str = "tr"):
    return await rec().search_people(q, role=role, lang=lang_code(lang))


# ----------------------------------------------------------------------------- TV series
def tv() -> TVRecommender:
    return state["tv"]


@app.post("/api/tv/import")
async def tv_import(file: UploadFile = File(...), profile_id: Optional[str] = Form(None)):
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "file_too_large")
    try:
        p = await tv().import_csv(profile_id, content)
    except ValueError as ex:
        raise HTTPException(400, str(ex))
    return tv().profile_view(p["id"])


@app.get("/api/tv/profile/{pid}")
async def tv_profile(pid: str):
    v = tv().profile_view(pid)
    if not v:
        raise HTTPException(404, "profile_not_found")
    return v


@app.post("/api/tv/log")
async def tv_log(req: LogShowRequest):
    try:
        p = await tv().log_show(req.profile_id, req.tmdb_id, req.rating, req.liked, req.status)
    except ValueError:
        raise HTTPException(400, "invalid_profile")
    return tv().profile_view(p["id"])


@app.post("/api/tv/recommend")
async def tv_recommend(req: TVRecommendRequest):
    return await tv().recommend(
        profile_id=req.profile_id, mood=req.mood, strategy=req.strategy, device=req.device, companion=req.companion,
        hour=req.hour, weekday=req.weekday, month=req.month, n=req.n, lang=lang_code(req.lang),
        region=req.region.upper(), exclude=req.exclude, filters=req.filters(),
        weather=req.weather(), discovery=req.discovery, seed=req.seed, round_=req.round,
        disliked=req.disliked, recent=req.recent, prompt=req.prompt)


@app.get("/api/tv/{tv_id}")
async def tv_details(tv_id: int, lang: str = "tr", region: str = config.DEFAULT_REGION, profile_id: Optional[str] = None):
    d = await tv().details(tv_id, lang_code(lang), region.upper(), profile_id)
    if not d:
        raise HTTPException(404, "show_not_found")
    return d


@app.get("/api/tv/{tv_id}/similar")
async def tv_similar(tv_id: int, lang: str = "tr", region: str = config.DEFAULT_REGION, profile_id: Optional[str] = None):
    return await tv().similar(tv_id, lang_code(lang), region.upper(), profile_id)


@app.get("/api/tv-search")
async def tv_search(q: str, lang: str = "tr"):
    return await tv().search(q, lang_code(lang))


# ----------------------------------------------------------------------------- frontend
app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIR / "assets"), name="assets")


@app.get("/manifest.webmanifest")
async def manifest():
    return FileResponse(config.FRONTEND_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js")
async def sw():
    return FileResponse(config.FRONTEND_DIR / "sw.js", media_type="application/javascript")


@app.get("/{path:path}")
async def spa(path: str):
    # cache-busting: asset URLs carry the files' modification time, so a browser never keeps running an old app.js
    from fastapi.responses import HTMLResponse
    html = (config.FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    for name in ("styles.css", "app.js", "i18n.js"):
        f = config.FRONTEND_DIR / "assets" / name
        html = html.replace(f"/assets/{name}", f"/assets/{name}?v={int(f.stat().st_mtime)}")
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})
