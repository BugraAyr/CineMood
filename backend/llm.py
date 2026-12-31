"""
Optional LLM query planner for natural-language movie/series requests
(e.g. "yılbaşı gecesi karlı havada sıcak ve nostaljik filmler").

Supports:
  - Google Gemini API (GEMINI_API_KEY)
  - Local Ollama / LM Studio (OLLAMA_URL + OLLAMA_MODEL)
  - OpenAI / OpenAI-compatible APIs (OPENAI_API_KEY)
  - Groq API (GROQ_API_KEY)
  - Zero-key heuristic fallback when no LLM is configured/reachable

All responses are cached locally on disk (24h) to keep latency & API usage low.
No API keys are ever hard-coded or returned to the frontend.
"""
import hashlib
import json
import re
import time

import httpx

from . import config
from .context import GENRE_NAME_TO_ID, MOODS

VALID_GENRES = set(GENRE_NAME_TO_ID.keys())
VALID_MOODS = set(MOODS.keys())

SYSTEM_PROMPT = """You are CineMood's film & TV recommendation planner.
Convert the user's natural-language watching request (in Turkish or English) into a structured JSON search plan for TMDB and a hybrid recommender.

Return ONLY valid JSON matching this exact schema (no markdown fences, no commentary, no thinking tags):
{
  "summary": "short 3-6 word summary of the user's request in the user's language",
  "mood": "choose the single best fit from: funny, dark_comedy, happy, cozy, relaxed, romantic, sad, cry, nostalgic, inspiring, thoughtful, mindfuck, bored, psych_thriller, crime_noir, angry, excited, survival, scifi_epic, fantasy_world, true_story, epic, scared, normal",
  "genres": ["1 to 3 TMDB English genre names from: Action, Adventure, Animation, Comedy, Crime, Documentary, Drama, Family, Fantasy, History, Horror, Music, Mystery, Romance, Science Fiction, Thriller, War, Western"],
  "exclude_genres": [],
  "keywords": ["1 to 3 ultra-specific lowercase English TMDB keywords — put the SINGLE most defining topic keyword FIRST (e.g. 'basketball', 'christmas', 'heist', 'time travel')"],
  "seed_titles": ["14 to 20 iconic, real, highly-rated movie or TV titles WITH release year in parentheses, e.g. 'Hustle (2022)', 'The Way Back (2020)', 'Coach Carter (2005)' that DIRECTLY match the user's exact request"],
  "countries": [],
  "year_from": null,
  "year_to": null,
  "max_runtime": null,
  "reason_label": "short 3-5 word badge in the user's language describing why a title fits the user's request"
}

Rules:
- Every single keyword and seed_title MUST directly match the user's specific topic — never add unrelated keywords.
- NEVER translate or literally interpret proper movie/TV titles. Keep proper titles verbatim.
- Leave exclude_genres as [] unless the user explicitly asks to exclude a genre (e.g. 'no horror', 'korku olmasın').
- Leave countries as [], and year_from / year_to / max_runtime as null unless the user explicitly mentions a country, decade/year, or duration.
- For media=tv put TV series in seed_titles; for media=movie put movies.
"""

# Lightweight Turkish + English fallback rules when no LLM API key / local model is active
FALLBACK_THEMES = [
    (r"(yılbaşı|yilbasi|yeni yıl|yeni yil|new year)", "cozy", ["Comedy", "Family", "Romance"],
     ["christmas", "new year's eve", "holiday"],
     ["Home Alone", "Klaus", "Love Actually", "The Holiday", "When Harry Met Sally...", "It's a Wonderful Life", "Elf", "The Holdovers", "The Apartment", "Die Hard"],
     "Yılbaşı gecesi atmosferine uygun", "Fits a New Year's Eve vibe"),
    (r"(noel|christmas|xmas|karlı|karli|kış|kis gecesi|snow)", "cozy", ["Family", "Comedy", "Drama"],
     ["christmas", "snow", "winter", "holiday", "cozy"],
     ["The Holdovers", "Klaus", "The Holiday", "Home Alone", "It's a Wonderful Life", "Edward Scissorhands", "Little Women", "Fargo"],
     "Karlı kış & tatil atmosferi", "Cozy winter & holiday vibe"),
    (r"(yağmur|yagmur|rain|sonbahar|autumn|hüzün|huzun)", "sad", ["Drama", "Romance", "Mystery"],
     ["rain", "melancholy", "autumn", "loneliness"],
     ["Before Sunset", "Lost in Translation", "Her", "Prisoners", "Blade Runner 2049", "In the Mood for Love", "Past Lives"],
     "Yağmurlu gün atmosferi", "Rainy-day atmosphere"),
    (r"(ağla|agla|mendil|hüngür|hungur|cry|tearjerker)", "cry", ["Drama", "Romance"],
     ["tearjerker", "grief", "tragedy", "self sacrifice"],
     ["Hachi: A Dog's Tale", "Grave of the Fireflies", "The Green Mile", "Life Is Beautiful", "Manchester by the Sea", "About Time", "Atonement"],
     "Ağlatan dokunaklı hikâye", "Heartbreaking tearjerker"),
    (r"(uzay|space|galaksi|mars|bilim kurgu|sci-?fi|cyberpunk|yapay zeka)", "scifi_epic", ["Science Fiction", "Adventure"],
     ["space travel", "space", "dystopia", "artificial intelligence", "cyberpunk"],
     ["Interstellar", "Arrival", "The Martian", "Blade Runner 2049", "Ex Machina", "Moon", "Gravity", "Dune"],
     "Uzay & bilim kurgu atmosferi", "Sci-fi & space atmosphere"),
    (r"(beyin yak|paradoks|zaman yolculu|time travel|time loop|ters köşe|ters kose|mind.?bend)", "mindfuck", ["Science Fiction", "Mystery", "Thriller"],
     ["time loop", "time travel", "plot twist", "alternate reality", "dream"],
     ["Inception", "Memento", "Coherence", "Predestination", "Shutter Island", "Donnie Darko", "Triangle", "Source Code"],
     "Beyin yakan kurgu", "Mind-bending twist"),
    (r"(mafya|soygun|heist|gangster|suç|suc|yeraltı|yeralti|noir)", "crime_noir", ["Crime", "Thriller"],
     ["heist", "mafia", "gangster", "neo-noir", "organized crime"],
     ["GoodFellas", "Heat", "The Departed", "Ocean's Eleven", "Snatch", "The Godfather", "L.A. Confidential", "Baby Driver"],
     "Suç & soygun atmosferi", "Crime & heist vibe"),
    (r"(yol filmi|road trip|seyahat|tatil|yaz|summer|deniz|travel)", "cozy", ["Adventure", "Comedy", "Drama"],
     ["road trip", "vacation", "summer", "friendship", "journey"],
     ["Little Miss Sunshine", "The Secret Life of Walter Mitty", "Before Sunrise", "Chef", "Call Me by Your Name", "Into the Wild", "Green Book"],
     "Yolculuk & kaçış hissi", "Road-trip & escape vibe"),
    (r"(korku|gerilim|hayalet|zombi|vampir|horror|scary|creepy)", "scared", ["Horror", "Thriller"],
     ["haunted house", "supernatural", "ghost", "psychological thriller", "cult"],
     ["Hereditary", "The Conjuring", "Get Out", "The Shining", "It Follows", "Sinister", "A Quiet Place"],
     "Tüyler ürperten gerilim", "Spine-chilling horror"),
    (r"(kahkaha|komik|güldür|guldur|eğlen|eglen|funny|comedy|absürt|absurt)", "funny", ["Comedy"],
     ["dark comedy", "satire", "buddy comedy", "slapstick"],
     ["Superbad", "The Grand Budapest Hotel", "Game Night", "Palm Springs", "Shaun of the Dead", "Knives Out", "The Nice Guys"],
     "Eğlenceli & kahkaha garantili", "Fun & guaranteed laughs"),
    (r"(aşk|ask|romantik|sevgili|date|romance|love)", "romantic", ["Romance", "Drama"],
     ["falling in love", "first love", "soulmates", "romantic comedy"],
     ["Before Sunrise", "La La Land", "About Time", "Pride & Prejudice", "Eternal Sunshine of the Spotless Mind", "Past Lives", "Notting Hill"],
     "Romantik gece seçimi", "Romantic night pick"),
    (r"(anime|animasyon|ghibli|miyazaki|animation)", "fantasy_world", ["Animation", "Fantasy"],
     ["magic", "coming of age", "fantasy world"],
     ["Spirited Away", "Your Name.", "Howl's Moving Castle", "Spider-Man: Into the Spider-Verse", "Princess Mononoke", "Coco", "Perfect Blue"],
     "Görsel açıdan büyüleyici animasyon", "Stunning animation"),
    (r"(savaş|savas|tarih|destansı|destansi|gladyatör|samuray|war|epic)", "epic", ["War", "History"],
     ["war", "battle", "soldier", "world war ii", "epic"],
     ["1917", "Saving Private Ryan", "Gladiator", "Braveheart", "Dunkirk", "All Quiet on the Western Front", "Hacksaw Ridge"],
     "Destansı tarih & savaş", "Grand epic & war"),
]

COUNTRY_HINTS = {
    "TR": r"\b(türk|turk|türkiye|turkiye|istanbul|anadolu|yeşilçam|yesilcam)\b",
    "KR": r"\b(kore|korean|seul|seoul|k-?drama)\b",
    "JP": r"\b(japon|japan|tokyo|anime|samuray|samurai)\b",
    "FR": r"\b(fransız|fransiz|fransa|paris|french)\b",
    "IT": r"\b(italyan|italya|italian|roma|rome)\b",
    "ES": r"\b(ispanyol|ispanya|spanish)\b",
    "DE": r"\b(alman|almanya|german|berlin)\b",
    "GB": r"\b(ingiliz|ingiltere|british|londra|london)\b",
    "IR": r"\b(iran|iranian|tahran)\b",
}


def _extract_json(text: str):
    text = (text or "").strip()
    # Strip Qwen3 / DeepSeek-R1 reasoning blocks before looking for JSON
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    text = re.sub(r"<think>.*$", "", text, flags=re.S | re.I).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                return None
        return None


def _sanitize_plan(raw: dict, prompt: str, lang: str, source: str):
    if not isinstance(raw, dict):
        raw = {}
    mood = str(raw.get("mood") or "normal").strip().lower()
    if mood not in VALID_MOODS:
        mood = "normal"
    genres = [g for g in (raw.get("genres") or []) if g in VALID_GENRES][:3]
    pl = (prompt or "").lower()
    has_neg_hint = bool(re.search(r"\b(olmas[ıi]n|olmadan|hari[çc]|istemiyorum|sevmem|d[ıi][şs][ıi]nda|no|not|without|except|avoid|minus)\b", pl))
    exclude_genres = [g for g in (raw.get("exclude_genres") or []) if g in VALID_GENRES and g not in genres][:3] if has_neg_hint else []
    keywords = []
    for k in (raw.get("keywords") or []):
        ks = re.sub(r"[_\-]+", " ", str(k).strip().lower()).strip()
        if ks and len(ks) <= 40 and ks not in keywords:
            keywords.append(ks)
    seeds = []
    for s in (raw.get("seed_titles") or []):
        ss = str(s).strip()
        if ss and len(ss) <= 100 and ss not in seeds:
            seeds.append(ss)
    # Guard against small/local LLMs hallucinating year/runtime/country filters the user never asked for
    has_country_hint = any(re.search(pat, pl) for pat in COUNTRY_HINTS.values()) or bool(
        re.search(r"\b(american|hollywood|european|asian|indian|bollywood|russian|nordic|scandinavian|spanish|mexican|brazilian|canadian|australian|chinese|hong kong|avrupa|asya|amerikan|rus|hint|iskandinav|meksika)\b", pl)
    )
    countries = [str(c).strip().upper() for c in (raw.get("countries") or []) if re.match(r"^[A-Za-z]{2}$", str(c).strip())][:3] if has_country_hint else []

    def _opt_int(v, lo, hi):
        try:
            iv = int(v)
            return iv if lo <= iv <= hi else None
        except (TypeError, ValueError):
            return None

    has_year_hint = bool(re.search(r"\b(?:19\d{2}|20\d{2}|[5-9]0['’]?(?:lar|ler|s)|2000['’]?(?:ler|s)|eski|klasik|yeni|güncel|guncel|son yıllar|old|classic|vintage|recent|modern|new|decade)\b", pl))
    y_from = _opt_int(raw.get("year_from"), 1900, 2100) if has_year_hint else None
    y_to = _opt_int(raw.get("year_to"), 1900, 2100) if has_year_hint else None
    if y_from and y_to and y_from > y_to:
        y_from, y_to = y_to, y_from
    has_rt_hint = bool(re.search(r"\b(dk|dakika|min|mins|minute|minutes|saat|hour|hours|kısa|kisa|short|quick|uzun|long|under\s+\d)\b", pl))
    max_rt = _opt_int(raw.get("max_runtime"), 20, 300) if has_rt_hint else None
    tr = (lang or "tr").lower().startswith("tr")
    summary = str(raw.get("summary") or prompt[:70]).strip()[:100]
    reason = str(raw.get("reason_label") or ("İsteğine özel" if tr else "Matches your request")).strip()[:80]
    return {
        "prompt": prompt,
        "summary": summary,
        "mood": mood,
        "genres": genres,
        "exclude_genres": exclude_genres,
        "keywords": keywords[:4],
        "seed_titles": seeds[:18],
        "countries": countries,
        "year_from": y_from,
        "year_to": y_to,
        "max_runtime": max_rt,
        "reason_label": reason,
        "source": source,
    }


def heuristic_plan(prompt: str, media: str = "movie", lang: str = "tr"):
    """Zero-API-key fallback planner for common Turkish & English watching scenarios."""
    p = (prompt or "").strip()
    pl = p.lower()
    tr = (lang or "tr").lower().startswith("tr")
    mood = "normal"
    genres, kws, seeds = [], [], []
    reason = None

    for pat, m, gs, ks, sds, r_tr, r_en in FALLBACK_THEMES:
        if re.search(pat, pl):
            if mood == "normal":
                mood = m
            for g in gs:
                if g not in genres:
                    genres.append(g)
            for k in ks:
                if k not in kws:
                    kws.append(k)
            if media == "movie":
                for s in sds:
                    if s not in seeds:
                        seeds.append(s)
            if not reason:
                reason = r_tr if tr else r_en

    countries = [cc for cc, pat in COUNTRY_HINTS.items() if re.search(pat, pl)][:2]
    y_from = y_to = max_rt = None
    # Decades like "90'lar", "80ler", "1990s"
    dm = re.search(r"\b(?:19)?([5-9]0)\s*['’]?(?:lar|ler|s)\b", pl)
    if dm:
        dec = 1900 + int(dm.group(1))
        y_from, y_to = dec, dec + 9
    elif re.search(r"\b2000\s*['’]?(?:ler|s)\b", pl):
        y_from, y_to = 2000, 2009
    elif re.search(r"\b(yeni|güncel|guncel|son yıllar|recent)\b", pl):
        y_from = 2020
    elif re.search(r"\b(eski|klasik|classic|vintage)\b", pl):
        y_to = 1999

    if re.search(r"(kısa film|kisa film|short film)", pl):
        max_rt = 40
    elif re.search(r"(90\s*dk|1\.5\s*saat|bir buçuk saat|kısa olsun|kisa olsun|under 90)", pl):
        max_rt = 95
    elif re.search(r"(2\s*saat(?:ten)?\s*(?:kısa|kisa|az)|under 2 hours|120\s*dk)", pl):
        max_rt = 120

    # Extract explicit reference title from "similar to X" / "like X" / "X gibi" / "X benzeri"
    ref_m = (
        re.search(r"(?:similar(?:\s+to|\s+like)?|movies?\s+like|films?\s+like|shows?\s+like|like)\s+[\"“']?([a-z0-9][a-z0-9'’:\- ]{2,45})", pl)
        or re.search(r"[\"“']?([a-z0-9][a-z0-9'’:\- ]{2,45})[\"”']?\s+(?:gibi|benzeri|tarz[ıi]|tad[ıi]nda)", pl)
    )
    if ref_m:
        ref_t = re.sub(r"\b(movies?|films?|shows?|series|ama|ve|but|under|with|please)\b.*$", "", ref_m.group(1)).strip(" ,.!?\"'’")
        if len(ref_t) >= 3 and ref_t not in [s.lower() for s in seeds]:
            seeds.insert(0, ref_t.title())

    # Add raw ASCII words >= 4 chars as extra keywords if nothing matched
    if not kws:
        words = [w for w in re.findall(r"[a-z]{4,}", pl) if w not in ("film", "films", "movie", "movies", "show", "series", "watch", "want", "like", "similar", "some", "give", "that", "this", "from", "good", "best")]
        kws = words[:6]

    return _sanitize_plan({
        "summary": p[:65],
        "mood": mood,
        "genres": genres[:3],
        "exclude_genres": [],
        "keywords": kws[:8],
        "seed_titles": seeds[:8],
        "countries": countries,
        "year_from": y_from,
        "year_to": y_to,
        "max_runtime": max_rt,
        "reason_label": reason or (f"“{p[:36]}”" if len(p) <= 36 else f"“{p[:33]}…”"),
    }, p, lang, source="fallback")


class LLMPlanner:
    def __init__(self):
        self.cache_dir = config.CACHE_DIR / "llm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.provider = config.LLM_PROVIDER
        self.gemini_key = config.GEMINI_API_KEY
        self.gemini_model = config.GEMINI_MODEL
        self.ollama_url = config.OLLAMA_URL
        self.ollama_model = config.OLLAMA_MODEL
        self.openai_key = config.OPENAI_API_KEY
        self.openai_base = config.OPENAI_BASE_URL
        self.openai_model = config.OPENAI_MODEL
        self.groq_key = config.GROQ_API_KEY
        self.groq_model = config.GROQ_MODEL
        self.client = None
        self._mem = {}

    async def start(self):
        self.client = httpx.AsyncClient(timeout=25.0, headers={"User-Agent": config.USER_AGENT})
        # Auto-pick active provider if LLM_PROVIDER wasn't explicitly set
        if not self.provider:
            if self.gemini_key:
                self.provider = "gemini"
            elif self.ollama_model:
                self.provider = "ollama"
            elif self.groq_key:
                self.provider = "groq"
            elif self.openai_key:
                self.provider = "openai"

    async def close(self):
        if self.client:
            await self.client.aclose()

    def status(self):
        p = self.provider or ""
        if p == "gemini" and self.gemini_key:
            return {"configured": True, "provider": "gemini", "model": self.gemini_model}
        if p == "ollama" and self.ollama_model:
            return {"configured": True, "provider": "ollama", "model": self.ollama_model, "url": self.ollama_url}
        if p == "openai" and self.openai_key:
            is_local = "127.0.0.1" in (self.openai_base or "") or "localhost" in (self.openai_base or "")
            return {"configured": True, "provider": "openai", "label": "LM Studio" if is_local else "OpenAI", "model": self.openai_model}
        if p == "groq" and self.groq_key:
            return {"configured": True, "provider": "groq", "model": self.groq_model}
        # fallback auto-check
        if self.gemini_key:
            return {"configured": True, "provider": "gemini", "model": self.gemini_model}
        if self.ollama_model:
            return {"configured": True, "provider": "ollama", "model": self.ollama_model, "url": self.ollama_url}
        if self.groq_key:
            return {"configured": True, "provider": "groq", "model": self.groq_model}
        if self.openai_key:
            is_local = "127.0.0.1" in (self.openai_base or "") or "localhost" in (self.openai_base or "")
            return {"configured": True, "provider": "openai", "label": "LM Studio" if is_local else "OpenAI", "model": self.openai_model}
        return {"configured": False, "provider": None, "model": None}

    async def list_local_models(self):
        """Discover locally running Ollama (11434) or LM Studio (1234) models."""
        out = []
        if self.client is None:
            return out
        try:
            r = await self.client.get(f"{self.ollama_url}/api/tags", timeout=2.0)
            if r.status_code == 200:
                for m in (r.json() or {}).get("models", []):
                    name = m.get("name")
                    if name:
                        out.append({"provider": "ollama", "model": name, "url": self.ollama_url})
        except Exception:
            pass
        try:
            r = await self.client.get("http://127.0.0.1:1234/v1/models", timeout=2.0)
            if r.status_code == 200:
                for m in (r.json() or {}).get("data", []):
                    mid = m.get("id")
                    if mid and "embed" not in mid.lower():
                        out.append({"provider": "openai", "model": mid, "url": "http://127.0.0.1:1234/v1"})
        except Exception:
            pass
        return out

    async def configure(self, provider: str, api_key: str = "", model: str = "", base_url: str = ""):
        """Validate & activate an LLM provider live without restarting."""
        provider = (provider or "").strip().lower()
        api_key = (api_key or "").strip()
        model = (model or "").strip()
        base_url = (base_url or "").strip().rstrip("/")
        if provider not in ("gemini", "ollama", "openai", "groq", "none"):
            return False, "invalid_llm_provider", {}
        if provider == "none":
            self.provider = ""
            self.gemini_key = ""
            self.ollama_model = ""
            self.openai_key = ""
            self.groq_key = ""
            return True, None, {"LLM_PROVIDER": ""}

        if provider == "gemini":
            key = api_key or self.gemini_key
            mdl = model or self.gemini_model or "gemini-2.5-flash"
            if not key:
                return False, "invalid_llm_key", {}
            ok, active_mdl = await self._test_gemini(key, mdl)
            if not ok:
                return False, "invalid_llm_key", {}
            self.provider, self.gemini_key, self.gemini_model = "gemini", key, active_mdl
            self._mem.clear()
            return True, None, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": key, "GEMINI_MODEL": active_mdl}

        if provider == "ollama":
            url = base_url or self.ollama_url or "http://127.0.0.1:11434"
            mdl = model or self.ollama_model
            try:
                r = await self.client.get(f"{url}/api/tags", timeout=4.0)
                if r.status_code != 200:
                    return False, "ollama_unreachable", {}
                models = [m.get("name") for m in (r.json() or {}).get("models", []) if m.get("name")]
                if not models:
                    return False, "ollama_no_models", {}
                if not mdl:
                    mdl = models[0]
            except Exception:
                return False, "ollama_unreachable", {}
            self.provider, self.ollama_url, self.ollama_model = "ollama", url, mdl
            self._mem.clear()
            return True, None, {"LLM_PROVIDER": "ollama", "OLLAMA_URL": url, "OLLAMA_MODEL": mdl}

        if provider == "openai":
            key = api_key or self.openai_key
            url = base_url or self.openai_base or "https://api.openai.com/v1"
            mdl = model or self.openai_model or "gpt-4o-mini"
            if not key and "127.0.0.1" not in url and "localhost" not in url:
                return False, "invalid_llm_key", {}
            ok = await self._test_openai_compat(url, key or "local", mdl)
            if not ok:
                return False, "invalid_llm_key", {}
            self.provider, self.openai_key, self.openai_base, self.openai_model = "openai", key or "local", url, mdl
            self._mem.clear()
            return True, None, {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": self.openai_key, "OPENAI_BASE_URL": url, "OPENAI_MODEL": mdl}

        if provider == "groq":
            key = api_key or self.groq_key
            mdl = model or self.groq_model or "llama-3.3-70b-versatile"
            if not key:
                return False, "invalid_llm_key", {}
            ok = await self._test_openai_compat("https://api.groq.com/openai/v1", key, mdl)
            if not ok:
                return False, "invalid_llm_key", {}
            self.provider, self.groq_key, self.groq_model = "groq", key, mdl
            self._mem.clear()
            return True, None, {"LLM_PROVIDER": "groq", "GROQ_API_KEY": key, "GROQ_MODEL": mdl}

        return False, "invalid_llm_provider", {}

    async def _test_gemini(self, api_key: str, model: str):
        """Validate a Gemini API key via GET /v1beta/models (zero quota cost) and pick the best available flash model."""
        try:
            r = await self.client.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": api_key, "pageSize": 100},
                timeout=12.0,
            )
            if r.status_code != 200:
                print(f"   ⚠ Gemini key check failed (HTTP {r.status_code}): {r.text[:200]}")
                return False, model
            avail = []
            for m in (r.json() or {}).get("models", []):
                methods = m.get("supportedGenerationMethods") or []
                name = (m.get("name") or "").replace("models/", "")
                if name and "generateContent" in methods:
                    avail.append(name)
            if not avail:
                return False, model
            if model and model in avail and model not in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
                return True, model
            for pref in ("gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-flash-latest", "gemini-3-flash-preview"):
                if pref in avail:
                    return True, pref
            for name in avail:
                if "flash" in name and "gemini" in name:
                    return True, name
            return True, avail[0]
        except Exception as ex:
            print(f"   ⚠ Gemini key check error: {ex}")
            return False, model

    async def _test_openai_compat(self, base_url: str, api_key: str, model: str):
        is_local = "127.0.0.1" in base_url or "localhost" in base_url
        if is_local:
            # Verify local LM Studio / vLLM server via /models (avoids cold-start JIT timeout)
            try:
                r = await self.client.get(f"{base_url}/models", timeout=4.0)
                if r.status_code == 200:
                    ids = [m.get("id") for m in (r.json() or {}).get("data", []) if m.get("id")]
                    return bool(ids) and (not model or model in ids)
            except Exception:
                return False
        try:
            r = await self.client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "messages": [{"role": "user", "content": "OK"}], "max_tokens": 5},
                timeout=12.0,
            )
            return r.status_code == 200
        except Exception:
            return False

    async def _call_gemini(self, user_msg: str):
        for cand in dict.fromkeys([self.gemini_model, "gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-flash-latest"]):
            try:
                r = await self.client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent",
                    params={"key": self.gemini_key},
                    json={
                        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": [{"parts": [{"text": user_msg}]}],
                        "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
                    },
                    timeout=18.0,
                )
            except Exception as ex:
                print(f"   ⚠ Gemini ({cand}) timeout/error: {type(ex).__name__}")
                continue
            if r.status_code == 200:
                if cand != self.gemini_model:
                    self.gemini_model = cand
                data = r.json()
                parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
                return "".join(p.get("text", "") for p in parts)
            if r.status_code in (401, 403):
                return None
        return None

    async def _call_ollama(self, user_msg: str):
        r = await self.client.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.ollama_model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.4},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            },
            timeout=35.0,
        )
        if r.status_code != 200:
            return None
        return ((r.json() or {}).get("message") or {}).get("content")

    async def _call_openai_compat(self, base_url: str, api_key: str, model: str, user_msg: str):
        is_local = "127.0.0.1" in base_url or "localhost" in base_url
        payload = {
            "model": model,
            "temperature": 0.15 if is_local else 0.35,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT + (" /no_think" if is_local else "")},
                {"role": "user", "content": user_msg},
            ],
        }
        if not is_local:
            payload["response_format"] = {"type": "json_object"}
        r = await self.client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=60.0 if is_local else 25.0,
        )
        if r.status_code != 200:
            return None
        return ((((r.json() or {}).get("choices") or [{}])[0].get("message") or {}).get("content"))

    async def plan(self, prompt: str, media: str = "movie", lang: str = "tr"):
        prompt = (prompt or "").strip()
        if len(prompt) < 2:
            return None
        st = self.status()
        if not st["configured"] or self.client is None:
            return heuristic_plan(prompt, media=media, lang=lang)

        prov, mdl = st["provider"], st["model"]
        ckey = hashlib.sha1(f"{prov}|{mdl}|{media}|{lang[:2]}|{prompt.lower()}".encode("utf-8")).hexdigest()
        if ckey in self._mem:
            return self._mem[ckey]
        cfile = self.cache_dir / f"{ckey}.json"
        if cfile.exists() and time.time() - cfile.stat().st_mtime < 24 * 3600:
            try:
                cached = json.loads(cfile.read_text(encoding="utf-8"))
                self._mem[ckey] = cached
                return cached
            except Exception:
                pass

        user_msg = f"media={media}\nuser_language={'Turkish' if lang.startswith('tr') else 'English'}\nuser_request={prompt}"
        text = None
        try:
            if prov == "gemini":
                text = await self._call_gemini(user_msg)
            elif prov == "ollama":
                text = await self._call_ollama(user_msg)
            elif prov == "openai":
                text = await self._call_openai_compat(self.openai_base, self.openai_key, self.openai_model, user_msg)
            elif prov == "groq":
                text = await self._call_openai_compat("https://api.groq.com/openai/v1", self.groq_key, self.groq_model, user_msg)
        except Exception as ex:
            print(f"   ⚠ LLM ({prov}) error, falling back to heuristic planner: {ex}")
            text = None

        parsed = _extract_json(text) if text else None
        if not parsed:
            return heuristic_plan(prompt, media=media, lang=lang)
        src_tag = "lmstudio" if (prov == "openai" and ("127.0.0.1" in (self.openai_base or "") or "localhost" in (self.openai_base or ""))) else prov
        plan = _sanitize_plan(parsed, prompt, lang, source=f"{src_tag}:{mdl}")
        # For local 7B-8B models, anchor well-known themes (e.g. New Year's / Christmas) with verified TMDB keywords & classics
        if src_tag in ("lmstudio", "ollama"):
            h = heuristic_plan(prompt, media=media, lang=lang)
            if h.get("seed_titles"):
                for s in reversed(h["seed_titles"][:6]):
                    if s.lower() not in [x.lower() for x in plan["seed_titles"]]:
                        plan["seed_titles"].insert(0, s)
                plan["seed_titles"] = plan["seed_titles"][:10]
                for kw in h.get("keywords") or []:
                    if kw not in plan["keywords"]:
                        plan["keywords"].insert(0, kw)
                plan["keywords"] = plan["keywords"][:6]
        self._mem[ckey] = plan
        try:
            cfile.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        return plan
