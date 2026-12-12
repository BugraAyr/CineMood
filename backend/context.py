"""
Context modelling: mood, time-of-day, day-of-week, season, device and companion.

Three evidence sources are combined:
  1. Expert mood rules (hand-crafted, cover 12 moods, with "match" / "lift" strategies)
  2. Survey priors learned from ContextualRecommendationFormResult.csv (70 respondents)
  3. DePaul in-context ratings (Time x Companion -> liked genres)
plus a Bayesian runtime prior per device (kept from the original system).
"""
from collections import Counter, defaultdict

import pandas as pd

# ---------------------------------------------------------------------------
# Genre vocabulary (TMDB names are the canonical form)
# ---------------------------------------------------------------------------
ML_TO_TMDB = {
    "Sci-Fi": "Science Fiction", "Children": "Family", "Musical": "Music",
    "Film-Noir": "Crime", "IMAX": None, "(no genres listed)": None,
}
TMDB_GENRE_IDS = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
    99: "Documentary", 18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History",
    27: "Horror", 10402: "Music", 9648: "Mystery", 10749: "Romance",
    878: "Science Fiction", 10770: "TV Movie", 53: "Thriller", 10752: "War", 37: "Western",
}
GENRE_NAME_TO_ID = {v: k for k, v in TMDB_GENRE_IDS.items()}


def normalize_genre(g):
    g = str(g).strip()
    if g in ML_TO_TMDB:
        return ML_TO_TMDB[g]
    return g or None


def normalize_genres(genres):
    out = []
    for g in genres:
        n = normalize_genre(g)
        if n and n not in out:
            out.append(n)
    return out


# ---------------------------------------------------------------------------
# 1) Mood rules
# ---------------------------------------------------------------------------
MOODS = {
    #  key          core genres (must hit one)                                  extra genres                     avoid                                          lift-to
    "funny":       (["Comedy"],                                                 ["Animation", "Family"],          ["Horror", "War", "Thriller"], None),
    "happy":       (["Comedy", "Animation", "Family"],                          ["Adventure", "Romance", "Music"], ["Horror", "War", "Thriller"], None),
    "sad":         (["Drama", "Romance"],                                       ["Music"],                        ["Horror"], "happy"),
    "romantic":    (["Romance"],                                                ["Comedy", "Drama"],              ["Horror", "War", "Documentary"], None),
    "excited":     (["Action", "Adventure", "Thriller", "Science Fiction"],     ["Fantasy"],                      ["Documentary"], None),
    "scared":      (["Horror", "Thriller"],                                     ["Mystery"],                      ["Family", "Animation", "Documentary"], None),
    "relaxed":     (["Comedy", "Animation", "Family"],                          ["Fantasy", "Romance", "Documentary"], ["Horror", "War", "Thriller", "Crime"], None),
    "thoughtful":  (["Drama", "Science Fiction", "Mystery", "Documentary"],     ["History"],                      [], None),
    "nostalgic":   (["Family", "Animation", "Adventure", "Comedy"],             ["Music", "Fantasy"],             ["Horror"], None),
    "stressed":    (["Comedy", "Animation", "Family"],                          ["Romance"],                      ["Horror", "Thriller", "War", "Crime"], "relaxed"),
    "bored":       (["Mystery", "Thriller", "Science Fiction", "Crime"],        ["Adventure"],                    ["Documentary"], "excited"),
    "angry":       (["Action", "Crime", "Thriller"],                            [],                               ["Romance"], "relaxed"),
    "adventurous": (["Adventure", "Fantasy", "Western"],                        ["Action", "War"],                ["Documentary"], None),
    "normal":      ([], [], [], None),
}
# a film whose *primary* (first-listed) genre is one of these feels wrong for the mood even if a core genre appears later
BAD_PRIMARY = {
    "funny": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Documentary", "Mystery"},
    "happy": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Mystery"},
    "relaxed": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Mystery"},
    "stressed": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Mystery"},
    "romantic": {"Thriller", "Horror", "Action", "Crime", "War", "Science Fiction"},
    "scared": {"Comedy", "Family", "Animation", "Romance", "Music"},
    "excited": {"Drama", "Romance", "Documentary", "Music"},
    "adventurous": {"Drama", "Romance", "Documentary"},
    "angry": {"Romance", "Family", "Animation", "Music"},
}
POS_WEIGHT = (1.0, 0.75, 0.55, 0.45, 0.4)


def mood_fit(ctx, genres):
    """0 = no core genre, else position-weighted strength of the best core genre (1.0 = primary genre)."""
    best = 0.0
    for i, gname in enumerate(genres or []):
        if gname in ctx["boost"]:
            best = max(best, POS_WEIGHT[min(i, len(POS_WEIGHT) - 1)])
    return best


# survey column moods -> our moods
SURVEY_MOOD_MAP = {"funny": "happy", "happy": "happy", "sad": "sad", "angry": "angry", "normal": "normal"}


def resolve_mood(mood, strategy="match"):
    mood = mood if mood in MOODS else "normal"
    if strategy == "lift" and MOODS[mood][3]:
        mood = MOODS[mood][3]
    core, extra, avoid, _ = MOODS[mood]
    return mood, core, extra, avoid


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def daypart(hour):
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def season(month):
    return {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
            6: "summer", 7: "summer", 8: "summer"}.get(month, "autumn")


# ---------------------------------------------------------------------------
# 2) Survey priors
# ---------------------------------------------------------------------------
class SurveyPriors:
    """Learns P(genre | context value) from the Google-Form survey and turns it into
    a multiplicative prior (lift over the genre's average popularity across contexts)."""

    COLS = {
        ("daypart", "morning"): "Morning", ("daypart", "afternoon"): "Afternoon",
        ("daypart", "evening"): "Evening", ("daypart", "night"): "at Night",
        ("season", "winter"): "Winter", ("season", "summer"): "Summer",
        ("season", "autumn"): "Autumn", ("weather", "rainy"): "Rainy",
        ("week", "weekend"): "on Weekend", ("week", "weekday"): "on Weekdays",
        ("device", "tv"): "Large Screen", ("device", "desktop"): "Large Screen",
        ("device", "tablet"): "Tablet", ("device", "phone"): "Phone",
        ("mood", "happy"): "are Happy", ("mood", "sad"): "are Sad",
        ("mood", "angry"): "are Angry", ("mood", "normal"): "are Normal",
        ("companion", "family"): "with Family", ("companion", "friends"): "with Friends",
    }

    def __init__(self):
        self.lift = {}  # (dim, value) -> {genre: multiplier}

    @staticmethod
    def _split(cell):
        out = []
        for g in str(cell).split(";"):
            g = g.strip().lower()
            if not g or g == "nan":
                continue
            if "crime" in g or "thriller" in g:
                out += ["Crime", "Thriller"]
            elif g == "sci-fi":
                out.append("Science Fiction")
            else:
                out.append(g.title())
        return out

    def train(self, df):
        if df is None or df.empty:
            return
        freq = {}
        for key, needle in self.COLS.items():
            col = next((c for c in df.columns if needle.lower() in c.lower()), None)
            if col is None:
                continue
            cnt = Counter()
            for cell in df[col].dropna():
                cnt.update(self._split(cell))
            total = max(sum(cnt.values()), 1)   # share within the column (removes multi-select bias)
            freq[key] = {g: c / total for g, c in cnt.items()}
        # average share per genre across all context columns
        avg = defaultdict(list)
        for f in freq.values():
            for g, p in f.items():
                avg[g].append(p)
        avg = {g: sum(v) / len(freq) for g, v in avg.items()}
        for key, f in freq.items():
            self.lift[key] = {
                g: max(0.8, min(1.25, (f.get(g, 0) + 0.02) / (avg[g] + 0.02)))
                for g in avg
            }

    def multiplier(self, dim, value, genres):
        table = self.lift.get((dim, value))
        if not table or not genres:
            return 1.0
        vals = [table[g] for g in genres if g in table]
        return sum(vals) / len(vals) if vals else 1.0


# ---------------------------------------------------------------------------
# 3) DePaul learner (Time x Companion)
# ---------------------------------------------------------------------------
class DePaulContextLearner:
    def __init__(self):
        self.matrix = {}

    def train(self, depaul_df, links_df, genre_lookup):
        """genre_lookup: dict movieId -> list of normalized genres"""
        df = depaul_df.copy()
        df.columns = df.columns.str.strip().str.lower()
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        df = df[(df["rating"] >= 4) & df["time"].notna() & df["companion"].notna()]
        df = df[(df["time"] != "NA") & (df["companion"] != "NA")]
        df["imdb_num"] = pd.to_numeric(df["itemid"].astype(str).str.replace("tt", "", regex=False), errors="coerce")
        m = df.merge(links_df[["movieId", "imdbId"]], left_on="imdb_num", right_on="imdbId", how="inner")
        for (t, c), grp in m.groupby(["time", "companion"]):
            cnt = Counter()
            for mid in grp["movieId"]:
                cnt.update(genre_lookup.get(mid, []))
            if not cnt:
                continue
            top = cnt.most_common(1)[0][1]
            # soft weights in [0.9, 1.2]
            self.matrix[(t.lower(), c.lower())] = {g: 0.9 + 0.3 * (n / top) for g, n in cnt.items()}

    def multiplier(self, week, companion, genres):
        comp = {"alone": "alone", "family": "family", "friends": "partner", "partner": "partner"}.get(companion, "alone")
        table = self.matrix.get((week, comp))
        if not table or not genres:
            return 1.0
        return sum(table.get(g, 0.92) for g in genres) / len(genres)


# ---------------------------------------------------------------------------
# 4) Device x runtime (Bayesian prior, softened from the original "aggressive" version)
# ---------------------------------------------------------------------------
DEVICE_RUNTIME_PRIOR = {
    "phone":   {"Short": 1.25, "Medium": 0.95, "Long": 0.65},
    "tablet":  {"Short": 1.1, "Medium": 1.0, "Long": 0.85},
    "tv":      {"Short": 0.95, "Medium": 1.0, "Long": 1.15},
    "desktop": {"Short": 1.0, "Medium": 1.0, "Long": 1.0},
}


def runtime_category(minutes):
    if not minutes or minutes != minutes:
        return "Medium"
    if minutes < 90:
        return "Short"
    if minutes <= 120:
        return "Medium"
    return "Long"


WEATHER_COZY = {"Drama", "Romance", "Mystery", "Thriller", "Animation", "Fantasy", "Crime"}
WEATHER_SUNNY = {"Comedy", "Adventure", "Action", "Family", "Music"}


def weather_kind(code):
    """WMO weather code (Open-Meteo) -> coarse category."""
    if code is None:
        return None
    if code in (0, 1):
        return "sunny"
    if code in (2, 3):
        return "cloudy"
    if code in (45, 48):
        return "foggy"
    if 51 <= code <= 67 or 80 <= code <= 82:
        return "rainy"
    if 71 <= code <= 77 or code in (85, 86):
        return "snowy"
    if code >= 95:
        return "stormy"
    return "cloudy"


class ContextScorer:
    def __init__(self, survey: SurveyPriors, depaul: DePaulContextLearner):
        self.survey = survey
        self.depaul = depaul

    def build(self, mood="normal", strategy="match", device="desktop", companion="alone",
              hour=20, weekday=6, month=1, weather=None):
        eff_mood, core, extra, avoid = resolve_mood(mood, strategy)
        return {
            "mood": mood, "effective_mood": eff_mood, "strategy": strategy,
            "boost": core, "extra": extra, "avoid": avoid, "device": device, "companion": companion,
            "daypart": daypart(hour), "week": "weekend" if weekday >= 6 else "weekday",
            "season": season(month), "late": hour >= 23 or hour < 5,
            "weather": weather,   # {"kind": sunny|cloudy|rainy|snowy|stormy|foggy, "temp": °C} or None
        }

    def score(self, ctx, genres, runtime, year=None):
        """Returns (multiplier, reasons[list of (code, value)])."""
        reasons = []
        m = 1.0
        g = set(genres or [])
        # mood (expert rules) -------------------------------------------------
        if ctx["boost"]:
            core = [x for x in ctx["boost"] if x in g]
            extra = [x for x in ctx.get("extra", []) if x in g]
            fit = mood_fit(ctx, genres)
            if fit:                        # a real mood match (e.g. romantic -> must be a Romance film)
                m *= 1.0 + 0.7 * fit + 0.05 * min(len(extra), 2)
                reasons.append(("mood", (core + extra)[:2]))
            elif extra:
                m *= 0.6
            else:
                m *= 0.3
            primary = (genres or [None])[0]
            if primary in BAD_PRIMARY.get(ctx["effective_mood"], ()) and not ctx.get("genre_override"):
                m *= 0.55
            # concert films / music docs are not a mood match for story moods
            if g and g <= {"Music", "Documentary"} and ctx["effective_mood"] not in ("happy", "nostalgic", "thoughtful"):
                m *= 0.5
        if ctx["avoid"] and g & set(ctx["avoid"]):
            m *= 0.4
        if ctx["effective_mood"] == "nostalgic" and year:
            m *= 1.15 if year < 2005 else 0.9
        # mood (survey) ------------------------------------------------------
        sm = SURVEY_MOOD_MAP.get(ctx["effective_mood"])
        if sm:
            m *= self.survey.multiplier("mood", sm, genres)
        # time / season / week (survey) ---------------------------------------
        m *= self.survey.multiplier("daypart", ctx["daypart"], genres)
        m *= self.survey.multiplier("season", ctx["season"], genres)
        m *= self.survey.multiplier("week", ctx["week"], genres)
        # weather (survey "Rainy/Monsoon" column + expert rules) -------------------
        w = ctx.get("weather") or {}
        kind, temp = w.get("kind"), w.get("temp")
        if kind in ("rainy", "stormy", "snowy", "foggy"):
            m *= self.survey.multiplier("weather", "rainy", genres)
            hits = g & WEATHER_COZY
            if hits:
                m *= 1.12
                reasons.append(("weather", kind))
        elif kind == "sunny" and temp is not None and temp >= 22:
            if g & WEATHER_SUNNY:
                m *= 1.08
                reasons.append(("weather", kind))
            if runtime and runtime > 140:
                m *= 0.92
        if temp is not None and temp <= 5 and g & {"Family", "Fantasy", "Animation", "Romance"}:
            m *= 1.05
        # companion (survey + DePaul) ------------------------------------------
        if ctx["companion"] in ("family", "friends"):
            m *= self.survey.multiplier("companion", ctx["companion"], genres)
        m *= self.depaul.multiplier(ctx["week"], ctx["companion"], genres)
        if ctx["companion"] == "family" and g & {"Horror"}:
            m *= 0.7
        # device -------------------------------------------------------------
        m *= self.survey.multiplier("device", ctx["device"], genres)
        cat = runtime_category(runtime)
        dev_mult = DEVICE_RUNTIME_PRIOR.get(ctx["device"], {}).get(cat, 1.0)
        if ctx["late"] and cat == "Long":
            dev_mult *= 0.85
        m *= dev_mult
        if dev_mult > 1.05 and runtime:
            reasons.append(("device", int(runtime)))
        return m, reasons
