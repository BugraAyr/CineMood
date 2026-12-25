"""Hard filters chosen by the user: length (incl. short films), genres, country, years, minimum rating."""
from dataclasses import dataclass, field
from typing import List, Optional

# rough country -> original language map, used only to pre-filter TMDB list results that carry no country
COUNTRY_LANGS = {
    "TR": {"tr"}, "US": {"en"}, "GB": {"en"}, "CA": {"en", "fr"}, "AU": {"en"}, "IE": {"en"}, "FR": {"fr"},
    "DE": {"de"}, "IT": {"it"}, "ES": {"es", "ca"}, "MX": {"es"}, "AR": {"es"}, "BR": {"pt"}, "PT": {"pt"},
    "JP": {"ja"}, "KR": {"ko"}, "CN": {"zh", "cn"}, "HK": {"cn", "zh"}, "TW": {"zh"}, "IN": {"hi", "ta", "te", "ml", "bn", "kn", "mr"},
    "IR": {"fa"}, "SE": {"sv"}, "DK": {"da"}, "NO": {"no", "nb"}, "FI": {"fi"}, "RU": {"ru"}, "PL": {"pl"},
    "NL": {"nl"}, "BE": {"nl", "fr"}, "GR": {"el"}, "IL": {"he"}, "EG": {"ar"}, "TH": {"th"}, "NZ": {"en"},
}
SHORT_MAX = 40  # minutes; Academy definition of a short film


@dataclass
class Filters:
    runtime_mode: str = "any"            # any | short | lt90 | 90to120 | gt120
    genres: List[str] = field(default_factory=list)
    exclude_genres: List[str] = field(default_factory=list)
    countries: List[str] = field(default_factory=list)
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    min_rating: Optional[float] = None
    max_runtime: Optional[int] = None    # legacy
    providers: List[int] = field(default_factory=list)   # "only on my streaming services"
    only_watchlist: bool = False                          # pick only from my watchlist
    actors: List[int] = field(default_factory=list)       # selected TMDB actor person IDs
    directors: List[int] = field(default_factory=list)    # selected TMDB director person IDs
    people_mode: str = "any"                              # "any" (OR) | "all" (together in the same title)
    person_scope: str = "recommend"                       # "recommend" (unwatched picks) | "all" (complete filmography)
    person_sort: str = "score"                            # "score" | "popular" | "newest" | "oldest"
    person_names: dict = field(default_factory=dict)      # optional {str(person_id): name} for explanation chips
    region: str = "TR"

    def __post_init__(self):
        if self.year_from and self.year_to and self.year_from > self.year_to:
            self.year_from, self.year_to = self.year_to, self.year_from
        self.actors = list(dict.fromkeys(int(x) for x in (self.actors or []) if x))
        self.directors = list(dict.fromkeys(int(x) for x in (self.directors or []) if x))
        if self.people_mode not in ("any", "all"):
            self.people_mode = "any"
        if self.person_scope not in ("recommend", "all"):
            self.person_scope = "recommend"
        if self.person_sort not in ("score", "popular", "newest", "oldest"):
            self.person_sort = "score"

    @property
    def people_active(self):
        return bool(self.actors or self.directors)

    @property
    def active(self):
        return bool(self.genres or self.exclude_genres or self.countries or self.year_from or self.year_to
                    or self.min_rating or self.runtime_mode != "any" or self.max_runtime or self.providers
                    or self.actors or self.directors)

    def runtime_range(self):
        default_lo = 1 if self.people_active else (SHORT_MAX + 1)
        lo, hi = {"short": (1, SHORT_MAX), "lt90": (SHORT_MAX + 1, 90), "90to120": (90, 120),
                  "gt120": (120, 400)}.get(self.runtime_mode, (default_lo, None))
        if self.max_runtime:
            hi = min(hi or 999, self.max_runtime)
        return lo, hi

    def tmdb_params(self, tv=False):
        """Extra /discover params implementing the filters server-side at TMDB."""
        p = {}
        if self.providers:
            p["with_watch_providers"] = "|".join(str(x) for x in self.providers)
            p["watch_region"] = self.region
            p["with_watch_monetization_types"] = "flatrate|free|ads"
        if self.countries:
            p["with_origin_country"] = "|".join(self.countries)
            allowed_langs = self.langs()
            if allowed_langs and all(c in COUNTRY_LANGS for c in self.countries):
                p["with_original_language"] = "|".join(sorted(allowed_langs))
        date_key = "first_air_date" if tv else "primary_release_date"
        if self.year_from:
            p[f"{date_key}.gte"] = f"{self.year_from}-01-01"
        if self.year_to:
            p[f"{date_key}.lte"] = f"{self.year_to}-12-31"
        if self.min_rating:
            p["vote_average.gte"] = self.min_rating
        if not tv:
            lo, hi = self.runtime_range()
            p["with_runtime.gte"] = lo
            if hi:
                p["with_runtime.lte"] = hi
        elif self.runtime_mode == "short":
            p["with_runtime.lte"] = 30
        return p

    def langs(self):
        out = set()
        for c in self.countries:
            out |= COUNTRY_LANGS.get(c, set())
        return out

    def check(self, c, strict=False, tv=False):
        """c: candidate dict. strict=True once full details (runtime, countries) are known."""
        g = set(c.get("genres") or [])
        if self.genres and not g & set(self.genres):
            return False
        if self.exclude_genres and g & set(self.exclude_genres):
            return False
        y = c.get("year")
        if self.year_from and (not y or y < self.year_from):
            return False
        if self.year_to and (not y or y > self.year_to):
            return False
        if self.min_rating and (c.get("vote_average") or 0) < self.min_rating:
            return False
        if self.countries:
            cs = c.get("countries")
            allowed_langs = self.langs()
            lang = c.get("lang")
            if cs:
                if not set(cs) & set(self.countries):
                    return False
                # exclude foreign-language co-financing (e.g. Hollywood 'en' films co-financed in JP/FR)
                # unless produced solely by the selected country/countries (e.g. French 'Léon' in English)
                if lang and allowed_langs and lang not in allowed_langs and not (set(cs) <= set(self.countries)):
                    return False
            elif strict:
                return False
            elif lang and allowed_langs and lang not in allowed_langs:
                return False
        if self.providers:
            pv = c.get("provider_ids")
            if pv is not None:
                if not set(pv) & set(self.providers):
                    return False
            elif strict:
                return False
        rt = c.get("runtime") if not tv else c.get("episode_runtime")
        if tv:
            if self.runtime_mode == "short" and rt and rt > 30:
                return False
            return True
        lo, hi = self.runtime_range()
        if rt:
            if rt < lo or (hi and rt > hi):
                return False
        elif strict and self.runtime_mode == "short":
            return False
        return True


def provider_ids(details, region):
    wp = ((details or {}).get("watch/providers") or {}).get("results", {}).get(region) or {}
    return [p["provider_id"] for k in ("flatrate", "free", "ads") for p in (wp.get(k) or [])]
