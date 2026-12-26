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
    #  key               core genres (must hit one)                              extra genres                           avoid                                                              lift-to
    "funny":            (["Comedy"],                                             ["Animation", "Family"],               ["Horror", "War", "Thriller"],                                     None),
    "dark_comedy":      (["Comedy"],                                             ["Crime", "Thriller", "Drama"],        ["Family", "Animation", "Documentary", "Romance", "Music", "Fantasy"], None),
    "happy":            (["Family", "Music", "Comedy"],                          ["Animation", "Romance", "Adventure"], ["Horror", "War", "Thriller"],                                     None),
    "cozy":             (["Drama", "Comedy", "Romance"],                         ["Family", "Animation", "Music"],      ["Horror", "Thriller", "War", "Crime", "Action", "Science Fiction"], None),
    "relaxed":          (["Comedy", "Documentary", "Animation"],                 ["Romance", "Family", "Fantasy"],      ["Horror", "War", "Thriller", "Crime", "Action"],                  None),
    "romantic":         (["Romance"],                                            ["Comedy", "Drama"],                   ["Horror", "War", "Documentary", "Thriller", "Action", "Crime"],   None),
    "sad":              (["Drama", "Romance"],                                   ["Music", "War", "History"],           ["Horror", "Action", "Thriller", "Science Fiction", "Fantasy", "Comedy", "Animation"], "happy"),
    "cry":              (["Drama", "Romance"],                                   ["Family", "Animation", "War", "History"], ["Horror", "Action", "Thriller", "Science Fiction", "Crime"],  "happy"),
    "nostalgic":        (["Family", "Animation", "Adventure", "Comedy"],         ["Music", "Fantasy"],                  ["Horror"],                                                        None),
    "inspiring":        (["Drama", "History"],                                   ["Music", "Documentary", "Family"],    ["Horror", "Thriller", "Crime", "Science Fiction", "Fantasy"],     None),
    "thoughtful":       (["Drama", "Science Fiction", "Mystery", "Documentary"], ["History"],                           [],                                                                None),
    "mindfuck":         (["Science Fiction", "Mystery", "Thriller"],             ["Drama", "Fantasy"],                  ["Family", "Documentary", "Music", "Romance", "Western", "War", "History"], None),
    "bored":            (["Mystery"],                                            ["Thriller", "Science Fiction", "Crime"], ["Documentary", "Family", "Animation", "Music"],                "excited"),
    "psych_thriller":   (["Thriller", "Mystery"],                                ["Drama", "Horror", "Crime"],          ["Comedy", "Family", "Animation", "Romance", "Music", "Adventure", "Western", "Documentary"], "relaxed"),
    "crime_noir":       (["Crime"],                                              ["Thriller", "Drama", "Mystery"],      ["Family", "Animation", "Fantasy", "Horror", "Romance", "Music", "Science Fiction"], None),
    "angry":            (["Action", "Crime", "Thriller"],                        [],                                    ["Romance"],                                                       "relaxed"),
    "excited":          (["Action", "Adventure", "Thriller", "Science Fiction"], ["Fantasy", "Western"],                ["Documentary"],                                                   None),
    "survival":         (["Adventure", "Thriller", "Action", "Drama"],           ["Science Fiction", "Horror"],         ["Comedy", "Romance", "Music", "Family", "Animation", "Fantasy", "Crime"], None),
    "scifi_epic":       (["Science Fiction"],                                    ["Adventure", "Drama", "Thriller", "Mystery"], ["Romance", "Western", "War", "History", "Music", "Documentary", "Crime", "Horror"], None),
    "fantasy_world":    (["Fantasy"],                                            ["Adventure", "Animation", "Family"],  ["Documentary", "Crime", "War", "History", "Western", "Thriller"], None),
    "true_story":       (["History", "Drama", "Documentary"],                    ["War", "Crime"],                      ["Science Fiction", "Fantasy", "Horror", "Animation"],             None),
    "epic":             (["War", "History"],                                     ["Adventure", "Action", "Drama"],      ["Comedy", "Romance", "Horror", "Family", "Music", "Documentary", "Science Fiction"], None),
    "scared":           (["Horror"],                                             ["Thriller", "Mystery"],               ["Family", "Animation", "Documentary", "Comedy", "Action", "Adventure"], None),
    "normal":           ([], [], [], None),
}
MOOD_ALIASES = {"stressed": "relaxed", "adventurous": "excited"}
# a film whose *primary* (first-listed) genre is one of these feels wrong for the mood even if a core genre appears later
BAD_PRIMARY = {
    "funny": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Documentary", "Mystery"},
    "dark_comedy": {"Family", "Animation", "Romance", "Documentary", "Music", "Horror", "War", "Science Fiction", "Fantasy"},
    "happy": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Mystery"},
    "cozy": {"Horror", "Thriller", "Crime", "Action", "War", "Science Fiction", "Mystery", "Western"},
    "relaxed": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Mystery"},
    "stressed": {"Drama", "Thriller", "Crime", "Horror", "War", "History", "Mystery"},
    "romantic": {"Thriller", "Horror", "Action", "Crime", "War", "Science Fiction"},
    "scared": {"Comedy", "Family", "Animation", "Romance", "Music", "Action", "Adventure", "Crime", "Drama"},
    "thoughtful": {"Action", "Crime", "Horror"},
    "mindfuck": {"Comedy", "Romance", "Family", "Documentary", "Music", "War", "History", "Western", "Animation"},
    "sad": {"Crime", "Thriller", "Mystery", "Action", "Horror", "Science Fiction", "Comedy", "Adventure"},
    "cry": {"Crime", "Thriller", "Mystery", "Action", "Horror", "Science Fiction", "Comedy", "Adventure", "Western"},
    "inspiring": {"Horror", "Thriller", "Crime", "Science Fiction", "Fantasy", "Mystery", "Action", "Western"},
    "psych_thriller": {"Comedy", "Family", "Animation", "Romance", "Music", "Adventure", "Action", "Documentary", "Fantasy", "Western"},
    "crime_noir": {"Family", "Animation", "Romance", "Fantasy", "Horror", "Science Fiction", "Music", "Documentary", "Adventure"},
    "excited": {"Drama", "Romance", "Documentary", "Music"},
    "adventurous": {"Drama", "Romance", "Documentary"},
    "survival": {"Comedy", "Romance", "Music", "Family", "Animation", "Documentary", "Crime", "Fantasy", "Mystery"},
    "scifi_epic": {"Comedy", "Romance", "Family", "Horror", "Crime", "War", "History", "Music", "Documentary", "Western"},
    "fantasy_world": {"Horror", "Crime", "Thriller", "Documentary", "War", "History", "Science Fiction", "Western"},
    "true_story": {"Science Fiction", "Fantasy", "Horror", "Animation", "Comedy", "Action", "Adventure", "Romance"},
    "epic": {"Comedy", "Romance", "Horror", "Family", "Animation", "Music", "Documentary", "Crime", "Mystery", "Science Fiction", "Fantasy"},
    "angry": {"Romance", "Family", "Animation", "Music", "Comedy", "Drama"},
    "bored": {"Drama", "Comedy", "Romance", "Animation", "Family", "Documentary", "Music", "War", "History"},
}
# Mood "feel" keywords (TMDB keyword name -> id, ids verified in the TMDB keyword data).
# Genres alone are too coarse (a crime drama is not a "sad" film, a romance-thriller is not "romantic"):
# a film/show carrying one of these keywords really delivers the mood and is ranked up + explained.
MOOD_KEYWORDS = {
    "sad": {"tearjerker": 156924, "grief": 9872, "terminal illness": 6564, "cancer": 10163, "death of a child": 6712, "death of father": 10201, "death of mother": 157213, "sadness": 1647, "melancholy": 4232, "heartbreak": 34265, "dying": 41589, "loss of child": 1452, "alzheimer's disease": 158101, "holocaust": 1739, "broken heart": 192394, "loss of loved one": 18211, "tragedy": 10614, "leukemia": 8097, "mourning": 159103, "death of wife": 208397, "death of husband": 175421, "death of son": 159138, "death of daughter": 164881, "euthanasia": 206662, "tragic love": 10703, "bittersweet": 224279, "bereavement": 9928, "dementia": 2689, "concentration camp": 1631, "aids": 740, "hiv": 9766, "widower": 33476, "lost love": 160269, "self sacrifice": 1430, "farewell": 455, "regret": 802, "loneliness": 9957, "depression": 894, "unrequited love": 10048},
    "cry": {"tearjerker": 156924, "grief": 9872, "terminal illness": 6564, "cancer": 10163, "death of a child": 6712, "loss of child": 1452, "tragedy": 10614, "crying": 12544, "self sacrifice": 1430, "sacrifice": 2858, "loss of loved one": 18211, "alzheimer's disease": 158101, "dementia": 2689, "leukemia": 8097, "mourning": 159103, "bereavement": 9928, "heartbreak": 34265, "orphan": 13014, "funeral": 3739, "holocaust": 1739, "tragic love": 10703, "euthanasia": 206662, "death of father": 10201, "death of mother": 157213, "death of wife": 208397, "death of husband": 175421},
    "funny": {"slapstick": 9253, "parody": 9755, "spoof": 11931, "satire": 8201, "black comedy": 236998, "screwball comedy": 155457, "mockumentary": 11800, "stand-up comedy": 9716, "buddy comedy": 167541, "farce": 10280, "dark comedy": 10123},
    "dark_comedy": {"dark comedy": 10123, "black comedy": 236998, "satire": 8201, "absurdism": 214655, "absurdist": 210710, "absurd humor": 226818, "cynical": 33424, "dysfunctional family": 10041, "social commentary": 11479, "con artist": 10453, "eccentric": 10483, "farce": 10280},
    "happy": {"underdog": 240, "celebration": 33648, "wedding": 13027, "musical": 4344, "dancing": 246, "singing": 12990, "optimism": 895, "coming of age": 10683, "road trip": 7312, "talking animal": 11477},
    "cozy": {"coming of age": 10683, "slice of life": 9914, "small town": 1415, "road trip": 7312, "friendship": 6054, "summer": 13088, "cooking": 1918, "chef": 18293, "food": 10637, "bookshop": 817, "writer": 13028, "cafe": 14766, "paris": 90, "countryside": 548, "heartwarming": 228422, "family relationships": 10235},
    "romantic": {"love at first sight": 699, "first love": 157303, "love triangle": 128, "romantic comedy": 9799, "lovers": 4663, "falling in love": 13072, "soulmates": 815, "forbidden love": 3691, "wedding": 13027, "new love": 1605, "love letter": 3452, "marriage proposal": 1459, "star crossed lovers": 165086},
    "excited": {"chase": 3713, "car chase": 15483, "shootout": 10950, "heist": 10051, "explosion": 14601, "martial arts": 779, "race against time": 4776, "bomb": 258, "escape": 10685, "hostage": 1562, "assassin": 782, "spy": 470, "bank robbery": 15363, "rescue": 10084, "superhero": 9715, "mission": 10364, "one man army": 13116, "showdown": 797, "treasure hunt": 6956, "quest": 207372, "expedition": 1963, "exploration": 4759, "survival": 10349},
    "scared": {"haunted house": 3358, "ghost": 162846, "demon": 15001, "possession": 9712, "supernatural": 6152, "slasher": 12339, "serial killer": 10714, "monster": 1299, "zombie": 12377, "vampire": 3133, "exorcism": 2626, "witch": 616, "paranormal": 9853, "creature": 13031, "found footage": 163053, "haunting": 10224, "evil spirit": 10114, "cult": 6158, "psychological thriller": 12565, "home invasion": 14903, "survival horror": 50009},
    "relaxed": {"small town": 1415, "nature": 18330, "countryside": 548, "cooking": 1918, "vacation": 6876, "beach": 966, "summer": 13088, "village": 5331, "road trip": 7312, "slice of life": 9914},
    "thoughtful": {"philosophy": 490, "existentialism": 181324, "identity": 1284, "memory": 10937, "artificial intelligence": 310, "time travel": 4379, "dystopia": 4565, "moral dilemma": 198423, "consciousness": 161219, "society": 3679, "alienation": 7368, "religion": 11001, "human nature": 206706, "utopia": 3469, "social commentary": 11479, "surrealism": 9887, "nonlinear timeline": 157171},
    "mindfuck": {"time loop": 10854, "time travel": 4379, "dream": 1566, "subconsciousness": 2117, "alternate reality": 156282, "hallucination": 3298, "amnesia": 1453, "split personality": 156761, "multiple personality": 169411, "mind control": 9678, "virtual reality": 4563, "simulation": 2423, "paradox": 14779, "plot twist": 11422, "surprise ending": 11541, "nonlinear timeline": 157171, "unreliable narrator": 174089, "memory loss": 11469, "deja vu": 563, "surrealism": 9887, "consciousness": 161219},
    "nostalgic": {"1980s": 208289, "1970s": 1228, "1960s": 208992, "1950s": 208611, "childhood": 157955, "nostalgia": 5609, "coming of age": 10683, "summer camp": 5767, "high school": 6270, "teenager": 13130, "childhood friends": 160246, "growing up": 9825, "adolescence": 704, "first love": 157303, "small town": 1415},
    "inspiring": {"underdog": 240, "sport": 6075, "boxing": 209476, "coach": 8338, "inspiring": 191446, "triumph": 229656, "ambition": 3734, "musician": 4048, "pianist": 14743, "genius": 6257, "american dream": 2355, "optimism": 895},
    "stressed": {"talking animal": 11477, "holiday": 65, "christmas": 207317, "vacation": 6876, "beach": 966, "musical": 4344, "fairy tale": 3205},
    "bored": {"plot twist": 11422, "whodunit": 12570, "puzzle": 9228, "nonlinear timeline": 157171, "conspiracy": 10410, "detective": 703, "investigation": 5340, "time loop": 10854, "surprise ending": 11541, "murder mystery": 207046, "psychological thriller": 12565, "amnesia": 1453},
    "psych_thriller": {"psychological thriller": 12565, "obsession": 1523, "paranoia": 2340, "stalker": 6844, "manipulation": 2887, "cult": 6158, "serial killer": 10714, "psychopath": 6259, "sociopath": 9740, "claustrophobia": 2147, "isolation": 1533, "insanity": 6255, "madness": 41410, "interrogation": 15271, "suspense": 9937},
    "crime_noir": {"heist": 10051, "bank robbery": 15363, "mafia": 10391, "gangster": 13142, "organized crime": 10291, "hitman": 2708, "drug cartel": 10175, "drug traffic": 2149, "noir": 9807, "neo-noir": 207268, "film noir": 195402, "corruption": 417, "dirty cop": 11719, "con artist": 10453, "robbery": 642, "yakuza": 1794, "mobster": 11578, "undercover": 1568},
    "angry": {"revenge": 9748, "vengeance": 232766, "vigilante": 7002, "retribution": 162388, "rage": 14837, "betrayal": 10085, "one man army": 13116, "assassin": 782, "hitman": 2708, "kidnapping": 1930, "manhunt": 226499, "hostage": 1562},
    "survival": {"survival": 10349, "stranded": 9743, "wilderness": 3593, "airplane crash": 12617, "shipwreck": 2580, "disaster": 10617, "earthquake": 3521, "tsunami": 6941, "pandemic": 188973, "virus": 188957, "prison escape": 156786, "climbing": 8624, "arctic": 8721, "post-apocalyptic": 4458, "shark": 15097},
    "scifi_epic": {"space": 9882, "spacecraft": 1612, "space travel": 3801, "outer space": 12405, "spaceship": 9831, "alien": 9951, "extraterrestrial": 9739, "cyberpunk": 12190, "artificial intelligence": 310, "dystopia": 4565, "post-apocalyptic": 4458, "robot": 14544, "android": 803, "cyborg": 679, "future": 2964, "mars": 839, "planet": 13194, "time travel": 4379},
    "fantasy_world": {"magic": 2343, "wizard": 177912, "witch": 616, "dragon": 12554, "mythology": 2035, "fairy tale": 3205, "sword and sorcery": 234213, "elf": 231403, "kingdom": 4152, "fantasy world": 170362, "curse": 10541, "prophecy": 530, "medieval": 161257, "sorcery": 5147, "dark fantasy": 177895},
    "true_story": {"biography": 5565, "based on true story": 9672, "autobiographical": 185018, "semi autobiographical": 165402, "true crime": 33722},
    "epic": {"war": 6091, "battle": 14643, "battlefield": 10141, "soldier": 13065, "army": 6092, "military": 162365, "epic": 6917, "gladiator": 1394, "samurai": 1462, "knight": 10466, "revolution": 2020, "ancient rome": 5049, "vietnam war": 2957, "world war ii": 1956, "world war i": 2504, "siege": 4063, "warrior": 192913},
    "adventurous": {"treasure": 1454, "treasure hunt": 6956, "quest": 207372, "expedition": 1963, "jungle": 10787, "island": 2041, "exploration": 4759, "map": 1969, "pirate": 12988, "journey": 189092, "sword and sorcery": 234213, "desert": 18034, "survival": 10349, "sea": 658, "kingdom": 4152, "dragon": 12554, "magic": 2343},
}


def genre_share(genre_lists):
    """Share of the user's films that carry each genre ({} when the history is too small to judge)."""
    genre_lists = [g for g in genre_lists if g]
    if len(genre_lists) < 20:
        return {}
    cnt = Counter(x for gl in genre_lists for x in set(gl))
    return {"_n": len(genre_lists), **{k: v / len(genre_lists) for k, v in cnt.items()}}


# genres that make up a whole "world" of their own: if you (almost) never watch them, they shouldn't fill your list
NICHE_GENRES = ("Animation", "Documentary", "Music", "Western", "Horror", "Family", "TV Movie")
SUPERHERO_KW = {
    "superhero", "superhero team", "marvel cinematic universe (mcu)", "dc extended universe (dceu)",
    "dc universe (dcu)", "based on comic", "marvel comics", "dc comics", "avengers", "spider-man", "x-men",
}
import re as _re
SUPERHERO_TITLE_RE = _re.compile(
    r"\b(avengers|spider-?man|örümcek-?adam|iron man|captain america|thor|deadpool|guardians of the galaxy|"
    r"x-men|black panther|doctor strange|ant-man|aquaman|wonder woman|justice league|venom|shazam|eternals|"
    r"black widow|wolverine|superman|supergirl|fantastic four|hulk|batman|joker|suicide squad|logan|morbius|"
    r"madame web|kraven|thunderbolts|daredevil|punisher|flash|green lantern)\b", _re.I
)


def is_superhero(title=None, keywords=None):
    if keywords and any(str(k).lower() in SUPERHERO_KW for k in keywords):
        return True
    return bool(title and SUPERHERO_TITLE_RE.search(str(title)))


def taste_genre_factor(share, genres, chosen=()):
    """0.65 for a film whose genre the user practically never watches (< 3 % of their history),
    unless they explicitly filtered for it."""
    if not share:
        return 1.0
    for g in genres or []:
        if g in NICHE_GENRES and g not in chosen and share.get(g, 0) < 0.03:
            return 0.65
    return 1.0


def mood_keyword_hit(mood, keywords):
    """True if any of the film's keywords marks it as delivering this mood."""
    names = MOOD_KEYWORDS.get(mood)
    return bool(names) and any(str(k).lower() in names for k in keywords or [])


def mood_keyword_ids(mood):
    return [v for v in (MOOD_KEYWORDS.get(mood) or {}).values() if v]


# genres that weaken (but don't rule out) a mood match, e.g. a crime drama is rarely a "sad" film
SOFT_AVOID = {"sad": {"Crime", "Mystery"}, "cry": {"Crime", "Mystery", "Comedy", "Fantasy"},
              "romantic": {"Mystery"}, "funny": {"Crime"}, "happy": {"Crime", "Action"},
              "cozy": {"Mystery", "Fantasy"}, "relaxed": {"Action"}, "thoughtful": {"Action", "Crime"},
              "mindfuck": {"Comedy", "Family"}, "psych_thriller": {"Action", "Adventure", "Fantasy"},
              "crime_noir": {"Comedy", "Adventure"}, "scifi_epic": {"Comedy", "Family"},
              "bored": {"Action", "Adventure"}, "angry": {"Adventure", "Fantasy", "Family", "Animation"}}
POS_WEIGHT = (1.0, 0.75, 0.55, 0.45, 0.4)


def mood_fit(ctx, genres):
    """0 = no core genre, else position-weighted strength of the best core genre (1.0 = primary genre)."""
    best = 0.0
    for i, gname in enumerate(genres or []):
        if gname in ctx["boost"]:
            best = max(best, POS_WEIGHT[min(i, len(POS_WEIGHT) - 1)])
    return best


# survey column moods -> our moods
SURVEY_MOOD_MAP = {
    "funny": "happy", "happy": "happy", "cozy": "happy", "inspiring": "happy",
    "sad": "sad", "cry": "sad",
    "angry": "angry", "crime_noir": "angry",
    "normal": "normal",
}


def resolve_mood(mood, strategy="match"):
    mood = MOOD_ALIASES.get(mood, mood)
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
    "phone":   {"Short": 1.32, "Medium": 0.94, "Long": 0.56},
    "tablet":  {"Short": 1.12, "Medium": 1.0, "Long": 0.84},
    "tv":      {"Short": 0.90, "Medium": 1.0, "Long": 1.22},
    "desktop": {"Short": 1.0, "Medium": 1.02, "Long": 0.98},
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
            if g & SOFT_AVOID.get(ctx["effective_mood"], set()) and not ctx.get("genre_override"):
                m *= 0.6
            # light moods: a pure comedy beats a heavy comedy-drama
            if (ctx["effective_mood"] in ("funny", "happy", "relaxed", "stressed") and "Drama" in g
                    and not ctx.get("genre_override")):
                m *= 0.8
            # concert films / music docs are not a mood match for story moods
            if g and g <= {"Music", "Documentary"} and ctx["effective_mood"] not in ("happy", "nostalgic", "thoughtful", "relaxed", "inspiring", "true_story"):
                m *= 0.5
            if ctx["effective_mood"] == "dark_comedy" and "Comedy" in g and (g & {"Crime", "Thriller", "Drama"}):
                m *= 1.18
            if ctx["effective_mood"] == "epic" and runtime and runtime >= 130:
                m *= 1.12
        if ctx.get("genre_override"):
            chosen_hits = len(g & set(ctx.get("chosen_genres") or []))
            if chosen_hits >= 2:
                m *= 1.0 + 0.55 * (chosen_hits - 1)   # picking 2+ genres strongly prioritises films matching all of them
        if ctx.get("genre_override") and g & set(ctx.get("mood_core") or []):
            m *= 1.6      # e.g. Drama filter + "funny" mood -> comedy-dramas first
            reasons.append(("mood", sorted(g & set(ctx["mood_core"]))[:2]))
        if ctx["avoid"] and g & set(ctx["avoid"]):
            m *= 0.4
        if ctx["effective_mood"] == "nostalgic" and year:
            m *= 1.38 if year < 1995 else (1.24 if year < 2006 else (0.90 if year < 2014 else 0.38))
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
        # companion (survey + DePaul + sharp social rules) ---------------------
        if ctx["companion"] in ("family", "friends"):
            m *= self.survey.multiplier("companion", ctx["companion"], genres)
        m *= self.depaul.multiplier(ctx["week"], ctx["companion"], genres)
        if not ctx.get("genre_override"):
            if ctx["companion"] == "family":
                if g & {"Horror"}:
                    m *= 0.35
                elif g & {"Crime", "Thriller"} and not (g & {"Family", "Animation", "Comedy", "Adventure"}):
                    m *= 0.76
                if g & {"Family", "Animation", "Adventure", "Comedy"}:
                    m *= 1.22
            elif ctx["companion"] == "partner":
                if g & {"Romance", "Comedy", "Drama", "Mystery"}:
                    m *= 1.18
                if g & {"War"} and ctx["effective_mood"] not in ("epic", "true_story"):
                    m *= 0.82
            elif ctx["companion"] == "friends":
                if g & {"Comedy", "Action", "Horror", "Thriller", "Mystery", "Adventure"}:
                    m *= 1.18
        # device -------------------------------------------------------------
        m *= self.survey.multiplier("device", ctx["device"], genres)
        if ctx["device"] == "tv" and g & {"Science Fiction", "Fantasy", "Adventure", "Action", "War"}:
            m *= 1.08
        cat = runtime_category(runtime)
        dev_mult = DEVICE_RUNTIME_PRIOR.get(ctx["device"], {}).get(cat, 1.0)
        if ctx["late"] and cat == "Long":
            dev_mult *= 0.85
        m *= dev_mult
        if dev_mult > 1.05 and runtime:
            reasons.append(("device", int(runtime)))
        return m, reasons
