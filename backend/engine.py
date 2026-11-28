"""
Core (synchronous) recommendation engine.

 * Catalog      : MovieLens movies ⨝ links ⨝ TMDB metadata (Kaggle "The Movies Dataset") ⨝ keywords
 * Content model: TF-IDF over genres + keywords + overview (sparse, on-demand cosine; no 9k×9k matrix)
 * CF model     : Surprise SVD trained on ratings.csv, with *fold-in* so that a brand-new user
                  (e.g. a Letterboxd account) gets a latent vector without retraining
 * Hybrid score : percentile-normalised blend of CF, content, quality, external (TMDB) signals,
                  adaptive weights by profile size (cold-start aware), then context multipliers
 * Re-ranking   : MMR (maximal marginal relevance) for diversity
"""
import ast
import re

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from surprise import SVD, Dataset, Reader

from . import config
from .context import ContextScorer, DePaulContextLearner, SurveyPriors, normalize_genres
from .letterboxd import film_key

TITLE_RE = re.compile(r"^(.*?)\s*\((\d{4})\)\s*$")


def clean_ml_title(t):
    m = TITLE_RE.match(str(t))
    title, year = (m.group(1), int(m.group(2))) if m else (str(t), None)
    # "Matrix, The" -> "The Matrix"
    m2 = re.match(r"^(.*), (The|A|An|Les|La|Le|El|Il|Das|Der|Die)$", title)
    if m2:
        title = f"{m2.group(2)} {m2.group(1)}"
    return title, year


def _parse_kw(x):
    if pd.isna(x):
        return []
    try:
        return [d["name"] for d in ast.literal_eval(x) if "name" in d]
    except Exception:
        return []


def _safe_eval(x):
    if not isinstance(x, str):
        return []
    try:
        v = ast.literal_eval(x)
        return v if isinstance(v, list) else []
    except Exception:
        return []


def doc_text(genres, keywords, overview):
    g = " ".join("g_" + x.lower().replace(" ", "_") for x in genres)
    k = " ".join("k_" + x.lower().replace(" ", "_") for x in keywords)
    return f"{g} {g} {k} {k} {overview or ''}"


def weighted_rating(avg, votes, m=300, c=6.4):
    """IMDb/TMDB Bayesian average."""
    avg = np.nan_to_num(np.asarray(avg, dtype=float), nan=c)
    votes = np.nan_to_num(np.asarray(votes, dtype=float), nan=0)
    return (votes / (votes + m)) * avg + (m / (votes + m)) * c


def pct_rank(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    return pd.Series(x).rank(pct=True, method="average").to_numpy()


class Engine:
    def __init__(self, data_dir=config.DATA_DIR):
        self.data_dir = data_dir

    # ------------------------------------------------------------------ build
    def initialize(self):
        d = self.data_dir
        print("📂 Loading datasets from", d)
        movies = pd.read_csv(d / "movies.csv")
        self.ratings = pd.read_csv(d / "ratings.csv")
        links = pd.read_csv(d / "links_small.csv")
        keywords = pd.read_csv(d / "keywords.csv")
        meta = pd.read_csv(d / "movies_metadata.csv", low_memory=False,
                           usecols=["id", "imdb_id", "title", "overview", "runtime", "poster_path",
                                    "release_date", "vote_average", "vote_count", "popularity",
                                    "original_language", "tagline", "production_countries", "genres"])
        meta = meta.rename(columns={"genres": "tmdb_genres"})
        depaul = pd.read_csv(d / "DePaul_dataset.csv")
        survey_path = d / "ContextualRecommendationFormResult.csv"
        survey = pd.read_csv(survey_path) if survey_path.exists() else pd.DataFrame()

        links = links.dropna(subset=["tmdbId"]).copy()
        links["tmdbId"] = links["tmdbId"].astype(int)
        meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
        meta = meta.dropna(subset=["id"]).drop_duplicates("id")
        meta["id"] = meta["id"].astype(int)
        for c in ("runtime", "vote_average", "vote_count", "popularity"):
            meta[c] = pd.to_numeric(meta[c], errors="coerce")
        keywords["id"] = pd.to_numeric(keywords["id"], errors="coerce")
        keywords = keywords.dropna(subset=["id"]).drop_duplicates("id")
        keywords["id"] = keywords["id"].astype(int)
        keywords["kw"] = keywords["keywords"].apply(_parse_kw)

        cat = movies.merge(links, on="movieId", how="inner")
        cat = cat.merge(meta, left_on="tmdbId", right_on="id", how="left", suffixes=("_ml", ""))
        cat = cat.merge(keywords[["id", "kw"]], left_on="tmdbId", right_on="id", how="left", suffixes=("", "_kw"))
        cat = cat.drop_duplicates("tmdbId").reset_index(drop=True)

        parsed = cat["title_ml"].apply(clean_ml_title)
        cat["ml_title"] = parsed.str[0]
        cat["year"] = parsed.str[1]
        cat["title"] = cat["title"].fillna(cat["ml_title"])
        rel_year = pd.to_datetime(cat["release_date"], errors="coerce").dt.year
        cat["year"] = cat["year"].fillna(rel_year)
        ml_genres = cat["genres"].fillna("").apply(lambda s: normalize_genres(s.split("|")))
        tmdb_genres = cat["tmdb_genres"].apply(
            lambda x: normalize_genres([d.get("name") for d in _safe_eval(x) if isinstance(d, dict)]))
        # TMDB lists genres in order of prominence (primary first) -> needed for mood matching
        cat["genre_list"] = [t if t else m for t, m in zip(tmdb_genres, ml_genres)]
        cat["kw"] = cat["kw"].apply(lambda v: v if isinstance(v, list) else [])
        cat["imdb"] = cat["imdbId"].apply(lambda x: f"tt{int(x):07d}" if pd.notna(x) else None)
        cat["runtime"] = cat["runtime"].where(cat["runtime"] > 0)
        cat["countries"] = cat["production_countries"].apply(
            lambda x: [d.get("iso_3166_1") for d in _safe_eval(x) if isinstance(d, dict)])

        stats = self.ratings.groupby("movieId")["rating"].agg(["mean", "count"])
        cat = cat.merge(stats, left_on="movieId", right_index=True, how="left")
        cat = cat.rename(columns={"mean": "ml_avg", "count": "ml_count"})
        cat["quality"] = weighted_rating(cat["vote_average"], cat["vote_count"])

        self.catalog = cat[["movieId", "tmdbId", "imdb", "title", "year", "genre_list", "kw", "overview",
                            "tagline", "runtime", "poster_path", "vote_average", "vote_count", "popularity",
                            "original_language", "countries", "ml_avg", "ml_count", "quality"]].copy()
        self.tmdb_index = pd.Series(self.catalog.index, index=self.catalog["tmdbId"])
        self.ml_index = pd.Series(self.catalog.index, index=self.catalog["movieId"])
        self.key_index = {}
        for i, r in self.catalog.iterrows():
            self.key_index.setdefault(film_key(r["title"], int(r["year"]) if pd.notna(r["year"]) else None), i)
        print(f"   ✓ Catalog: {len(self.catalog):,} movies")

        # ---- content model
        texts = [doc_text(g, k, o if isinstance(o, str) else "")
                 for g, k, o in zip(self.catalog["genre_list"], self.catalog["kw"], self.catalog["overview"])]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2),
                                          min_df=2, sublinear_tf=True)
        self.X = normalize(self.vectorizer.fit_transform(texts)).tocsr()
        print(f"   ✓ TF-IDF content model {self.X.shape}")

        # ---- SVD
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(self.ratings[["userId", "movieId", "rating"]], reader)
        self.trainset = data.build_full_trainset()
        self.svd = SVD(n_factors=50, n_epochs=30, reg_all=0.05, random_state=42)
        self.svd.fit(self.trainset)
        # catalog row -> SVD inner item id (or -1)
        inner = []
        for mid in self.catalog["movieId"]:
            try:
                inner.append(self.trainset.to_inner_iid(mid))
            except ValueError:
                inner.append(-1)
        self.cat_inner = np.array(inner)
        print(f"   ✓ SVD trained ({self.trainset.n_users} users, {self.trainset.n_items} items)")

        # ---- context
        survey_model = SurveyPriors()
        survey_model.train(survey)
        dep = DePaulContextLearner()
        genre_lookup = dict(zip(self.catalog["movieId"], self.catalog["genre_list"]))
        dep.train(depaul, links, genre_lookup)
        self.context = ContextScorer(survey_model, dep)
        print(f"   ✓ Context: {len(survey_model.lift)} survey priors, {len(dep.matrix)} DePaul patterns")
        return True

    # ------------------------------------------------------------------ lookups
    def row_by_tmdb(self, tmdb_id):
        try:
            return self.catalog.loc[int(self.tmdb_index[int(tmdb_id)])]
        except (KeyError, ValueError, TypeError):
            return None

    def match_local(self, title, year):
        for y in (year, (year or 0) - 1, (year or 0) + 1):
            i = self.key_index.get(film_key(title, y))
            if i is not None:
                return self.catalog.loc[i]
        return None

    def search_local(self, q, limit=12):
        q = q.lower().strip()
        if len(q) < 2:
            return self.catalog.iloc[0:0]
        m = self.catalog[self.catalog["title"].str.lower().str.contains(re.escape(q), na=False)]
        return m.sort_values("vote_count", ascending=False).head(limit)

    def vectorize(self, genres, overview, keywords=()):
        return normalize(self.vectorizer.transform([doc_text(genres, list(keywords), overview or "")])).tocsr()

    # ------------------------------------------------------------------ CF
    def fold_in(self, ml_ratings, reg=2.0):
        """ml_ratings: list of (movieId, rating). Returns (pu, bu) or None."""
        rows, ys = [], []
        mu = self.trainset.global_mean
        for mid, r in ml_ratings:
            try:
                iid = self.trainset.to_inner_iid(mid)
            except ValueError:
                continue
            rows.append(iid)
            ys.append(r - mu - self.svd.bi[iid])
        if len(rows) < 3:
            return None
        Q = self.svd.qi[rows]
        A = np.hstack([Q, np.ones((len(rows), 1))])
        lam = np.eye(A.shape[1]) * reg
        lam[-1, -1] = reg * 0.5
        sol = np.linalg.solve(A.T @ A + lam, A.T @ np.array(ys))
        return sol[:-1], sol[-1]

    def ml_user_vector(self, user_id):
        try:
            u = self.trainset.to_inner_uid(int(user_id))
        except ValueError:
            return None
        return self.svd.pu[u], self.svd.bu[u]

    def cf_predict_rows(self, rows, user_vec):
        """Predicted rating for catalog rows (NaN where item unknown to SVD)."""
        out = np.full(len(rows), np.nan)
        if user_vec is None:
            return out
        pu, bu = user_vec
        inner = self.cat_inner[rows]
        ok = inner >= 0
        ii = inner[ok]
        out[ok] = np.clip(self.trainset.global_mean + self.svd.bi[ii] + bu + self.svd.qi[ii] @ pu, 0.5, 5.0)
        return out
