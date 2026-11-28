"""Builds a compact copy of the datasets (only the columns/rows CineMood uses) for cloud deployment.
Usage: python tools/make_slim_data.py src deploy/huggingface/data"""
import shutil
import sys
from pathlib import Path

import pandas as pd

src, dst = Path(sys.argv[1] if len(sys.argv) > 1 else "src"), Path(sys.argv[2] if len(sys.argv) > 2 else "data")
dst.mkdir(parents=True, exist_ok=True)
for f in ["movies.csv", "ratings.csv", "links_small.csv", "DePaul_dataset.csv"]:
    if (src / f).exists():
        shutil.copy(src / f, dst / f)
# survey: drop respondents' names / timestamps (personal data) - only the genre answers are needed
survey = src / "ContextualRecommendationFormResult.csv"
if survey.exists():
    sv = pd.read_csv(survey)
    sv.drop(columns=[c for c in sv.columns if c.strip().lower() in ("name", "timestamp", "email", "email address")]).to_csv(
        dst / "ContextualRecommendationFormResult.csv", index=False)
links = pd.read_csv(src / "links_small.csv")
ids = set(pd.to_numeric(links["tmdbId"], errors="coerce").dropna().astype(int).astype(str))
cols = ["id", "imdb_id", "title", "overview", "runtime", "poster_path", "release_date", "vote_average", "vote_count",
        "popularity", "original_language", "tagline", "production_countries", "genres"]
meta = pd.read_csv(src / "movies_metadata.csv", usecols=cols, low_memory=False, dtype=str)
meta[meta["id"].isin(ids)].to_csv(dst / "movies_metadata.csv", index=False)
kw = pd.read_csv(src / "keywords.csv", dtype=str)
kw[kw["id"].isin(ids)].to_csv(dst / "keywords.csv", index=False)
for f in sorted(dst.iterdir()):
    print(f"{f.name:45s} {f.stat().st_size / 1e6:6.2f} MB")
