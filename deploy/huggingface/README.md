---
title: CineMood
emoji: 🎬
colorFrom: purple
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# CineMood

Mood & context-aware movie / series recommender (personal, non-commercial course project).

Secrets to set in **Settings → Variables and secrets**:

| Name | Required | What |
|---|---|---|
| `TMDB_API_KEY` | yes | your TMDB API key |
| `APP_PASSWORD` | recommended | password asked by the app (keeps the Space private to you) |
| `HF_TOKEN` + `PROFILE_REPO` | optional | write token + a private dataset repo (e.g. `you/cinemood-data`) so your Letterboxd / series profiles survive restarts |

This product uses the TMDB API but is not endorsed or certified by TMDB.
