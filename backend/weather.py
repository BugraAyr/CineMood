"""
Current weather for the context model, from Open-Meteo (free, no API key, non-commercial use).
Weather data by Open-Meteo.com (CC BY 4.0) — attributed in the UI.
"""
import time

import httpx

from . import config
from .context import weather_kind

_cache = {}
TTL = 30 * 60


async def _get(url, params):
    key = url + repr(sorted(params.items()))
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < TTL:
        return hit[1]
    async with httpx.AsyncClient(timeout=config.HTTP_TIMEOUT, headers={"User-Agent": config.USER_AGENT}) as c:
        r = await c.get(url, params=params)
    r.raise_for_status()
    data = r.json()
    _cache[key] = (time.time(), data)
    return data


async def geocode(city, lang="tr"):
    d = await _get("https://geocoding-api.open-meteo.com/v1/search",
                   {"name": city, "count": 1, "language": lang[:2], "format": "json"})
    res = (d or {}).get("results") or []
    if not res:
        return None
    r = res[0]
    return {"lat": r["latitude"], "lon": r["longitude"], "name": r.get("name"), "country": r.get("country_code")}


async def current(lat=None, lon=None, city=None, lang="tr"):
    place = None
    if (lat is None or lon is None) and city:
        place = await geocode(city, lang)
        if not place:
            return None
        lat, lon = place["lat"], place["lon"]
    if lat is None or lon is None:
        return None
    d = await _get("https://api.open-meteo.com/v1/forecast",
                   {"latitude": round(float(lat), 3), "longitude": round(float(lon), 3),
                    "current": "temperature_2m,weather_code,is_day", "timezone": "auto"})
    cur = (d or {}).get("current") or {}
    code = cur.get("weather_code")
    return {"kind": weather_kind(code), "code": code, "temp": cur.get("temperature_2m"),
            "is_day": cur.get("is_day"), "place": (place or {}).get("name") or city,
            "lat": lat, "lon": lon}
