"""Wrong-article guard: is the Wikipedia article a place was grounded in really about that place?

Dec 22: the list's "Fort San Diego, Cebu, Philippines" was grounded in the article for San Diego, California (its
coordinates, 32.7 N 117.2 W, are nowhere near the Philippines), and a whole run was spent on a story about a US city.

A place passes when the article's coordinates fall inside the listed country's border, give or take
``TOLERANCE_KM`` for coastal and border sites. The borders are Natural Earth's 1:50m admin-0 countries (public
domain), bundled in ``asia_admin0.json.gz`` (Asia plus the Maldives); the test is shapely point-in-polygon, offline.
A country the file doesn't know (or doesn't name) only has to be somewhere in Asia. Pure functions, no network."""

from __future__ import annotations

import gzip
import json
import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from shapely import make_valid
from shapely.geometry import Point, shape
from shapely.ops import nearest_points, unary_union
from shapely.prepared import prep

TOLERANCE_KM = 25.0
BORDERS_FILE = Path(__file__).with_name("asia_admin0.json.gz")
_ALIASES = {"burma": "myanmar", "viet nam": "vietnam", "korea": "south korea", "republic of korea": "south korea",
            "peoples republic of china": "china", "prc": "china", "lao pdr": "laos", "lao": "laos",
            "srilanka": "sri lanka", "timor leste": "east timor", "timor-leste": "east timor",
            "democratic republic of timor-leste": "east timor", "kyrgyz republic": "kyrgyzstan",
            "dem rep korea": "north korea", "democratic peoples republic of korea": "north korea",
            "hong kong": "china", "macau": "china", "macao": "china", "turkiye": "turkey",
            "uae": "united arab emirates"}


# Words that name a kind of place, not the place: "Fort", "Temple", "Island".
_GENERIC = {"fort", "fortress", "temple", "castle", "island", "islands", "palace", "cave", "caves", "tomb", "tombs",
            "monastery", "gompa", "stupa", "pagoda", "shrine", "ruins", "ancient", "old", "city", "town", "village",
            "national", "park", "lake", "river", "mount", "mountain", "valley", "bay", "beach", "church", "mosque",
            "the", "of", "and", "de", "la", "el", "al", "ruin", "gate", "wall", "walls", "complex", "site",
            "historic", "heritage", "royal", "great", "big", "little", "grand", "hill", "hills", "bridge", "garden",
            "gardens", "museum", "tower", "citadel", "cave-temples", "caves-temples"}


def _norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]+", " ", t.lower().replace("đ", "d")).strip()


def _key(country: str) -> str:
    key = _norm(country)
    return _ALIASES.get(key, key)


@lru_cache(maxsize=1)
def _borders() -> tuple[dict, object]:
    """({normalised country name: prepared geometry}, prepared union of every country in the file)."""
    with gzip.open(BORDERS_FILE, "rb") as f:
        doc = json.loads(f.read())
    by_name: dict[str, list] = {}
    everything = []
    for c in doc["countries"]:
        geom = shape({"type": c["type"], "coordinates": c["coordinates"]})
        if not geom.is_valid:                    # rounding to 0.001 deg can fold a tiny atoll onto itself
            geom = make_valid(geom)
        everything.append(geom)
        for n in c["names"]:
            by_name.setdefault(_norm(n), []).append(geom)
    countries = {k: unary_union(v) for k, v in by_name.items()}
    return countries, unary_union(everything)


def country_geometry(country: str):
    """The border of ``country`` (a shapely geometry); all of Asia when the name is empty or unknown."""
    countries, asia = _borders()
    return countries.get(_key(country), asia)


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(a)))


def km_outside(lat: float, lon: float, country: str) -> float:
    """0 inside the country's border, else the distance in km to its nearest point."""
    geom = country_geometry(country)
    pt = Point(lon, lat)
    if geom.contains(pt):
        return 0.0
    near = nearest_points(geom, pt)[0]
    return _km(lat, lon, near.y, near.x)


def in_country(lat: float, lon: float, country: str, tolerance_km: float = TOLERANCE_KM) -> bool:
    return km_outside(lat, lon, country) <= tolerance_km


def distinctive_tokens(place: str) -> set[str]:
    """The words of a place's name that tell it from every other fort or temple ("Kalinjar" in "Kalinjar Fort")."""
    return {t for t in _norm(place).split() if len(t) >= 3 and t not in _GENERIC}


def wrong_article_reason(place: str, country: str, article_title: str, lat: float | None,
                         lon: float | None) -> str:
    """Why the grounded article is not about this place, or "": its coordinates fall outside the place's country, or
    (no coordinates) its title doesn't contain the place's distinctive name."""
    if lat is not None and lon is not None:
        out = km_outside(float(lat), float(lon), country)
        if out > TOLERANCE_KM:
            return (f"the article {article_title!r} is at {float(lat):.2f}, {float(lon):.2f}, {out:.0f} km outside "
                    f"{country or 'Asia'}")
        return ""
    want = distinctive_tokens(place)
    if want and not (want & set(_norm(article_title).split())):
        return (f"the article {article_title!r} has no coordinates and its title does not contain "
                f"{', '.join(sorted(want))!r}")
    return ""
