"""Wrong-article guard: is the Wikipedia article a place was grounded in really about that place?

Dec 22: the list's "Fort San Diego, Cebu, Philippines" was grounded in the article for San Diego, California (its
coordinates, 32.7 N 117.2 W, are nowhere near the Philippines), and a whole run was spent on a story about a US city.

There are no country polygons in this project (``advisory_areas`` holds only small hulls of advisory zones), so each
country gets a generous bounding box (about 0.5 degrees of margin): enough to tell the Philippines from California
or Cebu from Cebu's namesakes, not a border test. Pure functions, no network."""

from __future__ import annotations

import re
import unicodedata

MARGIN_DEG = 0.5

# (south, west, north, east) of each country the channel covers.
COUNTRY_BOXES: dict[str, tuple[float, float, float, float]] = {
    "india": (6.5, 68.0, 35.7, 97.5), "nepal": (26.3, 80.0, 30.5, 88.3), "bhutan": (26.7, 88.7, 28.4, 92.2),
    "china": (18.0, 73.4, 53.6, 135.1), "pakistan": (23.6, 60.8, 37.1, 77.9),
    "bangladesh": (20.6, 88.0, 26.7, 92.7), "sri lanka": (5.8, 79.6, 9.9, 81.9),
    "maldives": (-0.8, 72.5, 7.2, 73.8), "myanmar": (9.5, 92.1, 28.6, 101.2),
    "thailand": (5.6, 97.3, 20.5, 105.7), "laos": (13.9, 100.0, 22.6, 107.7),
    "cambodia": (10.4, 102.3, 14.7, 107.7), "vietnam": (8.4, 102.1, 23.4, 109.5),
    "malaysia": (0.8, 99.6, 7.4, 119.3), "singapore": (1.15, 103.6, 1.5, 104.1),
    "indonesia": (-11.1, 95.0, 6.1, 141.1), "philippines": (4.5, 116.9, 21.2, 126.7),
    "brunei": (4.0, 114.0, 5.1, 115.4), "timor-leste": (-9.6, 124.0, -8.1, 127.4),
    "japan": (24.0, 122.9, 45.6, 146.0), "south korea": (33.0, 124.5, 38.7, 131.9),
    "north korea": (37.6, 124.0, 43.1, 131.0), "taiwan": (21.8, 119.3, 25.4, 122.1),
    "mongolia": (41.5, 87.7, 52.2, 119.9), "kazakhstan": (40.5, 46.5, 55.5, 87.4),
    "kyrgyzstan": (39.1, 69.2, 43.3, 80.3), "tajikistan": (36.6, 67.3, 41.1, 75.2),
    "turkmenistan": (35.1, 52.4, 42.8, 66.7), "uzbekistan": (37.1, 55.9, 45.6, 73.2),
    "afghanistan": (29.3, 60.4, 38.5, 75.2), "iran": (24.9, 44.0, 39.8, 63.4),
}
ASIA_BOX = (-12.0, 26.0, 56.0, 150.0)          # any other country: still must be somewhere in Asia
_ALIASES = {"burma": "myanmar", "viet nam": "vietnam", "east timor": "timor-leste", "korea": "south korea",
            "republic of korea": "south korea", "peoples republic of china": "china", "prc": "china",
            "hong kong": "china", "macau": "china", "lao pdr": "laos", "lao": "laos", "srilanka": "sri lanka"}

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


def country_box(country: str) -> tuple[float, float, float, float]:
    key = _norm(country).replace("  ", " ")
    key = _ALIASES.get(key, key)
    return COUNTRY_BOXES.get(key, ASIA_BOX)


def in_country(lat: float, lon: float, country: str) -> bool:
    s, w, n, e = country_box(country)
    return (s - MARGIN_DEG) <= lat <= (n + MARGIN_DEG) and (w - MARGIN_DEG) <= lon <= (e + MARGIN_DEG)


def distinctive_tokens(place: str) -> set[str]:
    """The words of a place's name that tell it from every other fort or temple ("Kalinjar" in "Kalinjar Fort")."""
    return {t for t in _norm(place).split() if len(t) >= 3 and t not in _GENERIC}


def wrong_article_reason(place: str, country: str, article_title: str, lat: float | None,
                         lon: float | None) -> str:
    """Why the grounded article is not about this place, or "": its coordinates fall outside the place's country, or
    (no coordinates) its title doesn't contain the place's distinctive name."""
    if lat is not None and lon is not None:
        if not in_country(float(lat), float(lon), country):
            return (f"the article {article_title!r} is at {float(lat):.2f}, {float(lon):.2f}, outside "
                    f"{country or 'Asia'}")
        return ""
    want = distinctive_tokens(place)
    if want and not (want & set(_norm(article_title).split())):
        return (f"the article {article_title!r} has no coordinates and its title does not contain "
                f"{', '.join(sorted(want))!r}")
    return ""
