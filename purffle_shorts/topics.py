"""Where video ideas come from. Mix sources with TOPIC_SOURCES, optionally weighted:
TOPIC_SOURCES=niche:4,trending:1,wikipedia:1

  niche      the AI picks a fresh, specific topic inside one of your NICHES (default)
  trending   today's Google Trends searches for TRENDS_GEO (tragedies and elections are skipped)
  wikipedia  "On this day" historical events
  reddit     r/todayilearned top posts of the day
  file       your own list: one topic per line in topics.txt (each used once)
  list       a ranked JSON list of places (TOPIC_LIST_FILE), e.g. written weekly by a scout tool; when
             set it is picked from first, and skipped when missing, stale or used up
  rss        the newest unused item from your RSS_FEEDS (blogs, news sites, podcasts)
  search     questions people type into YouTube's search box about one of your NICHES

Ideas saved by the planner (`plan` command or the Studio's Ideas page) are always used first.
A single video can also be made from a web page (--url) or a local text/markdown file (--from-file).
"""

from __future__ import annotations

import html
import json
import logging
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from .config import Settings
from .history import History
from .utils import http, raise_for_status

log = logging.getLogger("purffle")

SENSITIVE = re.compile(
    r"\b(dies|died|dead|death|killed|kills|murder\w*|shooting|shot|crash\w*|funeral|obituary|suicide|attack\w*|"
    r"wars?|bomb\w*|hostage|victims?|arrested|charged|rape|abuse|massacre|genocide|terror\w*|assassinat\w*|coup|"
    r"elect\w*|ballot|campaign|president|prime minister|parliament)\b", re.I)


@dataclass
class Topic:
    subject: str
    source: str
    key: str = ""
    context: str = ""
    style: str = ""
    idea_id: int | None = None
    keywords: list[str] = field(default_factory=list)  # real YouTube searches handed to the script writer
    source_url: str = ""     # the grounding article's URL (shown in the description, saved in metadata)
    source_text: str = ""    # the grounding article's plain text (facts must come from here, not be invented)
    source_full: str = ""    # more of the same article (factcheck.SOURCE_FETCH_CHARS): what claims are checked against
    claim_reports: list = field(default_factory=list)   # factcheck.verify_claims reports (saved as claims.json)
    # A place from a ranked list: its exact Wikipedia article and coordinates (looked up, never searched for).
    wiki_title: str = ""
    place: str = ""
    country: str = ""
    region: str = ""         # a listed place's state/province (from the list): the advisory check needs no LLM
    lat: float | None = None
    lon: float | None = None


def article_page(title: str, lang: str = "en", max_chars: int = 5000, *, strict: bool = False) -> dict | None:
    """The Wikipedia article with exactly this ``title`` (redirects followed, never a search - so "Ban Rak
    Thai" can't turn into a different article): {title, url, text, lat, lon}, or None if it doesn't exist.
    ``strict``: a failed request raises instead of looking like a missing article (an outage is not a
    reason to give up on the place)."""
    try:
        r = http().get(f"https://{lang}.wikipedia.org/w/api.php", timeout=20, params={
            "action": "query", "format": "json", "formatversion": 2, "redirects": 1, "titles": title,
            "prop": "extracts|coordinates", "explaintext": 1, "exsectionformat": "plain",
            "colimit": 1, "coprimary": "all"})
        raise_for_status(r, "Wikipedia article")
        pages = (r.json().get("query") or {}).get("pages") or []
        page = pages[0] if pages else None
        if not page or page.get("missing") or not page.get("extract"):
            return None
        co = (page.get("coordinates") or [{}])[0]
        name = page.get("title", title)
        return {"title": name, "url": f"https://{lang}.wikipedia.org/wiki/{name.replace(' ', '_')}",
                "text": re.sub(r"\n{3,}", "\n\n", str(page["extract"]).strip())[:max_chars],
                "lat": co.get("lat"), "lon": co.get("lon")}
    except Exception as e:
        log.warning("Wikipedia article %r failed: %s", title, e)
        if strict:
            raise
        return None


def wiki_page_title(url: str) -> str:
    """'https://en.wikipedia.org/wiki/Shey_Gompa' -> 'Shey Gompa' (the article a video was grounded in)."""
    from urllib.parse import unquote
    return unquote(url.rsplit("/wiki/", 1)[1]).replace("_", " ") if "/wiki/" in (url or "") else ""


def article(query: str, lang: str = "en", max_chars: int = 5000) -> tuple[str, str]:
    """Plain text and URL of the best-matching Wikipedia article for ``query`` (free API, no key). Used to
    ground a story in real facts. Returns ("", "") on any failure, so grounding is best-effort."""
    try:
        r = http().get(f"https://{lang}.wikipedia.org/w/api.php", timeout=20, params={
            "action": "query", "format": "json", "redirects": 1,
            "generator": "search", "gsrsearch": query, "gsrlimit": 1, "gsrnamespace": 0,
            "prop": "extracts", "explaintext": 1, "exsectionformat": "plain"})
        raise_for_status(r, "Wikipedia article")
        pages = (r.json().get("query") or {}).get("pages") or {}
        page = next(iter(pages.values()), None) if isinstance(pages, dict) else (pages[0] if pages else None)
        if not page or not page.get("extract"):
            return "", ""
        title = page.get("title", "")
        text = re.sub(r"\n{3,}", "\n\n", str(page["extract"]).strip())[:max_chars]
        url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
        return text, url
    except Exception as e:
        log.warning("Wikipedia grounding for %r failed: %s", query, e)
        return "", ""


def place_coordinates(query: str, lang: str = "en") -> tuple[float, float] | None:
    """(lat, lon) of the best-matching Wikipedia article for ``query`` (free API, no key), so Commons images
    can be found by geography rather than by name alone. Returns None on any failure."""
    try:
        r = http().get(f"https://{lang}.wikipedia.org/w/api.php", timeout=20, params={
            "action": "query", "format": "json", "redirects": 1,
            "generator": "search", "gsrsearch": query, "gsrlimit": 1, "gsrnamespace": 0,
            "prop": "coordinates", "colimit": 1, "coprimary": "all"})   # some articles tag theirs non-primary
        raise_for_status(r, "Wikipedia coordinates")
        pages = (r.json().get("query") or {}).get("pages") or {}
        page = next(iter(pages.values()), None) if isinstance(pages, dict) else (pages[0] if pages else None)
        co = ((page or {}).get("coordinates") or [{}])[0]
        if "lat" in co and "lon" in co:
            return float(co["lat"]), float(co["lon"])
    except Exception as e:
        log.warning("Wikipedia coordinates for %r failed: %s", query, e)
    return None


# This channel is hidden natural + historic places only. Skip modern attractions: zoos, theme parks, malls,
# resorts, hotels and the like — but only when the place IS one: named as one, or defined as one by its
# article ("X is a beach resort"). A town that merely HAS resorts or a mall ("a seaside resort town",
# "hosts the Ulu Ulu Resort", "resort islands") is not one.
_ATTRACTIONS = (r"zoos?|safari parks?|wildlife parks?|theme parks?|amusement parks?|water ?parks?|aqua ?parks?|"
                r"fun ?fairs?|aquariums?|oceanariums?|marine parks?|bird parks?|dolphinariums?|"
                r"glass[- ](?:bridges?|skywalks?|walkways?|footpaths?|platforms?)|skywalks?|"
                r"shopping (?:malls?|centres?|centers?|complex(?:es)?)|outlet (?:malls?|villages?)|retail parks?|"
                r"malls?|resorts?|hotels?|casinos?|golf courses?|holiday parks?|caravan parks?|"
                r"stadiums?|convention (?:centres?|centers?)|observation (?:decks?|towers?|wheels?)|ferris wheels?")
# Natural areas whose post-1950 dates are when they were protected, not when the place "opened".
_PROTECTED = (r"national parks?|national (?:protected|scenic) areas?|nature reserves?|wildlife (?:reserves?|"
              r"sanctuar(?:y|ies))|game reserves?|forest reserves?|biosphere reserves?|bird sanctuar(?:y|ies)|"
              r"marine (?:reserves?|protected areas?)|protected (?:areas?|landscapes?)|conservation areas?|"
              r"ramsar sites?|world heritage sites?|geoparks?")
# The place itself is one of these, so its own opening date counts even though such words are otherwise
# "a facility at the site".
_FACILITIES = (r"museums?|galler(?:y|ies)|visitors?'? cent(?:re|er)s?|information cent(?:re|er)s?|"
               r"interpretation cent(?:re|er)s?|homestays?|lodges?|guest ?houses?|hostels?|hotels?|"
               r"restaurants?|caf[eé]s?|gift shops?|ticket offices?")


def _defined_as(kinds: str) -> re.Pattern:
    """'<the place> is/was a(n) [up to 4 words] <kind>' — the article's own definition of what the place IS,
    not a thing it contains. Not when the kind only describes a settlement or area ("a resort town")."""
    return re.compile(
        r"\b(?:is|was|are|were)\s+(?:one\s+of\s+the\s+|an?\s+|the\s+|[\w’'-]+[’']s\s+)(?:[\w’'-]+\s+){0,4}?"
        rf"(?P<kind>{kinds})\b(?!\s+(?:towns?|city|cities|villages?|areas?|regions?|islands?|destinations?|"
        r"communit(?:y|ies)|districts?|municipalit(?:y|ies)|strips?|coasts?|count(?:y|ies)|provinces?))", re.I)


_ATTRACTION_RE = re.compile(rf"\b(?P<kind>{_ATTRACTIONS})\b", re.I)      # in the place's name
_ATTRACTION_DEF_RE = _defined_as(_ATTRACTIONS)
_PROTECTED_DEF_RE = _defined_as(_PROTECTED)
_FACILITY_DEF_RE = _defined_as(_FACILITIES)
_LEAD_CHARS = 600                 # the article's opening sentences, where it says what the place is
# "opened/founded/built in YYYY" — used to reject attractions whose only recorded date is after 1950.
_OPEN_YEAR_RE = re.compile(
    r"\b(?:open(?:ed|ing)?|inaugurat\w*|establish\w*|founded|built|constructed|completed|commissioned)\b"
    r"[^.]{0,40}?\b(1\d{3}|20\d{2})\b", re.I)
# Dates that are about something else than the place itself opening, so they don't make it "modern":
_FACILITY_RE = re.compile(rf"\b(?:{_FACILITIES})\b", re.I)               # a museum/lodge/visitor centre AT it
_RESTORED_RE = re.compile(r"\b(?:restor|renovat|reconstruct|rebuil|conserv|excavat|repair|stabili[sz]|refurbish|"
                          r"reopen)\w*", re.I)
_DESIGNATED_RE = re.compile(rf"\b(?:designat\w*|declared|gazetted|inscribed|listed as|unesco|world heritage|"
                            rf"biosphere|sanctuar(?:y|ies)|{_PROTECTED})\b", re.I)
_ADMIN_RE = re.compile(r"\b(?:communes?|districts?|municipalit(?:y|ies)|townships?|count(?:y|ies)|subdistricts?|"
                       r"provinces?|prefectures?)\b[^.]{0,40}\b(?:establish|creat|form|found|merg)\w*|"
                       r"\b(?:establish|creat|form)\w*\s+as\s+an?\s+(?:commune|district|municipality|township|"
                       r"county|subdistrict|province|prefecture|city|town)\b", re.I)


def _sentence(text: str, start: int, end: int) -> str:
    a = max(text.rfind(". ", 0, start), text.rfind("\n", 0, start)) + 1
    ends = [i for i in (text.find(". ", end), text.find("\n", end)) if i != -1]
    return text[a:min(ends) if ends else len(text)]


def modern_attraction_reason(subject: str, article: str = "") -> str:
    """Why ``subject`` is a modern attraction rather than a hidden natural/historic place — or "" if it is
    fine. Blocks a zoo / theme park / mall / resort / hotel ... when the place IS one (its name, or the
    article's own definition of it), and a place whose only recorded opening/founding year is after 1950.
    That year rule ignores dates that aren't the place opening: a museum, visitor centre or lodge AT the site,
    a restoration, a protected-area or heritage designation, or an administrative change. (The year it
    "opened to the public" still counts: a 2016 glass bridge is modern even in a region with old history.)"""
    lead = article[:_LEAD_CHARS]
    m = _ATTRACTION_RE.search(subject or "") or _ATTRACTION_DEF_RE.search(lead)
    if m:
        return f"looks like a {m.group('kind').strip().lower()}"
    if _PROTECTED_DEF_RE.search(lead):
        return ""                 # a national park / nature reserve: its dates are when it was protected
    is_facility = bool(_FACILITY_DEF_RE.search(lead))       # the place IS a museum etc.: its date counts
    years = []
    for y in _OPEN_YEAR_RE.finditer(article):
        s = _sentence(article, y.start(), y.end())
        if _RESTORED_RE.search(s) or _DESIGNATED_RE.search(s) or _ADMIN_RE.search(s):
            continue
        if not is_facility and _FACILITY_RE.search(s):
            continue
        years.append(int(y.group(1)))
    if years and min(years) > 1950:
        return f"opened {min(years)} (after 1950)"
    return ""


_WAR_LEAD_CHARS = 1200
MIN_ARTICLE_CHARS = 4000        # the Scout's floor: a thinner article cannot support a story
# Dec 12-14: "Puning's GDP Reached 61.358 Billion RMB" - the article for a modern city is mostly statistics.
_ECONOMIC_ARTICLE_RE = re.compile(
    r"\bGDP\b|gross domestic product|per capita|\bbillion\b|\bRMB\b|\byuan\b|annual (?:revenue|output)|"
    r"registered capital|\bper cent\b", re.I)
_ADMIN_LEAD_RE = re.compile(
    r"\b(?:is|was) an? (?:[\w'-]+[ -]){0,4}?(?:city|town|county|district|municipality|prefecture|township|suburb)\b",
    re.I)


def economic_article_reason(article: str) -> str:
    """Why an article is a modern city or district's statistics rather than a place's story: its lead defines it as
    a city/county/district AND the text is full of GDP, billions and per-capita figures. "" otherwise."""
    hits = {m.group(0).lower() for m in _ECONOMIC_ARTICLE_RE.finditer(article or "")}
    if len(hits) >= 2 and _ADMIN_LEAD_RE.search((article or "")[:_LEAD_CHARS]):
        return f"a modern city/district article, mostly economic statistics ({', '.join(sorted(hits)[:3])})"
    return ""


# Dec 22: Corregidor and Dien Bien Phu are articles about a 20th-century battle; the channel tells the deep past.
_WAR_WORD_RE = re.compile(
    r"\b(wars?|battles?|sieges?|invasions?|invaded|offensives?|bombard\w*|bombed|surrender\w*|garrison|troops|"
    r"occupation|occupied|captured|assault\w*|campaign|liberat\w*|massacre\w*|guerrilla|retreat\w*)\b", re.I)
_MODERN_WAR_RE = re.compile(
    r"World War|WWII|WW2|Second World|First World|Pacific War|Vietnam War|Indochina War|Korean War|Viet Minh|"
    r"Japanese (?:forces|invasion|occupation|troops)|Pearl Harbor|Philippine.American War|Spanish.American War|"
    r"Cold War|Khmer Rouge|Civil War", re.I)
_YEAR_RE = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_OLD_CUE_RE = re.compile(
    r"\b(?:in|since|by|around|about|circa|c\.|from|until|AD)\s+(\d{3,4})\b|\b(\d{1,2})(?:st|nd|rd|th)[- ]century|"
    r"\b(ancient|medieval|dynast\w+|empire|sultanate)\b", re.I)


def _old_cue(text: str) -> bool:
    for m in _OLD_CUE_RE.finditer(text):
        if m.group(1) and int(m.group(1)) >= 1900:
            continue
        if m.group(2) and int(m.group(2)) >= 20:
            continue
        return True
    return False


def war_article_reason(article: str) -> str:
    """Why an article is mainly about a 20th-century battle or war (Corregidor, Dien Bien Phu), or "". Pure text,
    no LLM: the lead names a post-1900 war with no older history beside it, and at least two sentences tell
    it; or the article tells it far more often than any older history. Places with a WWII chapter among centuries
    of older history (Fort Santiago) pass."""
    article = article or ""
    lead = article[:_WAR_LEAD_CHARS]
    sentences = [x for x in re.split(r"(?<=[.!?])\s+|\n", article) if x.strip()]
    modern = sum(1 for x in sentences if _WAR_WORD_RE.search(x)
                 and (_MODERN_WAR_RE.search(x) or any(int(y) >= 1900 for y in _YEAR_RE.findall(x))))
    old = sum(1 for x in sentences if _old_cue(x))
    signal = bool(_MODERN_WAR_RE.search(lead)) or (
        bool(_WAR_WORD_RE.search(lead)) and any(int(y) >= 1900 for y in _YEAR_RE.findall(lead)))
    if (signal and not _old_cue(lead) and modern >= 2) or (modern >= 5 and modern > old):
        return f"an article mainly about a 20th-century battle or war ({modern} sentences tell it, {old} older history)"
    return ""


def story_place_check(subject: str, article: str) -> tuple[str, str]:
    """(kind, reason) of the first Scout place filter a place fails, or ("", ""). The kinds are what the weekly
    count is keyed by: modern attraction, thin article, no real history, economic statistics."""
    r = modern_attraction_reason(subject, article)
    if r:
        return "modern attraction", r
    if len(article or "") < MIN_ARTICLE_CHARS:
        return "thin article", f"article too thin to support a story ({len(article or ''):,} characters, under {MIN_ARTICLE_CHARS:,})"
    if not has_real_history(article):
        return "no real history", "no real pre-1900 history in the article"
    r = economic_article_reason(article)
    if r:
        return "economic statistics", r
    r = war_article_reason(article)
    return ("modern war", r) if r else ("", "")


def story_place_reason(subject: str, article: str) -> str:
    """The Scout's place filters, applied to a place the Maker's own LLM proposed (the niche fallback): why it
    cannot carry a story, or ""."""
    return story_place_check(subject, article)[1]


def log_rejection(history, place: str, kind: str, reason: str, source: str) -> None:
    """Log (and count, for list-status) a place a story filter turned away. Never raises."""
    log.info("FILTER REJECT [%s] %s: %s (%s)", kind, place, reason, source)
    try:
        history.note_rejection(place, kind, reason, source)
    except Exception as e:  # noqa: BLE001 - a counter must never stop a run
        log.debug("rejection not counted: %s", e)


_OLD_CENTURY_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)[- ]century\b", re.I)
_BCE_RE = re.compile(r"\b(?:BCE?|B\.C\.?E?\.?)\b")
_OLD_ERA_RE = re.compile(
    r"\b(ancient|medieval|mediaeval|prehistoric|dynasty|dynasties|empire|kingdom|sultanate|caliphate|"
    r"antiquity|Iron Age|Bronze Age|Neolithic|Palaeolithic|Paleolithic|centuries[- ]old|millennia[- ]old)\b",
    re.I)
# A dated event in the past: "in 1565", "founded c. 850", "AD 1200" — a real year, so false positives like
# "1,200 metres" (comma) or a bare measurement don't count as history.
_OLD_DATE_RE = re.compile(r"\b(?:in|since|by|around|about|circa|c\.?|AD)\s+(\d{3,4})\b", re.I)


def has_real_history(article: str) -> bool:
    """True when the Wikipedia text records real events before ~1900 — a BCE date, an early century, a dated
    pre-1900 event, or an unambiguous historical era. This gates the AI-illustrated ``history`` format; places
    without such a record get the present-day ``place`` format (real photos only)."""
    if not article:
        return False
    if _BCE_RE.search(article) or _OLD_ERA_RE.search(article):
        return True
    if any(int(y) < 1900 for y in _OLD_DATE_RE.findall(article)):
        return True
    return any(int(c) <= 19 for c in _OLD_CENTURY_RE.findall(article))


def history_depth(article: str) -> int:
    """How much real pre-1900 history the text records: the number of DISTINCT markers — BCE dates, early
    centuries, dated pre-1900 events and historical eras. 0 means has_real_history() is False."""
    if not article:
        return 0
    marks = {m.group(0).lower().replace(".", "") for m in _BCE_RE.finditer(article)}
    marks |= {m.lower() for m in _OLD_ERA_RE.findall(article)}
    marks |= {f"y{y}" for y in _OLD_DATE_RE.findall(article) if int(y) < 1900}
    marks |= {f"c{c}" for c in _OLD_CENTURY_RE.findall(article) if int(c) <= 19}
    return len(marks)


def _weighted_sources(settings: Settings) -> list[tuple[str, float]]:
    out = []
    for item in settings.topic_sources or ["niche"]:
        name, _, w = item.partition(":")
        try:
            weight = float(w) if w else 1.0
        except ValueError:
            weight = 1.0
        out.append((name.strip().lower(), max(0.0, weight)))
    return out or [("niche", 1.0)]


def from_niche(settings: Settings) -> Topic:
    niche = random.choice(settings.niches or ["interesting facts"])
    return Topic(niche, "niche", key="")


def from_file(settings: Settings, history: History) -> Topic | None:
    p = Path(settings.topics_file)
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key = f"file:{line}"
        if not history.topic_used(key):
            return Topic(line, "file", key=key)
    log.info("All topics in %s have been used", p)
    return None


def list_subject(place: str, region: str = "", country: str = "") -> str:
    """The topic subject for a listed place — "Place, Region, Country" — leaving out any part the name
    already contains (e.g. "Gokarna, Karnataka, India"; "Singapore Botanic Gardens, Singapore")."""
    parts = [place.strip()]
    for x in (region.strip(), country.strip()):
        if x and x.lower() not in " ".join(parts).lower():
            parts.append(x)
    return ", ".join(p for p in parts if p)


def _read_list(settings: Settings) -> tuple[dict | None, datetime | None, str]:
    """(data, generated, "") for the configured topic list, or (None, None, why) when there is none to use:
    not configured, missing, unreadable, or stale (older than TOPIC_LIST_MAX_AGE_DAYS)."""
    if not settings.topic_list_file:
        return None, None, "no topic list is configured"
    p = Path(settings.topic_list_file)
    if not p.exists():
        return None, None, f"topic list {p} not found"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        generated = datetime.fromisoformat(str(data.get("generated") or "").replace("Z", "+00:00"))
    except (OSError, ValueError, AttributeError) as e:
        return None, None, f"topic list {p} is unreadable ({e})"
    if generated.tzinfo is None:
        generated = generated.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - generated).days
    if age > settings.topic_list_max_age_days:
        return None, None, f"topic list {p} is stale ({age} days old, max {settings.topic_list_max_age_days})"
    return data, generated, ""


def list_status(settings: Settings, history: History) -> dict:
    """What is left on the topic list, without claiming anything: ``usable`` places are not used, not made in
    the last PLACE_REUSE_DAYS days and not held by the country pacing rule; ``waiting`` ones are held by
    pacing (they come back in a few days). ``why`` says why the list cannot be used at all (usable is 0).
    The launcher asks this before a run and asks the Scout for a top-up when it is low."""
    out = {"usable": 0, "waiting": 0, "used": 0, "recent": 0, "total": 0, "why": "", "generated": ""}
    data, generated, why = _read_list(settings)
    if data is None:
        out["why"] = why
        return out
    out["generated"] = generated.isoformat(timespec="seconds")
    stamp = generated.date().isoformat()
    for e in data.get("places") or []:
        if not isinstance(e, dict):
            continue
        place, country = (str(e.get(k) or "").strip() for k in ("place", "country"))
        if not place:
            continue
        out["total"] += 1
        lat, lon = e.get("lat"), e.get("lon")
        if history.topic_used(f"list:{stamp}:{place}|{country}".lower()):
            out["used"] += 1
        elif history.place_recently_made(
                wiki_page=str(e.get("wikipedia_title") or ""), lat=lat if isinstance(lat, (int, float)) else None,
                lon=lon if isinstance(lon, (int, float)) else None, place=place, country=country):
            out["recent"] += 1
        elif history.country_quota_reason(country, settings.place_country_gap_days,
                                          settings.place_country_week_max):
            out["waiting"] += 1
        else:
            out["usable"] += 1
    return out


NICHE_PLACE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"places": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": {"place": {"type": "string"}, "region": {"type": "string"}, "country": {"type": "string"},
                       "wikipedia_title": {"type": "string"}},
        "required": ["place", "region", "country", "wikipedia_title"]}}},
    "required": ["places"]}


def niche_place(llm, settings: Settings, history: History, niche: str, *, n: int = 8, rounds: int = 2) -> Topic | None:
    """A niche topic on a place channel, resolved to ONE real place BEFORE the script is written (Nov 27-29: the
    fallback kept landing on Hampi and Pulga, made within the last 90 days, and each run spent a script, a
    claim check and a rewrite before the 90-day rule skipped it).

    The LLM is given the places made in the last PLACE_REUSE_DAYS days and the countries held by pacing, and
    names ``n`` candidates with their exact Wikipedia titles. Each is rejected, cheapest check first, when its
    name matches a recent place, its article is missing, it is the same article or coordinates as a recent
    video, or its country is held by the pacing rule; the first that passes becomes the topic (grounded in
    exactly that article). Returns None when the LLM cannot be asked (the old way takes over); raises
    SkipTopic when every candidate was already made or is held."""
    from .history import PLACE_REUSE_DAYS, place_recently_used
    from .media import SkipTopic

    recent = [r for r in history.recent_places(PLACE_REUSE_DAYS) if r]
    held = [] if settings.relax_pacing else sorted(
        {c for c in (r.rsplit(",", 1)[-1].strip() for r in recent) if c and history.country_quota_reason(
            c, settings.place_country_gap_days, settings.place_country_week_max)})
    avoid_names = list(recent)
    rejected: list[str] = []
    lang = settings.language.split("-")[0]
    for _ in range(rounds):
        user = (f"Name {n} DIFFERENT specific real places for short travel videos in this niche: {niche}. "
                "Each must have its own English Wikipedia article (give its exact title), a dramatic human story "
                "in its history, and many photos on Wikimedia Commons. Not a famous icon, a zoo, theme park, mall, "
                "resort or hotel; nothing in Tibet or Xinjiang.\n"
                + ("Do NOT name any of these - videos were made about them in the last "
                   f"{PLACE_REUSE_DAYS} days: " + "; ".join(avoid_names[-120:]) + "\n" if avoid_names else "")
                + ("Do NOT use these countries, they had enough videos this week: " + ", ".join(held) + "\n"
                   if held else ""))
        try:
            data = llm.complete_json("You are a travel researcher for a YouTube Shorts channel. Reply with strict "
                                     "JSON.", user, schema=NICHE_PLACE_SCHEMA,
                                     max_tokens=1500, temperature=0.9)
        except Exception as e:  # noqa: BLE001
            log.warning("Niche place proposal failed (%s); the topic is left to the script writer", e)
            return None
        cands = [c for c in ((data.get("places") if isinstance(data, dict) else None) or []) if isinstance(c, dict)]
        for c in cands:
            place, region, country, title = (str(c.get(k) or "").strip()
                                             for k in ("place", "region", "country", "wikipedia_title"))
            if not place or not title:
                continue
            label = f"{place}, {country}" if country else place
            if place_recently_used(place, country, recent):
                why = "its name matches a place made in the last 90 days"
            elif country and country in held and not settings.relax_pacing:
                why = f"{country} is held by country pacing"
            else:
                page = article_page(title, lang, max_chars=5000)
                if not page:
                    why = "no such Wikipedia article"
                elif story_place_check(list_subject(place, region, country), page["text"])[0]:
                    kind, reason = story_place_check(list_subject(place, region, country), page["text"])
                    log_rejection(history, label, kind, reason, "niche")
                    why = "fails the Scout's filters: " + reason
                else:
                    made = history.place_recently_made(wiki_page=page["title"], lat=page["lat"], lon=page["lon"],
                                                       place=place, country=country)
                    if made:
                        why = f"already made in the last {PLACE_REUSE_DAYS} days ({made})"
                    elif (country and not settings.relax_pacing and history.country_quota_reason(
                            country, settings.place_country_gap_days, settings.place_country_week_max)):
                        why = f"{country} is held by country pacing"
                    else:
                        log.info("Niche place: %s (%s)", label, page["title"])
                        return Topic(list_subject(place, region, country), "niche", key="", wiki_title=page["title"],
                                     place=place, country=country, region=region, lat=page["lat"], lon=page["lon"])
            rejected.append(label)
            avoid_names.append(label)
            log.info("Niche place: %s rejected before the script - %s", label, why)
    raise SkipTopic("every place proposed for the niche was already made in the last "
                    f"{PLACE_REUSE_DAYS} days, is held by country pacing or fails the story filters: "
                    + "; ".join(rejected[:8]))


def from_list(settings: Settings, history: History) -> Topic | None:
    """The next place from an external ranked list (TOPIC_LIST_FILE, e.g. written weekly by a scout tool):
    JSON {"generated": "<ISO date>", "places": [{"place", "region", "country"}, ...]} in rank order.

    An entry is claimed when picked, so a place that later gets skipped doesn't block the list; places made
    within PLACE_REUSE_DAYS are passed over (same Wikipedia page or coordinates, not just a similar name).
    The entry's ``wikipedia_title``/``lat``/``lon`` ride along on the Topic, so it is grounded in exactly that
    article. Returns None — and the normal topic sources take over — when no
    list is configured, the file is missing or unreadable, older than TOPIC_LIST_MAX_AGE_DAYS, or used up."""
    if not settings.topic_list_file:
        return None
    p = Path(settings.topic_list_file)
    if not p.exists():
        log.info("Topic list %s not found; using the normal topic sources", p)
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        generated = datetime.fromisoformat(str(data.get("generated") or "").replace("Z", "+00:00"))
    except (OSError, ValueError, AttributeError) as e:
        log.warning("Topic list %s is unreadable (%s); using the normal topic sources", p, e)
        return None
    if generated.tzinfo is None:
        generated = generated.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - generated).days
    if age > settings.topic_list_max_age_days:
        log.warning("Topic list %s is stale (%d days old, max %d); using the normal topic sources",
                    p, age, settings.topic_list_max_age_days)
        return None
    stamp = generated.date().isoformat()
    for e in data.get("places") or []:
        if not isinstance(e, dict):
            continue
        place, region, country = (str(e.get(k) or "").strip() for k in ("place", "region", "country"))
        if not place:
            continue
        key = f"list:{stamp}:{place}|{country}".lower()
        lat, lon = e.get("lat"), e.get("lon")
        if history.topic_used(key) or history.place_recently_made(
                wiki_page=str(e.get("wikipedia_title") or ""), lat=lat if isinstance(lat, (int, float)) else None,
                lon=lon if isinstance(lon, (int, float)) else None, place=place, country=country):
            continue
        too_soon = history.country_quota_reason(country, settings.place_country_gap_days,
                                                settings.place_country_week_max)
        if too_soon and settings.relax_pacing:
            # The launcher's last resort (nothing on the list is usable and the fallbacks failed): a repeat
            # country is better than no video. The 90-day rule above is NOT relaxed.
            log.warning("Topic list: pacing relaxed - #%s %s taken although %s", e.get("rank", "?"), place, too_soon)
        elif too_soon:              # not claimed: it stays on the list for a later run
            log.info("Topic list: #%s %s waits - %s", e.get("rank", "?"), place, too_soon)
            continue
        # Claimed (pending) now: a rule skip uses it up, an outage gives it back (Studio.make), and a run that
        # was killed leaves a pending claim that frees itself after CLAIM_STALE_HOURS.
        history.claim_topic(key)
        subject = list_subject(place, region, country)
        log.info("Topic list: #%s %s", e.get("rank", "?"), subject)
        return Topic(subject, "list", key=key, wiki_title=str(e.get("wikipedia_title") or ""), place=place,
                     country=country, region=region, lat=lat if isinstance(lat, (int, float)) else None,
                     lon=lon if isinstance(lon, (int, float)) else None)
    log.info("Every place in topic list %s is used; using the normal topic sources", p)
    return None


def from_trends(settings: Settings, history: History) -> Topic | None:
    r = http().get("https://trends.google.com/trending/rss", params={"geo": settings.trends_geo}, timeout=20)
    raise_for_status(r, "Google Trends RSS")
    root = ET.fromstring(r.content)
    ns = {"ht": "https://trends.google.com/trending/rss"}
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        news = [((n.findtext("ht:news_item_title", namespaces=ns) or "") + " — " +
                 (n.findtext("ht:news_item_snippet", namespaces=ns) or "")).strip(" —")
                for n in item.findall("ht:news_item", ns)]
        blob = " ".join([title, *news])
        key = f"trend:{title}"
        if not title or history.topic_used(key) or SENSITIVE.search(blob):
            continue
        return Topic(title, "trending", key=key, context="\n".join(news[:3]))
    return None


def from_search(settings: Settings, history: History) -> Topic | None:
    from . import seo
    niches = list(settings.niches or ["interesting facts"])
    random.shuffle(niches)
    for niche in niches[:3]:
        qs = seo.question_topics(niche, lambda p: history.topic_used(f"search:{p}"), settings.language,
                                 settings.trends_geo)
        if qs:
            listed = "\n".join(f"- {q}" for q in qs)
            return Topic(niche, "search", key=f"search:{qs[0]}", keywords=qs,
                         context=f"Questions people really type into YouTube about {niche}:\n{listed}\n"
                                 "Answer the ONE that best fits the niche and makes the best Short (skip any that "
                                 "is about something else, such as a game or a show that shares a word). Put "
                                 "its exact words in the title.")
    return None


def from_wikipedia(settings: Settings, history: History) -> Topic | None:
    today = datetime.now()
    lang = settings.language.split("-")[0]
    url = f"https://{lang}.wikipedia.org/api/rest_v1/feed/onthisday/events/{today:%m}/{today:%d}"
    r = http().get(url, timeout=20)
    raise_for_status(r, "Wikipedia On This Day")
    events = r.json().get("events", [])
    random.shuffle(events)
    for ev in events:
        text, year = ev.get("text", ""), ev.get("year")
        key = f"wiki:{year}:{text[:80]}"
        if not text or history.topic_used(key) or SENSITIVE.search(text):
            continue
        pages = ev.get("pages") or []
        extract = next((p.get("extract", "") for p in pages if p.get("extract")), "")
        return Topic(f"On this day in {year}: {text}", "wikipedia", key=key, context=extract[:1500])
    return None


def from_reddit(settings: Settings, history: History) -> Topic | None:
    # The JSON API now rejects anonymous clients; the public Atom feed still works.
    r = http().get("https://www.reddit.com/r/todayilearned/top/.rss", params={"t": "day"}, timeout=20)
    raise_for_status(r, "Reddit TIL")
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for entry in ET.fromstring(r.content).findall("a:entry", ns):
        raw = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
        title = re.sub(r"^TIL\s*(that\s*)?", "", raw, flags=re.I).strip(" :-")
        key = f"reddit:{entry.findtext('a:id', default=raw, namespaces=ns)}"
        if not title or history.topic_used(key) or SENSITIVE.search(title):
            continue
        return Topic(title, "reddit", key=key, context=raw)
    return None


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def from_rss(settings: Settings, history: History) -> Topic | None:
    feeds = list(settings.rss_feeds)
    random.shuffle(feeds)
    for url in feeds:
        try:
            r = http().get(url, timeout=20)
            raise_for_status(r, f"RSS {url[:60]}")
            root = ET.fromstring(r.content)
        except Exception as e:
            log.warning("RSS feed %s failed: %s", url, e)
            continue
        atom = "{http://www.w3.org/2005/Atom}"
        entries = list(root.iter("item")) or list(root.iter(f"{atom}entry"))
        for e in entries:
            title = _strip_html(e.findtext("title") or e.findtext(f"{atom}title") or "")
            summary = _strip_html(e.findtext("description") or e.findtext(f"{atom}summary")
                                  or e.findtext(f"{atom}content") or "")
            link = (e.findtext("link") or "").strip()
            if not link:
                el = e.find(f"{atom}link")
                link = el.get("href", "") if el is not None else ""
            key = f"rss:{link or title}"
            if not title or history.topic_used(key) or SENSITIVE.search(f"{title} {summary}"):
                continue
            return Topic(title, "rss", key=key, context=summary[:2500])
    return None


class _TextExtractor(HTMLParser):
    """Readable text from an article page: headings, paragraphs and list items, minus navigation."""

    SKIP = {"script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg", "button"}
    KEEP = {"p", "h1", "h2", "h3", "li", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self.meta_title = ""
        self._skip = 0
        self._keep = 0
        self._in_title = False
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.KEEP:
            self._keep += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "meta":
            a = dict(attrs)
            if a.get("property") == "og:title" and a.get("content"):
                self.meta_title = a["content"]

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.KEEP and self._keep:
            self._keep -= 1
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._buf = []
            if len(text) > 30 or tag.startswith("h"):
                self.parts.append(text)
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif self._keep and not self._skip:
            self._buf.append(data)


def extract_article(page: str) -> tuple[str, str]:
    """(title, text) from an HTML page."""
    p = _TextExtractor()
    p.feed(page)
    title = (p.meta_title or p.title).strip()
    title = re.split(r"\s+[|–—-]\s+", title)[0].strip() if title else ""
    return title, "\n".join(dict.fromkeys(t for t in p.parts if t))


_REDDIT_POST = re.compile(r"^https?://(?:www\.|old\.|new\.)?reddit\.com/r/\w+/comments/\w+", re.I)


def from_reddit_post(url: str) -> Topic:
    """A Reddit post as the source. Reddit refuses anonymous JSON and renders pages with JavaScript, but every
    post has an Atom feed whose first entry is the post itself. The topic asks for the Reddit story format."""
    m = _REDDIT_POST.match(url)
    if not m:
        raise ValueError(f"not a Reddit post link: {url}")
    r = http().get(m.group(0) + "/.rss", timeout=30)
    if r.status_code == 429:
        raise RuntimeError("Reddit is rate-limiting anonymous requests right now. Try again in a few minutes, "
                           "or save the post's text to a file and use --from-file.")
    raise_for_status(r, "fetch the Reddit post")
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = ET.fromstring(r.content).find("a:entry", ns)
    if entry is None:
        raise ValueError(f"{url}: Reddit returned no post")
    title = _strip_html(entry.findtext("a:title", default="", namespaces=ns))
    body = _strip_html(entry.findtext("a:content", default="", namespaces=ns))
    body = re.sub(r"\s*submitted by\s+/u/\S+.*$", "", body, flags=re.I | re.S).strip()
    if not title:
        raise ValueError(f"{url}: couldn't read that Reddit post")
    return Topic(title, "url", key=f"url:{m.group(0)}", context=f"{title}\n\n{body}"[:6000], style="reddit")


def from_url(url: str) -> Topic:
    """Turn a web page (article, blog post, docs page, Wikipedia, a Reddit post) into a topic with the page
    as context."""
    if not re.match(r"^https?://", url):
        raise ValueError(f"not a web address: {url}")
    if _REDDIT_POST.match(url):
        return from_reddit_post(url)
    r = http().get(url, timeout=30, headers={"Accept": "text/html,application/xhtml+xml"})
    raise_for_status(r, f"fetch {url[:60]}")
    title, text = extract_article(r.text)
    if len(text) < 200:
        raise ValueError(f"{url}: couldn't find readable article text on that page")
    return Topic(title or url, "url", key=f"url:{url}", context=text[:6000])


def from_document(path: str | Path) -> Topic:
    """A local .txt / .md file (notes, a blog draft, a transcript) as the source of a video."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix.lower() in (".html", ".htm"):
        title, text = extract_article(text)
    else:
        first = next((ln.strip("# ").strip() for ln in text.splitlines() if ln.strip()), "")
        title = first[:90]
    if len(text.strip()) < 40:
        raise ValueError(f"{p}: not enough text to make a video from")
    return Topic(title or p.stem, "document", key=f"doc:{p.name}", context=text[:6000])


def pick_topic(settings: Settings, history: History, explicit: str | None = None,
               source: str | None = None) -> Topic:
    if explicit:
        return Topic(explicit, "manual")
    if settings.offline:
        return Topic("octopus superpowers", "manual")
    if source in (None, "queue"):
        idea = history.claim_idea()
        if idea:
            angle = (idea.get("notes") or "").strip()
            subject = f'{idea["subject"]} (angle: {angle})' if angle else idea["subject"]
            return Topic(subject, "idea", key=f'idea:{idea["id"]}', style=idea.get("style") or "",
                         idea_id=idea["id"])
        if source == "queue":
            log.info("The idea queue is empty; using a niche topic")
            return from_niche(settings)
    if source is None:
        try:
            listed = from_list(settings, history)   # a ranked topic list, when configured, comes next
        except Exception as e:
            log.warning("Topic list failed (%s); using the normal topic sources", e)
            listed = None
        if listed:
            return listed
    choices = [(source, 1.0)] if source else _weighted_sources(settings)
    names, weights = zip(*choices)
    name = random.choices(names, weights=weights, k=1)[0] if sum(weights) > 0 else "niche"
    fetch = {"file": from_file, "list": from_list, "trending": from_trends, "wikipedia": from_wikipedia, "reddit": from_reddit,
             "rss": from_rss, "search": from_search}
    if name in fetch:
        try:
            topic = fetch[name](settings, history)
            if topic:
                return topic
            log.info("Topic source '%s' had nothing new; falling back to a niche topic", name)
        except Exception as e:
            log.warning("Topic source '%s' failed (%s); falling back to a niche topic", name, e)
    elif name != "niche":
        log.warning("Unknown topic source '%s'; using niche", name)
    return from_niche(settings)
