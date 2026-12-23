"""The production line: topic -> script -> review -> voice -> footage -> captions -> render -> upload.

``Studio.draft`` stops after the script (so it can be read and edited first); ``Studio.make`` runs the
whole line, optionally followed by translated copies that reuse the same footage."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import shutil
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import requests

from . import ambience, analytics, crosspost, depth, ffmpeg, notify, seo, sfx, topics, tts, youtube
from .config import Settings
# Place de-duplication lives in history.py (no heavy imports) so other tools can apply the same rule.
from .history import PLACE_REUSE_DAYS, History, now_iso, place_recently_used  # noqa: F401 (re-exported)
from .llm import LLM, LLMConfigError, LLMError
from . import factcheck, geo, safety
from .media import MediaItem, NeuronBudget, SkipTopic, Visuals, background_item, event_scene, resolve_place
from .overlays import EMOJI_CREDIT, ChatMessage, build_overlays
from .render import pick_cover, render_problems, render_video, split_sizes
from .script import (
    HISTORY_RANGE,
    STORY_VOICE_WPS,
    AUTO_STYLES,
    CARD_STYLES,
    DEFAULT_CAST,
    LANGUAGES,
    MULTI_SPEAKER,
    STORY_STYLES,
    STYLES,
    CLOSING_MAX_SECONDS,
    Script,
    add_closing,
    strip_closing,
    place_first,
    YEAR_RE,
    ensure_concrete_hook,
    ensure_one_event,
    fit_story_length,
    load_script,
    heal_headline,
    recent_violence_reason,
    split_scenes,
    word_count,
    localize_metadata,
    review_script,
    translate_script,
    write_script,
    detached_reason,
    name_tokens,
    names_reason,
)
from .timing import SceneTiming, caption_chunks, scene_timeline, split_shots, srt, tokenize
from .topics import Topic, pick_topic
from .utils import Cancelled, PermanentError, check_cancel, redact, run_with_timeout, slugify, truncate_words

log = logging.getLogger("purffle")

END_PAD = 0.6          # seconds of breathing room after the last word
AI_SOURCES = {"openai-images", "ai", "dalle", "gpt-image", "pollinations", "cloudflare", "gemini", "nano-banana"}
REUSABLE_SOURCES = {"generated", "local", "background"} | AI_SOURCES
# Added to the description (and the YouTube synthetic-content disclosure is set) whenever a video uses AI images.
AI_DISCLOSURE = "Some scenes are AI illustrations."

# Rough share of the work done when each stage starts (for progress bars before any timing is learned).
STAGES = {"topic": 2, "script": 8, "review": 20, "voice": 32, "footage": 45, "captions": 62, "render": 72,
          "check": 92, "upload": 95, "translate": 97, "done": 100}
ORDER = list(STAGES)
# Seconds each stage takes for a 40-second video until this machine's own timings are known.
DEFAULT_SECONDS = {"topic": 1.0, "script": 15.0, "review": 25.0, "voice": 6.0, "footage": 12.0, "captions": 3.0,
                   "render": 20.0, "check": 1.0, "upload": 30.0, "translate": 70.0}

ProgressFn = Callable[[str, int, str], None]


class StageClock:
    """How long each stage takes on this machine: a moving average per stage, scaled to the video's length
    and kept in the history database, so progress bars and ETAs follow real time instead of a fixed table."""

    KEY = "stage_seconds"

    def __init__(self, history: History, target_seconds: int):
        self.history = history
        self.scale = max(0.25, target_seconds / 40)
        try:
            self.avg: dict[str, float] = json.loads(history.get_meta(self.KEY) or "{}")
        except ValueError:
            self.avg = {}

    @property
    def learned(self) -> bool:
        return {"voice", "render"} <= set(self.avg)

    def expected(self, stage: str) -> float:
        if stage == "done":
            return 0.0
        return self.avg.get(stage, DEFAULT_SECONDS.get(stage, 2.0)) * self.scale

    def record(self, stage: str, seconds: float) -> None:
        if stage not in DEFAULT_SECONDS or seconds <= 0:
            return
        raw = seconds / self.scale
        self.avg[stage] = round(raw if stage not in self.avg else 0.7 * self.avg[stage] + 0.3 * raw, 2)
        try:
            self.history.set_meta(self.KEY, json.dumps(self.avg, sort_keys=True))
        except Exception:  # timing statistics are a nicety
            log.debug("could not save stage timings", exc_info=True)


@dataclass
class Result:
    ok: bool
    title: str = ""
    folder: Path | None = None
    video: Path | None = None
    status: str = ""
    youtube_id: str | None = None
    publish_at: str | None = None
    seconds: float = 0.0
    error: str = ""
    record_id: int | None = None
    score: int | None = None
    language: str = ""
    variants: list[Result] = field(default_factory=list)
    reason: str = ""          # clips: why the AI picked this moment
    posts: dict = field(default_factory=dict)  # platform -> {status, url, id, error} beyond YouTube


def quota_day_start() -> str:
    """YouTube's daily quota resets at midnight Pacific time."""
    from zoneinfo import ZoneInfo
    pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    start = pt.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.astimezone(timezone.utc).isoformat(timespec="seconds")


def seconds_until_quota_reset() -> float:
    from zoneinfo import ZoneInfo
    pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    nxt = (pt.replace(hour=0, minute=0, second=0, microsecond=0)).timestamp() + 86400
    return max(60.0, nxt - pt.timestamp() + 120)


def _future(iso: str | None) -> datetime | None:
    """A stored publish time that is still ahead, so a retry posts the other networks at the same slot."""
    if not iso:
        return None
    try:
        t = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return t if t > datetime.now(timezone.utc) else None


VOICE_ATTEMPTS = 3           # tries of a network voice (edge-tts) per voice-over...
VOICE_ATTEMPT_SECONDS = 60   # ...each bounded by this...
VOICE_RETRY_WAIT = 20        # ...and this far apart, before the local fallback voice is used


def failure_kind(e: BaseException) -> str:
    """Why a run ended without a video, for the place it was making:
    "rule"      - the place broke a rule (safety, sensitive region, modern attraction, duplicate, recent
                  violence, length gate, unsupported claims): it stays used;
    "transient" - something needed was down (every LLM, every voice, vision, the fact checker, the network):
                  the place is given back for a later run;
    "error"     - anything else (a bug): the place stays used, so one broken place cannot stall the list;
    "headline"  - only the title/hook could not be supported (the narration was): the place is given back,
                  since a later run writes a new headline for it;
    "short"     - the story is too short for 45-60 s even after one rewrite: given back ONCE per place (a new
                  script may be longer); the second short skip of the same place uses it up;
    "photos"    - no vision-verified photo was left for a scene: given back ONCE per place too (a new script
                  asks for other scenes)."""
    if headline_only(e):
        return "headline"
    if isinstance(e, SkipTopic) and getattr(e, "short", False):
        return "short"
    if isinstance(e, SkipTopic) and getattr(e, "photos", False):
        return "photos"
    if isinstance(e, (SkipTopic, safety.UnsafeTopic)):
        return "transient" if getattr(e, "transient", False) else "rule"
    if isinstance(e, factcheck.NothingSupported):
        return "rule"
    seen: set[int] = set()
    x: BaseException | None = e
    while x is not None and id(x) not in seen:          # the error itself, or what caused it
        seen.add(id(x))
        if (getattr(x, "transient", False)
                or isinstance(x, (tts.VoiceUnavailable, factcheck.FactCheckUnavailable, ConnectionError,
                                  TimeoutError, socket.timeout, socket.gaierror,
                                  requests.ConnectionError, requests.Timeout))
                or (isinstance(x, LLMError) and not isinstance(x, LLMConfigError))):
            return "transient"
        x = x.__cause__ or x.__context__
    return "error"


# Skips that give a listed place back ONCE (a new script may succeed); the meta key that counts it.
GIVE_BACK_ONCE = {"short": "short_skip", "photos": "photo_skip"}


def headline_only(e: BaseException) -> bool:
    """True when a run ended only because its title/hook could not be supported (factcheck.NothingSupported
    with ``headline``), directly or as the cause of a SkipTopic."""
    for x in (e, getattr(e, "__cause__", None)):
        if isinstance(x, factcheck.NothingSupported) and getattr(x, "headline", False):
            return True
    return False


MAX_IMAGE_SECONDS = 8.0      # no picture of a story stays on screen longer than this
MIN_STORY_SCENES = 6         # ... and a story has at least this many pictures
# The modern era is shown with real photos, never AI: scholars, museums, cities, "today", any year from 1900
# (Mogao: "Scholars dispersed the collection to Beijing, London, Paris" became an AI skyline).
_MODERN_RE = re.compile(
    r"\b(?:19\d\d|20\d\d)s?\b|\b(today'?s?|nowadays|currently|modern|scholars?|researchers?|"
    r"archaeologists?|historians?|scientists?|experts?|visitors?|tourists?|museums?|unesco|world heritage|"
    r"academy|institutes?|programmes?|programs?|universit(?:y|ies)|conservation|exhibitions?|photograph\w*|"
    r"london|paris|berlin|beijing|new york|tokyo|delhi|st\.? petersburg|skylines?)\b", re.I)


def modern_scene(narration: str) -> bool:
    """True when a scene tells the modern era (1900 on, today, scholars, museums, modern cities): it is shown
    with a real photo, never an AI illustration."""
    return bool(_MODERN_RE.search(narration or ""))


_NOT_A_NAME = {"The", "This", "That", "These", "Those", "Today", "In", "On", "At", "By", "For", "From", "With",
               "When", "Which", "What", "Who", "Why", "How", "Its", "His", "Her", "Their", "Behind", "After", "Before",
               "Inside", "Later", "Then", "Now", "Some", "Many", "One", "Two", "And", "But", "Would", "Could"}


def modern_scenes(texts: list[str], place: str = "") -> list[bool]:
    """modern_scene() for each scene, and also every scene that names a person a modern scene names: "Aurel
    Stein ... negotiated access in 1907" makes the next line "Stein removed manuscripts" modern too, so it is
    a real photo, not an AI scene of 1907. Words of the place's own name never carry it over."""
    modern = [modern_scene(t) for t in texts]
    skip = set(re.findall(r"[A-Z][a-z]+", place or "")) | _NOT_A_NAME
    names = {w for t, m in zip(texts, modern) if m for w in re.findall(r"\b[A-Z][a-z]{2,}\b", t) if w not in skip}
    if names:
        modern = [m or any(re.search(rf"\b{re.escape(n)}\b", t) for n in names) for t, m in zip(texts, modern)]
    return modern


def plan_ai_scenes(historical: list[bool]) -> list[bool]:
    """Which scenes get an AI illustration vs a real photo. The first and last scene are always real photos,
    at most 5 scenes are AI, and at least ~40% of scenes are real. Extra AI scenes become real photos, dropped
    from the end inward so the earliest story beats keep their illustration."""
    hist = list(historical)
    n = len(hist)
    if n:
        hist[0] = hist[-1] = False
    allowed = min(5, n - (2 * n + 4) // 5)   # (2n+4)//5 == ceil(0.4 n): the real-photo floor
    for i in range(n - 1, -1, -1):
        if sum(hist) <= allowed:
            break
        hist[i] = False
    return hist


def ai_scene_flags(scenes, modern: list[bool], style: str) -> list[bool]:
    """Which scenes are AI illustrations: a past scene (the writer's ``historical`` flag) or an EVENT scene (a
    siege, a battle, a shortage, an arrival: no photo shows it) that is not modern (before 1900), in the
    "history" format only, within plan_ai_scenes' caps. When the AI budget runs out the scene falls back to a
    real photo, checked against the place itself (media.visible_subject)."""
    return plan_ai_scenes([(bool(sc.historical) or event_scene(sc.search_query)) and style == "history" and not m
                           for sc, m in zip(scenes, modern)])


def closing_for(s: Settings, script: Script) -> str:
    """The fixed closing line for this video: English place/history stories only (translated copies reuse the
    footage and their own voice), "" when turned off."""
    if script.style not in STORY_STYLES or not s.vertical or s.language.split("-")[0] != "en":
        return ""
    return s.closing_line


def closing_seconds(speech, line: str) -> float:
    """How long the closing line is spoken: from its first word to its last, by the measured word times."""
    n = len(line.split()) if line else 0
    words = getattr(speech, "words", None) or []
    if not n or len(words) < n:
        return 0.0
    return round(words[-1].end - words[-n].start, 2)


TITLE_MAX = 68           # a place Short's whole title: a headline of up to 60 characters + " #shorts"
# Generic trailing words dropped from a place name for the title ("Gunung Mulu National Park" -> "GUNUNG MULU").
_LABEL_DROP = {"national", "park", "parks", "wildlife", "nature", "reserve", "sanctuary", "protected", "area",
               "scenic", "district", "county", "province", "prefecture", "region", "complex", "site",
               "archaeological", "cultural", "landscape"}


def place_label(place: str) -> str:
    """The place's name for the front of a title: its first one or two words, in capitals."""
    words = re.split(r"[,(]", place or "")[0].split()
    while len(words) > 2 and words[-1].lower() in _LABEL_DROP:
        words.pop()
    return " ".join(words[:2]).upper()


def place_title(text: str, place: str, fallback: str = "", alternates=()) -> str:
    """'How did one of history's richest cities vanish in months? #shorts' - the curiosity headline itself.
    Week 2: the old 'HAMPI: <fact>' label format read as a dry date statement and lost views, so no label is
    put in front any more (a 'PLACE: ' the writer added anyway is taken off; the name may stay where it reads
    naturally). A year that got through is never published: the on-screen hook stands in, or the year is cut.
    A headline too long to fit gives way to the next claim-checked candidates (``alternates``, best first) - each
    tried on its own, then with " | Place" - and only then to ``fallback`` (the short hook), rather than being cut
    mid-sentence (Dec 12: a 66-character headline gave way to "Mixed Russian-Uzbek interiors")."""
    budget = TITLE_MAX - len(" #shorts")

    def clean(h: str) -> str:
        h = (h or "").strip().strip("\"'")
        h = re.sub(r"^\s*[A-Z][A-Z0-9'’ .&-]{2,}:\s*", "", h)                  # a 'PLACE: ' label
        return h[:1].upper() + h[1:]

    hook, alt = clean(text), clean(fallback)
    alts = [clean(a) for a in alternates or () if a]
    # Week 4: "Mosque survived centuries? #shorts" and "Mosque's minaret after pilgrimage #shorts" went out with no
    # place name. The claim-checked title had a year in it ("10th-century", "17th-Century"), and this function then
    # swapped in the short on-screen hook - which names nothing - or cut the title to fit. The headline is now
    # chosen from ordered candidates, and the first that stands alone AND names the place (or a person) wins;
    # if none does, the best one gets the place put on the end.
    stripped = strip_years(hook) if YEAR_RE.search(hook) else hook
    claimed = [c for c in dict.fromkeys([stripped, hook if not YEAR_RE.search(hook) else ""]
                                        + [strip_years(a) if YEAR_RE.search(a) else a for a in alts]) if c]
    candidates = [c for c in dict.fromkeys(claimed + ([alt] if alt else [])) if c]
    candidates = [c for c in candidates if not YEAR_RE.search(c)] or [stripped]
    claimed = [c for c in claimed if c in candidates] or candidates[:1]
    names = name_tokens(place)
    name = re.split(r"[,(]", place or "")[0].strip()

    def fits(c: str) -> str:
        return c if len(c) <= budget else ""

    for c in claimed:                                              # the claim-checked headlines first: the one that
        c = fits(c)                                                # opens with the place (week 6) wins ...
        if c and not detached_reason(c) and not names_reason(c, names) and place_first(c, names):
            return f"{c} #shorts"
    for c in claimed:
        c = fits(c)
        if c and not detached_reason(c) and not names_reason(c, names):
            return f"{c} #shorts"
    if alts and name:                                              # ... then each with the place put beside it ...
        for c in claimed:
            if c and not detached_reason(c) and len(c) + 3 + len(name) <= budget and names_reason(c, names):
                return f"{c} | {name} #shorts"
    for c in candidates:                                           # ... and only then the short hook
        c = fits(c)
        if c and not detached_reason(c) and not names_reason(c, names):
            return f"{c} #shorts"
    base = next((c for c in candidates if not detached_reason(c) and len(c) <= budget),
                next((c for c in candidates if not detached_reason(c)), candidates[0]))
    if name and names_reason(base, names):
        whole = next((c for c in candidates if not detached_reason(c) and len(c) + 3 + len(name) <= budget), "")
        if whole:                                                    # a headline that fits whole beside the place
            return f"{whole} | {name} #shorts"
        # nothing fits beside the name: a headline that fits on its own is never cut up to make room for it ...
        room = budget - len(" | ") - len(name)
        if len(base) > budget and room >= 12:                        # ... but one that must be cut anyway keeps the place
            return f"{truncate_words(base, room)} | {name} #shorts"
    base = truncate_words(base, budget) if budget >= 10 else ""
    return f"{base} #shorts" if base else f"{place_label(place).title()} #shorts"


def strip_years(text: str) -> str:
    """``text`` without its years ('Church survived 1863 quake' -> 'Church survived quake')."""
    t = re.sub(r"\s*\b(?:in|from|since|by|of|around)\s+(?=" + YEAR_RE.pattern + ")", " ", text, flags=re.I)
    t = YEAR_RE.sub("", t)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([?.!,;:])", r"\1", t)).strip(" ,;:-")


def _hashtag(text: str) -> str:
    """'Sri Lanka' -> '#SriLanka', 'Shirakawa-go' -> '#ShirakawaGo'."""
    return "#" + "".join(w[:1].upper() + w[1:] for w in re.findall(r"[^\W_]+", text or ""))


def place_description(summary: str, place: str, country: str, tags: list[str], extra: list[str]) -> str:
    """A place Short's description: one sentence naming the place and its country, then 3-5 keywords, then
    #shorts #<Place> #<Country> #travel, then the credits/source blocks (which the image licenses require).
    Hashtags are fixed here rather than taken from the writer, so nothing like #viralshorts gets in."""
    name = re.split(r"[,(]", place or "")[0].strip()
    first = re.split(r"(?<=[.!?])\s+", (summary or "").strip(), maxsplit=1)[0].strip()
    if not first:
        first = f"The story of {name}, {country}." if country else f"The story of {name}."
    elif name and name.lower() not in first.lower():
        first = f"{name}{', ' + country if country else ''}: {first}"
    elif country and country.lower() not in first.lower():
        first = f"{first.rstrip('.!?')}, in {country}."
    keywords: list[str] = []
    for k in list(tags or []) + [name, f"{name} {country}".strip(), f"{country} travel".strip()]:
        k = str(k).strip()
        if k and not k.startswith("#") and not re.search(r"(?i)shorts|viral|^short$", k) \
                and k.lower() not in (x.lower() for x in keywords):
            keywords.append(k)
    hashtags = list(dict.fromkeys(h for h in ("#shorts", _hashtag(name), _hashtag(country), "#travel")
                                  if len(h) > 1))
    parts = [first, "Keywords: " + ", ".join(keywords[:5]), " ".join(hashtags)] + list(extra or [])
    return "\n\n".join(p for p in parts if p)


def final_title(script: Script, settings: Settings | None = None, text: str | None = None,
                place: str = "") -> str:
    t = script.title if text is None else text
    if settings is not None and not settings.vertical:
        return truncate_words(t, 100)  # a 16:9 video is not a Short
    if place:
        return place_title(t, place, fallback=script.hook_text.title() if script.hook_text.isupper()
                           else script.hook_text, alternates=script.title_alternates if text is None else ())
    # Keep the base title under 60 even after a fact-check rewrite (which runs after the writer's own cap),
    # before the " #shorts" tag is appended.
    t = truncate_words(t, 60)
    return f"{t} #shorts" if len(t) + 8 <= 100 else truncate_words(t, 100)


class WrongArticle(SkipTopic):
    """The listed place's Wikipedia article is about somewhere else (Fort San Diego -> San Diego, California)."""


def grounding_article(pick: Topic, lang: str = "en") -> tuple[str, str]:
    """(text, url) of the Wikipedia article a story is grounded in. A listed place names its exact article,
    which is looked up by that title, never searched for (a search once turned "Ban Rak Thai" into a political
    party's article); if it is missing the topic is skipped rather than grounded in a guess. The article's
    canonical title and coordinates are kept on ``pick``. Other topics use the best search match.

    The writer is given WRITER_SOURCE_CHARS of the article (returned: factcheck.story_source); more of it is kept on
    ``pick.source_full`` for the claim check, so a true statement from a later section is not thrown out."""
    if not pick.wiki_title:
        text, url = topics.article(pick.subject, lang, max_chars=factcheck.SOURCE_FETCH_CHARS)
    else:
        try:
            page = topics.article_page(pick.wiki_title, lang, max_chars=factcheck.SOURCE_FETCH_CHARS, strict=True)
        except Exception as e:
            raise SkipTopic(f"Wikipedia could not be reached for {pick.wiki_title!r} ({redact(e)})",
                            transient=True) from e
        if not page:
            raise SkipTopic(f"Wikipedia article {pick.wiki_title!r} for this listed place not found")
        wrong = geo.wrong_article_reason(pick.place or (pick.subject or "").split(",")[0], pick.country,
                                         page["title"], page["lat"], page["lon"])
        if wrong:
            raise WrongArticle(f"wrong article: {wrong}")
        pick.wiki_title = page["title"]
        if pick.lat is None and page["lat"] is not None:
            pick.lat, pick.lon = page["lat"], page["lon"]
        text, url = page["text"], page["url"]
    pick.source_full = text
    # The writer reads the opening and the stretch of the article that carries a human thread (who found,
    # built or lost it) - not just the first 5,000 characters, where Mogao's monk never appears.
    return factcheck.story_source(text, WRITER_SOURCE_CHARS), url


SHORT_MARGIN = 3.0                  # the estimate is words/pace: skip before the voice only if it is under 45 - 3 s
WRITER_SOURCE_CHARS = 5000          # how much of the article the script writer reads


EXPLICIT_SOURCES = ("manual", "script", "clip", "url", "document")   # the user chose the topic: never blocked


def resolved_place_reason(pick: Topic, place: str, country: str, lang: str = "en") -> str:
    """Why the place a script resolved to is a modern attraction (a zoo, resort, mall, a glass bridge ... or
    opened after 1950), or "". The topic name and article are vetted when the topic is picked, but the script
    can wander to something else (a listed park's story may centre on a specific bridge or lodge), so the place
    it resolved to gets the same rules: by its name, and - when its own Wikipedia article can be found and is
    about that place - by what the article says. A place the user asked for explicitly is never blocked."""
    if pick.source in EXPLICIT_SOURCES or not place:
        return ""
    name = ", ".join(x for x in (place, country) if x)
    reason = topics.modern_attraction_reason(name, "")
    if reason or place_recently_used(place, country, [pick.place or pick.subject]):
        return reason                      # by name; or it is the topic's own place, whose article was vetted
    text, url = topics.article(name, lang)
    title = topics.wiki_page_title(url)
    if text and title and place_recently_used(place, country, [title]):     # the article really is this place
        reason = topics.modern_attraction_reason(name, text[:5000])
    return reason


def image_credits_block(creds: list[dict]) -> str:
    """Attribution block for Wikimedia images, as CC-BY / CC-BY-SA require (author + license + links)."""
    seen: set[str] = set()
    lines: list[str] = []
    for c in creds or []:
        key = c.get("page_url") or c.get("title") or ""
        if not key or key in seen:
            continue
        seen.add(key)
        who, lic = c.get("author") or "Unknown author", c.get("license") or ""
        tail = " ".join(x for x in (c.get("page_url", ""), c.get("license_url", "")) if x)
        lines.append(f"- {c.get('title') or 'Image'} - {who} ({lic}) {tail}".strip())
    if not lines:
        return ""
    return "Image credits (Wikimedia Commons, used under their licenses):\n" + "\n".join(lines)


def final_description(script: Script, credits: set[str], settings: Settings, text: str | None = None,
                      extra: list[str] | None = None, place: str = "", country: str = "") -> str:
    body = (script.description if text is None else text).strip()
    if place and settings.vertical:
        footage = ["Footage: " + ", ".join(sorted(credits))] if settings.credit_footage and credits else []
        return place_description(body, place, country, script.tags, footage + list(extra or []))
    parts = [body] if body else []
    tags = script.hashtags if settings.vertical else [h for h in script.hashtags if h.lower() != "#shorts"]
    parts.append(" ".join(tags))
    if settings.credit_footage and credits:
        parts.append("Footage: " + ", ".join(sorted(credits)))
    parts.extend(extra or [])
    return "\n\n".join(p for p in parts if p)


def _unique_folder(root: Path, name: str) -> Path:
    folder = root / name
    n = 2
    while folder.exists():
        folder = root / f"{name}-{n}"
        n += 1
    return folder


def _media_for(shots, media_map: dict[tuple[int, int], MediaItem]) -> list[MediaItem]:
    """Reuse the original video's footage for a translated copy. Its scenes may merge or split into shots
    differently, so each shot takes the closest (scene, shot) of the original."""
    keys = sorted(media_map)
    out = []
    for st in shots:
        same = [k for k in keys if k[0] == st.index]
        if same:
            k = max([k for k in same if k[1] <= st.part], default=same[0])
        else:
            k = max([k for k in keys if k[0] <= st.index], default=keys[0])
        out.append(media_map[k])
    return out


class Studio:
    def __init__(self, settings: Settings, progress: ProgressFn | None = None):
        self.s = settings
        self.history = History(settings.data_path / "history.db")
        self._llm: LLM | None = None
        self.progress = progress
        self._stats_synced = 0.0
        self.clock = StageClock(self.history, settings.target_seconds)
        self._learn = False            # only whole videos teach the clock (clips use the stages differently)
        self._quiet = False            # translated copies run as one "translate" stage
        self._plan: list[str] = []     # the stages this job will go through
        self._stage, self._stage_t0, self._frac, self._msg = "", 0.0, 0.0, ""
        self._t_start, self._pct = 0.0, 0

    # ------------------------------------------------------------------ progress, ETA, cancel
    def _begin(self, plan: list[str]) -> None:
        self._plan, self._learn = plan, True
        self._stage, self._t_start, self._pct = "", time.time(), 0

    def _step(self, stage: str, message: str = "") -> None:
        check_cancel()
        if self._quiet:
            return
        now = time.time()
        if self._stage and self._stage != stage and self._stage != "done":
            log.info("Stage '%s' took %.0fs", self._stage, now - self._stage_t0)   # for the run's timing report
        # Demo runs write instantly, so they must not teach the clock how long the AI stages take.
        writing = self._stage in ("topic", "script", "review", "translate")
        if self._learn and self._stage and self._stage != stage and not (self.s.offline and writing):
            self.clock.record(self._stage, now - self._stage_t0)
        self._stage, self._stage_t0, self._frac, self._msg = stage, now, 0.0, message
        self._report()
        if stage == "done":  # the job is over: the next draft or make starts its own plan
            self._learn, self._plan = False, []

    def _sub(self, frac: float, message: str = "") -> None:
        """Progress inside the current stage (0..1), e.g. render frames written."""
        if self._quiet:
            return
        self._frac = max(self._frac, min(1.0, frac))
        if message:
            self._msg = message
        self._report()

    def eta(self) -> float | None:
        """Seconds until the job is done, from this machine's stage timings, or None when unknown."""
        if not self._stage or self._stage == "done" or not self._plan:
            return None
        cur = self._stage
        spent = time.time() - self._stage_t0
        exp = self.clock.expected(cur)
        left = exp * (1 - self._frac) if self._frac > 0.02 else max(0.15 * exp, exp - spent)
        after = self._plan[self._plan.index(cur) + 1:] if cur in self._plan else []
        return round(left + sum(self.clock.expected(st) for st in after), 1)

    def _report(self) -> None:
        stage = self._stage
        if stage == "done":
            pct = 100
        elif self.clock.learned and self._plan and (eta := self.eta()) is not None:
            spent = time.time() - self._t_start
            pct = int(99 * spent / max(0.1, spent + eta))
        else:
            nxt = next((STAGES[x] for x in ORDER[ORDER.index(stage) + 1:]), 100) if stage in STAGES else 0
            pct = int(STAGES.get(stage, 0) + self._frac * (nxt - STAGES.get(stage, 0)))
        self._pct = max(self._pct, pct)
        if self.progress:
            try:
                self.progress(stage, self._pct, self._msg)
            except Exception:  # a progress display must never break a video
                log.debug("progress callback failed", exc_info=True)

    @property
    def llm(self) -> LLM | None:
        if self.s.offline:
            return None
        if self._llm is None:
            self._llm = LLM(self.s)
            self._llm.neurons = getattr(self, "_budget", None)
            log.info("LLM: %s%s", self._llm.label,
                     f" (fallbacks: {', '.join(str(p) for p in self._llm.providers[1:])})"
                     if len(self._llm.providers) > 1 else "")
        return self._llm

    # ------------------------------------------------------------------ voice with fallbacks
    def _speak(self, script: Script, work: Path, s: Settings) -> tts.Speech:
        """The voice-over, from the first engine that works: TTS_ENGINE, then edge-tts, then TTS_FALLBACK (Kokoro,
        local). A network engine gets VOICE_ATTEMPTS tries of VOICE_ATTEMPT_SECONDS each, VOICE_RETRY_WAIT apart
        (an edge-tts outage once cost two list places in one evening). If nothing works: VoiceUnavailable, a
        transient failure - the run ends and the place is given back, rather than moving on to burn the next."""
        engines = [s.tts_engine]
        if s.tts_engine != "edge":
            engines.append("edge")
        engines += [e for e in s.tts_fallback if e in tts._ENGINE_FUNCS]
        if s.offline:
            engines += ["system", "silent"]
        engines = list(dict.fromkeys(engines))
        lines = [(sc.speaker, sc.narration) for sc in script.scenes] if (
            script.multi_speaker or script.style in MULTI_SPEAKER) else None
        last: Exception | None = None
        for eng in engines:
            cfg = s if eng == s.tts_engine else replace(s, tts_engine=eng, tts_voice="", tts_voice_b="")
            tries = VOICE_ATTEMPTS if eng in tts.NETWORK_ENGINES else 1

            def _once(cfg=cfg):
                if lines:
                    return tts.synthesize_lines(lines, work / "voice", cfg)
                return tts.synthesize(script.narration, work, cfg)
            for k in range(1, tries + 1):
                try:
                    speech = (run_with_timeout(_once, VOICE_ATTEMPT_SECONDS, f"{eng} voice-over")
                              if eng in tts.NETWORK_ENGINES else _once())
                except PermanentError as e:            # not installed / not usable here: no point retrying
                    last = e
                    log.warning("Voice engine '%s' unavailable: %s", eng, e)
                    break
                except Exception as e:  # noqa: BLE001
                    last = e
                    log.warning("Voice engine '%s' attempt %d/%d failed: %s", eng, k, tries, redact(e))
                    if k < tries:
                        time.sleep(VOICE_RETRY_WAIT)
                    continue
                note = "" if eng == engines[0] else f" - fallback, {', '.join(engines[:engines.index(eng)])} failed"
                log.info("Voice used: %s (%s)%s", eng, speech.voice, note)
                return speech
        raise tts.VoiceUnavailable(f"All voice engines failed: {last}")

    @staticmethod
    def _listed(pick: Topic) -> bool:
        return pick.source == "list" and bool(pick.country)

    def _advisory(self, pick: Topic, *, place: str = "", country: str = "",
                  coords: tuple[float, float] | None = None) -> safety.Verdict:
        """The travel-advisory verdict for this topic - before the script (no ``place``) or for the place the
        video resolved to. Fails CLOSED.

        A listed place is decided from the list's own country, region, name and coordinates, with no LLM (the
        same rule the Scout vetted it with, against today's feed). If the video resolved to a different country
        than the list says, it is skipped: the place is not the one that was vetted. Any other topic is located
        by the LLM; at the produce stage the resolved place must be in a known country, and its coordinates are
        checked against the warned areas as well as its names."""
        lat, lon = coords if coords else (None, None)
        if self._listed(pick):
            if country and not safety.same_country(country, pick.country):
                return safety.Verdict(True, f"the video resolved to {place}, {country}, but the list vetted "
                                            f"{pick.place or pick.subject} in {pick.country}")
            if lat is None and pick.lat is not None and pick.lon is not None:
                lat, lon = pick.lat, pick.lon
            names = " | ".join(x for x in (pick.place, pick.subject, place) if x)
            v = safety.verdict_for(safety.country_names(pick.country), pick.region, place=names, lat=lat, lon=lon)
            if not v.unsafe:
                log.info("Safety: listed place in %s%s - %s", pick.country,
                         f" ({pick.region})" if pick.region else "", f"Level {v.level}, ok" if v.level else "ok")
            return v
        if place:
            return safety.check(", ".join(x for x in (place, country) if x), self.llm, require_place=True,
                                lat=lat, lon=lon)
        return safety.check(pick.subject, self.llm)

    def _settle_claim(self, pick: Topic, e: BaseException) -> None:
        """After a run that made no video: a listed place skipped only because something it needed was down
        (failure_kind "transient"), or a cancelled run, gives its claim back so a later run takes it again;
        a run that failed only on its headline (failure_kind "headline") gives it back too; any other end uses
        the claim up for good."""
        if not pick.key:
            return
        kind = failure_kind(e)
        if kind in GIVE_BACK_ONCE and pick.source == "list":
            if not self.history.topic_used(pick.key):
                return                               # already given back by the first settle of this very skip
            meta = f"{GIVE_BACK_ONCE[kind]}:{pick.key}"
            if not self.history.get_meta(meta):
                self.history.set_meta(meta, "1")
                self.history.release_topic(pick.key)
                log.info("Topic list: %s released once - a second %s skip uses it up",
                         pick.place or pick.subject, kind)
            else:
                self.history.finish_topic(pick.key)
            return
        if isinstance(e, (Cancelled, KeyboardInterrupt)) or failure_kind(e) in ("transient", "headline"):
            if pick.source == "list" and self.history.topic_used(pick.key):
                self.history.release_topic(pick.key)
                log.info("Topic list: %s released - a later run will try it again", pick.place or pick.subject)
        else:
            self.history.finish_topic(pick.key)

    def _end_run(self, pick: Topic | None, e: BaseException) -> str:
        """Settle the topic's claim after a run that made no video, and say in ONE line what ended it."""
        kind = failure_kind(e)
        name = (pick.place or pick.subject) if pick is not None else "no topic"
        if pick is not None:
            self._settle_claim(pick, e)
        what = {"transient": "TRANSIENT failure (an outage, not the place) - the place is given back",
                "short": "SHORT skip (too short for 45-60 s) - given back once per place",
                "photos": "PHOTO skip (no vision-verified photo left) - given back once per place",
                "headline": "HEADLINE skip (only the title/hook was unsupported) - the place is given back",
                "rule": "RULE skip - the place stays used",
                "error": "ERROR - the place stays used"}[kind]
        log.warning("Run ended by a %s: %s (%s)", what, name, redact(e))
        return kind

    def _claim_check(self, script: Script, pick: Topic, *, kinds: tuple[str, ...] | None = None,
                     title_len: int = 60, known: dict | None = None) -> Script:
        """factcheck.verify_claims against the topic's article, fail CLOSED for the autopilot: if the checker
        can't be asked, or nothing supported is left, the topic is skipped. A topic the user chose by hand
        (EXPLICIT_SOURCES) goes on with a warning when the checker is down."""
        explicit = pick.source in EXPLICIT_SOURCES
        place_words = " ".join(x for x in (pick.subject, pick.place, pick.country, pick.wiki_title) if x)
        try:
            script, report = factcheck.verify_claims(
                self.llm, script, pick.source_full or pick.source_text, place_words=place_words,
                place_name=pick.place or pick.wiki_title or (pick.subject or "").split(",")[0],
                kinds=kinds or ("title", "hook", "description", "narration"), title_len=title_len,
                strict=not explicit, known=known)
        except factcheck.FactCheckUnavailable as e:
            if explicit:
                log.warning("Claim check skipped (%s); the topic was chosen by hand, continuing", redact(e))
                return script
            raise SkipTopic(f"fact check unavailable: {redact(e)}", transient=True) from e
        except factcheck.NothingSupported as e:
            raise SkipTopic(f"story not supported by its source: {e}") from e
        pick.claim_reports.append(report)
        return script

    @staticmethod
    def _save_claims(folder: Path, pick: Topic) -> None:
        """claims.json next to script.json: every sentence, its verdict and the quote that supports it."""
        reports = getattr(pick, "claim_reports", None)
        if reports:
            (folder / "claims.json").write_text(
                json.dumps({"source_url": getattr(pick, "source_url", ""), "checks": reports}, indent=2,
                           ensure_ascii=False), encoding="utf-8")

    def _length_gate(self, script: Script, speech, total: float, work: Path, folder: Path, s: Settings,
                     pick: Topic | None = None):
        """Hard length gate on the MEASURED voice-over: a story Short renders only if it runs 45-60s. Otherwise
        the narration is expanded/trimmed ONCE to fit (at the voice's real speaking rate) and re-voiced; still
        outside the window -> SkipTopic. Returns (script, speech, total).

        The rewrite is given the article and may add only what it states; the rewritten narration is then
        checked against the article again (numbers, then every sentence), so an expansion can't smuggle in
        an invented event. Sentences that fail are removed before the voice-over is re-measured."""
        lo, hi = HISTORY_RANGE
        if lo <= total <= hi:
            return script, speech, total
        closing = closing_for(s, script)
        script = strip_closing(script, closing)          # the rewrite and the claim check never see the closing line
        source = (pick.source_full or pick.source_text) if pick is not None else ""
        fixed = (fit_story_length(self.llm, script, total - closing_seconds(speech, closing), lo, hi,
                                  source=factcheck.story_source(source, WRITER_SOURCE_CHARS))
                 if self.llm is not None else None)
        if fixed is not None:
            script = fixed
            if source and s.fact_check and pick is not None:
                script = factcheck.ground(script, source, s)
                # sentences the first check accepted and the rewrite left alone are not judged again
                script = self._claim_check(script, pick, kinds=("narration",),
                                           known=factcheck.accepted(pick.claim_reports))
                self._save_claims(folder, pick)
            script = add_closing(script, closing)
            (folder / "script.json").write_text(json.dumps(script.to_dict(), indent=2, ensure_ascii=False),
                                                encoding="utf-8")
            speech = self._speak(script, work, s)
            total = round(speech.duration + END_PAD, 3)
            log.info("Voice-over after the length rewrite: %.1fs", total)
        else:
            script = add_closing(script, closing)
        if not lo <= total <= hi:
            raise SkipTopic(f"video would run {total:.1f}s, outside {lo}-{hi}s after one rewrite",
                            short=total < lo)
        return script, speech, total

    @staticmethod
    def estimate_seconds(script: Script) -> float:
        """The voice-over length of ``script`` BEFORE it is voiced: its words at the narrator's usual pace
        (script.STORY_VOICE_WPS) plus the pause after the last word."""
        return word_count(script.narration, script.language) / STORY_VOICE_WPS + END_PAD

    def _length_before_voice(self, script: Script, pick: Topic, s: Settings) -> Script:
        """Nov 20: the claim check removed so many sentences that the story ran 35.8 s - found out only AFTER
        the voice-over (edge-tts, up to 3 x 60 s) had been made. The length is checked here, before the voice:
        a script estimated under 45 s is rewritten ONCE (more of the SAME event, only what the article states),
        checked against the article again, and re-measured. Still clearly short -> SkipTopic(short=True)."""
        lo, hi = HISTORY_RANGE
        est = self.estimate_seconds(script)
        if est >= lo:
            return script
        log.info("Length before the voice: about %.0fs (%d words), under %d s; rewriting once from the article",
                 est, word_count(script.narration, script.language), lo)
        source = pick.source_full or pick.source_text
        fixed = fit_story_length(self.llm, script, est - END_PAD, lo, hi,
                                 source=factcheck.story_source(source, WRITER_SOURCE_CHARS))
        if fixed is not None:
            script = factcheck.ground(fixed, source, s)
            # sentences the first check accepted and the rewrite left alone are not judged again
            script = self._claim_check(script, pick, kinds=("narration",),
                                       known=factcheck.accepted(pick.claim_reports))
            est = self.estimate_seconds(script)
            log.info("Length before the voice, after the rewrite and the claim check: about %.0fs", est)
        if est < lo - SHORT_MARGIN:
            raise SkipTopic(f"script would run about {est:.0f}s, under {lo} s after one rewrite", short=True)
        return script

    # ------------------------------------------------------------------ script only
    def draft(self, topic: str | None = None, *, source: str | None = None, style: str | None = None,
              url: str | None = None, document: str | Path | None = None) -> tuple[Script, Topic, str]:
        """Pick a topic, write the script and let the Script Doctor improve it. Nothing is rendered."""
        s = self.s
        standalone = not self._plan  # a draft on its own (Studio "Draft"), not the first half of make()
        if standalone:
            self._begin(["topic", "script"] + (["review"] if not s.offline and s.script_review != "off" else [])
                        + ["done"])
        self._step("topic")
        if url:
            pick = topics.from_url(url)
        elif document:
            pick = topics.from_document(document)
        else:
            pick = pick_topic(s, self.history, explicit=topic, source=source)
        self._pick = pick                  # make() settles its claim if the run ends in the draft stage
        if topic and (url or document):
            pick.subject = f"{topic} (source: {pick.subject})"
        log.info("Topic [%s]: %s", pick.source, pick.subject)
        try:
            if (pick.source == "niche" and not pick.place and self.llm is not None and not s.offline
                    and "wikimedia" in [x.lower() for x in s.visual_sources]):
                # Name the ONE place first, from places not made in the last 90 days: a place that is used
                # or held is rejected now, before any script is written (Nov 27-29: Hampi, Pulga).
                placed = topics.niche_place(self.llm, s, self.history, pick.subject)
                if placed is not None:
                    pick.subject, pick.wiki_title, pick.place = placed.subject, placed.wiki_title, placed.place
                    pick.country, pick.region, pick.lat, pick.lon = placed.country, placed.region, placed.lat, placed.lon
                    log.info("Topic [niche]: %s", pick.subject)
            hit = safety.sensitive_region(pick.subject)   # fail fast before writing the script
            if hit:
                raise SkipTopic(f"sensitive region ({hit}) — skipped by policy")
            if s.safety_filter and not s.offline and (self.llm is not None or self._listed(pick)):
                verdict = self._advisory(pick)
                if verdict.unsafe:
                    raise safety.unsafe_topic(verdict)
            self._step("script", pick.subject)
            insights = analytics.insights(self.history) if s.learn_from_stats else ""
            style = style or pick.style or None
            place_locked_channel = "wikimedia" in [x.lower() for x in s.visual_sources]
            user_chose_topic = pick.source in ("manual", "url", "document", "script", "clip")
            # Ground the story in the place's real Wikipedia article FIRST: it decides history-vs-place style,
            # gates out modern attractions, and every factual claim the writer makes must come from it.
            if (self.llm is not None and not s.offline and not pick.source_text
                    and (style == "history" or place_locked_channel)):
                try:
                    text, url = grounding_article(pick, s.language.split("-")[0])
                except WrongArticle as e:
                    topics.log_rejection(self.history, pick.subject, "wrong article", str(e), pick.source)
                    raise
                if text:
                    pick.source_text, pick.source_url = text, url
                    pick.context = (pick.context + "\n\n" + text).strip() if pick.context else text
                    log.info("Grounded in Wikipedia: %s (%d chars)", url, len(text))
            # Hidden natural + historic places only: skip zoos, theme parks, malls, resorts, hotels and anything
            # opened after 1950 (recognised by name or by the article's own description).
            if place_locked_channel and not user_chose_topic:
                reason = topics.modern_attraction_reason(pick.subject, pick.source_text)
                if reason:
                    raise SkipTopic(f"not a hidden natural/historic place: {reason}")
                reason = topics.economic_article_reason(pick.source_text)
                if reason:
                    topics.log_rejection(self.history, pick.subject, "economic statistics", reason, pick.source)
                    raise SkipTopic(f"not a story place: {reason}")
            # Place-locked channels are story-driven: the AI-illustrated "history" format only when the article
            # records real pre-1900 history; otherwise a present-day "place" story with real photos only.
            if not style and s.style not in STYLES and place_locked_channel:
                style = "history" if topics.has_real_history(pick.source_text) else "place"
                log.info("Style: %s (%s pre-1900 history in the article)",
                         style, "found" if style == "history" else "no")
            if (not style and s.learn_from_stats and s.style not in STYLES
                    and pick.source not in ("trending", "wikipedia", "reddit", "rss", "url", "document")):
                style = analytics.choose_style(self.history, sorted(set(AUTO_STYLES)))
                if style:
                    log.info("Format from the channel's results: %s", style)
            if s.seo_keywords and self.llm is not None and not s.offline and not pick.keywords:
                pick.keywords = seo.search_phrases(pick.subject, s.language, s.trends_geo)
                if pick.keywords:
                    log.info("YouTube searches: %s", "; ".join(pick.keywords[:4]))
            script = write_script(self.llm, pick.subject, s, source=pick.source, avoid=self.history.recent_titles(),
                                  context=pick.context, style=style, insights=insights,
                                  keywords=seo.keywords_block(pick.keywords), place_title=place_locked_channel)
            if self.llm is not None and s.script_review != "off":
                self._step("review", "Script Doctor")
                # The Script Doctor rewrites without seeing the article. For a story that is checked against
                # its article it only SCORES: its rewrites added scaffolding, rice offerings and "first
                # pilgrims" the article never mentions, and the claim check then deleted most of the script.
                checked_story = (not s.offline and s.fact_check and script.style in STORY_STYLES
                                 and bool(pick.source_full or pick.source_text))
                script = review_script(self.llm, script,
                                       replace(s, script_review="score") if checked_story else s)
            checking = self.llm is not None and not s.offline and s.fact_check
            source_article = pick.source_full or pick.source_text
            # Stories are checked claim by claim against their article. Other formats (a quiz's wrong answers,
            # a myth that is stated in order to be debunked) keep the source-less pass.
            claim_checked = checking and script.style in STORY_STYLES and bool(source_article)
            if checking:
                if (script.style in STORY_STYLES and not source_article and place_locked_channel
                        and not user_chose_topic):
                    # A place channel's own topics are never made on trust.
                    raise SkipTopic("no source article to check the story against")
                if not claim_checked:
                    script = factcheck.scrub(self.llm, script, s)
                script = factcheck.ground(script, source_article, s)   # drop any invented numbers
            if script.style in STORY_STYLES and self.llm is not None and not s.offline:
                # A story's title, on-screen hook and opening line must state concrete stakes, not a vague
                # mystery (week-1 analytics); one rewrite if they don't.
                script = ensure_concrete_hook(self.llm, script, place_title=place_locked_channel)
                script = ensure_one_event(self.llm, script)        # one event, not a list of years
            if claim_checked:
                # LAST, after every rewrite: each sentence, the title and the hook must be supported by a
                # passage of the article. Unsupported sentences are removed; fail closed.
                script = self._claim_check(script, pick, title_len=60)
            if script.style in STORY_STYLES:
                article = pick.source_full or pick.source_text
                why = recent_violence_reason(script, article)           # no recent tragedies
                if why:
                    healed = heal_headline(script, article)             # only the title/hook? take the next headline
                    if healed is not script:
                        log.info("Violence check: only the title/hook tripped it (%s); using %r / %r instead",
                                 redact(why)[:90], healed.title, healed.hook_text)
                        script, why = healed, ""
                if why:
                    raise SkipTopic(f"topic centred on {why}")
            if claim_checked and not user_chose_topic:
                script = self._length_before_voice(script, pick, s)     # before the voice quota is spent
        except BaseException as e:
            if pick.idea_id:
                self.history.release_idea(pick.idea_id)
            self._settle_claim(pick, e)
            raise
        if standalone:
            self._step("done", script.title)
        used = (self.llm.last_used or self.llm.label) if self.llm else "offline"
        if self.llm is not None:
            log.info("Video LLM: %s", used)
        return script, pick, used

    # ------------------------------------------------------------------ one video
    def make(self, topic: str | None = None, *, source: str | None = None, upload: bool | None = None,
             style: str | None = None, script_file: str | Path | None = None, script: Script | None = None,
             url: str | None = None, document: str | Path | None = None,
             languages: list[str] | None = None) -> Result:
        t0 = time.time()
        s = self.s
        upload = s.upload if upload is None else upload
        if upload and "youtube" in (s.publish_to or ["youtube"]):
            youtube.require_privacy(s)     # before any topic is claimed or anything is rendered
        languages = s.also_languages if languages is None else languages
        state: dict = {}
        pick: Topic | None = None
        self._new_budget()
        writes = script is None and not script_file
        reviews = writes and not s.offline and s.script_review != "off"
        self._begin((["topic", "script"] if writes else []) + (["review"] if reviews else [])
                    + ["voice", "footage", "captions", "render", "check"] + (["upload"] if upload else [])
                    + ["translate"] * len([x for x in dict.fromkeys(languages or []) if x != s.language]) + ["done"])
        try:
            if script is not None or script_file:
                if script is None:
                    script = load_script(script_file, s)
                pick, writer = Topic(script.topic, "script"), ("script file" if script_file else "editor")
                log.info("Script from %s (%d scenes): %s", script_file or "editor", len(script.scenes), script.title)
                if script_file and self.llm is not None and not s.offline:
                    # Re-verify a reused script before producing (no re-writing): safety + fact-check still apply.
                    if s.safety_filter:
                        verdict = safety.check(script.topic or script.title, self.llm)
                        if verdict.unsafe:
                            raise safety.unsafe_topic(verdict)
                    if s.fact_check:
                        script = factcheck.scrub(self.llm, script, s)
            else:
                self._pick = None
                script, pick, writer = self.draft(topic, source=source, style=style, url=url, document=document)
            r = self.produce(script, pick, writer, upload=upload, t0=t0, languages=languages, state=state)
            if pick.key:
                self.history.finish_topic(pick.key)      # a video was made from it: used for good
            return r
        except (youtube.NotAuthorized, LLMConfigError, KeyboardInterrupt):
            raise  # setup problems stop the run instead of failing every video the same way
        except Cancelled:
            if pick is not None and pick.idea_id and not state.get("record_id"):
                self.history.release_idea(pick.idea_id)
            if pick is not None and not state.get("record_id"):
                self._settle_claim(pick, Cancelled())
            if state.get("folder") and not state.get("record_id"):
                shutil.rmtree(state["folder"], ignore_errors=True)  # nothing usable was made
            log.info("Stopped: the job was cancelled")
            raise
        except safety.UnsafeTopic as e:
            log.warning("Skipped (travel advisory): %s", redact(e))
            self._end_run(pick or getattr(self, "_pick", None), e)
            return Result(False, folder=state.get("folder"), status="skipped", error=str(e),
                          seconds=time.time() - t0)
        except SkipTopic as e:
            log.warning("Skipped (%s): %s", self._stage or "topic", redact(e))   # the stage it stopped in
            self._end_run(pick or getattr(self, "_pick", None), e)
            return Result(False, folder=state.get("folder"), status="skipped", error=str(e),
                          seconds=time.time() - t0)
        except Exception as e:
            if pick is not None and pick.idea_id and not state.get("record_id"):
                self.history.release_idea(pick.idea_id)
            log.error("Video failed: %s", redact(e), exc_info=log.isEnabledFor(logging.DEBUG))
            if not state.get("record_id"):
                self._end_run(pick or getattr(self, "_pick", None), e)
            elif pick is not None and pick.key:
                self.history.finish_topic(pick.key)      # the video exists (e.g. its upload failed)
            notify.send(s, "failed", title=getattr(script, "title", "") or (pick.subject if pick else ""),
                        detail=redact(e))
            return Result(False, folder=state.get("folder"), status="failed", error=redact(e),
                          seconds=time.time() - t0)
        finally:
            if self._budget is not None:
                log.info(self._budget.summary())
            if getattr(self, "_llm", None) is not None and hasattr(self._llm, "usage_summary"):
                log.info(self._llm.usage_summary())
                self._llm.finish_run()

    def _new_budget(self) -> NeuronBudget | None:
        """This run's Cloudflare neuron budget (images and vision), shared with the LLM's vision check."""
        s = self.s
        self._budget = (NeuronBudget(self.history, s.cloudflare_daily_neurons, s.cloudflare_vision_reserve)
                        if s.cloudflare_account_id and s.cloudflare_api_token else None)
        try:
            if getattr(self, "_llm", None) is not None:
                self._llm.neurons = self._budget
        except AttributeError:                                # a stand-in LLM (tests) that takes no attributes
            pass
        return self._budget

    def produce(self, script: Script, pick: Topic, writer: str, *, upload: bool, t0: float | None = None,
                languages: list[str] | None = None, media_map: dict[tuple[int, int], MediaItem] | None = None,
                credits: set[str] | None = None, parent_id: int | None = None, settings: Settings | None = None,
                state: dict | None = None) -> Result:
        t0 = t0 or time.time()
        state = state if state is not None else {}
        s = settings or self.s
        if script.language and script.language != s.language:
            s = replace(s, language=script.language, tts_voice="", tts_voice_b="")

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{slugify(script.title)}" + (f"-{s.language}" if parent_id else "")
        folder = _unique_folder(s.out_path, name).resolve()  # absolute: history outlives cwd
        state["folder"] = folder
        work = folder / "work"
        work.mkdir(parents=True, exist_ok=True)
        (folder / "script.json").write_text(json.dumps(script.to_dict(), indent=2, ensure_ascii=False),
                                            encoding="utf-8")
        self._save_claims(folder, pick)
        try:
            # Place-locked visuals (Wikimedia): resolve the real place and, before spending any time,
            # run the travel-advisory check on that concrete place (not just the generic topic).
            place = country = ""
            coords: tuple[float, float] | None = None
            wiki_page = pick.wiki_title or topics.wiki_page_title(pick.source_url)
            image_credits: list[dict] = []
            place_locked = (media_map is None and self.llm is not None and not s.offline
                            and "wikimedia" in [x.lower() for x in s.visual_sources])
            if place_locked:
                place, country = resolve_place(self.llm, script.title, script.topic,
                                               " ".join(sc.narration for sc in script.scenes[:3]))
                if not place:
                    # Fail closed: without the place we can't guarantee place-accurate, attributed visuals.
                    raise SkipTopic("could not identify the place for place-accurate visuals")
                log.info("Place: %s", ", ".join(x for x in (place, country) if x))
                # Coordinates: a listed place's own article; otherwise the best-matching article for the place.
                # Found BEFORE the advisory check, which tests them against the warned areas.
                coords = ((pick.lat, pick.lon) if pick.lat is not None and pick.lon is not None else
                          topics.place_coordinates(", ".join(x for x in (place, country) if x) or place,
                                                   s.language.split("-")[0]))
                if s.safety_filter:
                    v = self._advisory(pick, place=place, country=country, coords=coords)
                    if v.unsafe:
                        raise safety.unsafe_topic(v)
                # Don't let the autopilot repeat a place made recently: the same Wikipedia page or coordinates
                # (two names for one place), not a shared word. A user who explicitly asks for a topic (source
                # "manual"/url/document) is never blocked.
                if pick.source not in EXPLICIT_SOURCES:
                    why = self.history.place_recently_made(
                        wiki_page=wiki_page, lat=coords[0] if coords else None, lon=coords[1] if coords else None,
                        place=place, country=country, days=PLACE_REUSE_DAYS)
                    if why:
                        raise SkipTopic(f"place '{place}' was already made in the last {PLACE_REUSE_DAYS} days ({why})")
                    too_soon = self.history.country_quota_reason(pick.country or country, s.place_country_gap_days,
                                                                 s.place_country_week_max)
                    if too_soon and s.relax_pacing:
                        log.warning("Country pacing relaxed: %s", too_soon)
                    elif too_soon:
                        raise SkipTopic(f"country pacing: {too_soon}")
            # Sensitive-region policy skip (separate from travel advisories): by the RESOLVED place's
            # region/province ONLY — not by words that merely appear in the narration or article. A village
            # that mentions a nearby border (e.g. Chitkul near Tibet) is not in that region and is not blocked;
            # a place that resolves to Lhasa or Kashgar is.
            hit = safety.sensitive_region(place, country)
            if hit:
                raise SkipTopic(f"sensitive region ({hit}) — skipped by policy")
            if place_locked:
                why = resolved_place_reason(pick, place, country, s.language.split("-")[0])
                if why:
                    raise SkipTopic(f"not a hidden natural/historic place: {why} (the video resolved to {place})")
            self._step("voice", f"{s.tts_engine} voice")
            closing = closing_for(s, script)
            script = add_closing(script, closing)         # voiced with the last scene, after the claim check
            speech = self._speak(script, work, s)
            total = round(speech.duration + END_PAD, 3)
            took = closing_seconds(speech, closing)
            if closing:
                log.info("Closing line: %.1fs of %.1fs", took, total)
                if took > CLOSING_MAX_SECONDS:
                    log.warning("The closing line took %.1fs, over %gs", took, CLOSING_MAX_SECONDS)
            if script.style in STORY_STYLES and not s.offline and media_map is None:
                script, speech, total = self._length_gate(script, speech, total, work, folder, s, pick)
            chat = script.style == "chat"
            timeline = scene_timeline([sc.narration for sc in script.scenes], speech.words, total, s.language,
                                      starts=speech.line_starts, min_len=4.5 if chat else 1.2)
            if script.style in STORY_STYLES and speech.line_starts is None:
                # Each scene of a story gets ONE picture: cut scenes so none stays up longer than
                # MAX_IMAGE_SECONDS and there are at least MIN_STORY_SCENES (Mogao: 3 pictures in 53 s). Same
                # words, so the voice-over is unchanged.
                spoken = [0.0] * len(script.scenes)
                for st in timeline:
                    spoken[st.index] += st.duration
                finer = split_scenes(script, spoken, MAX_IMAGE_SECONDS, MIN_STORY_SCENES)
                if len(finer.scenes) != len(script.scenes):
                    log.info("Scenes: split %d -> %d so no picture stays on screen over %gs",
                             len(script.scenes), len(finer.scenes), MAX_IMAGE_SECONDS)
                    script = finer
                    (folder / "script.json").write_text(json.dumps(script.to_dict(), indent=2, ensure_ascii=False),
                                                        encoding="utf-8")
                    timeline = scene_timeline([sc.narration for sc in script.scenes], speech.words, total,
                                              s.language, min_len=1.2)
            # A chat story's picture is mostly the phone screen: more cuts behind it would only cost time.
            shots = split_shots(timeline, speech.words, 0 if chat else s.max_shot_seconds,
                                min_len=min(s.min_shot_seconds, s.max_shot_seconds / 2) if s.max_shot_seconds else 1.6)
            joins = [a.index == b.index for a, b in zip(shots, shots[1:])]
            T = s.transition_seconds if s.transition != "none" else 0.0
            background = background_item(s, total)
            split = background is not None and s.background_layout == "split"
            if background is not None:
                log.info("Background (%s): %s from %.0fs", s.background_layout, background.id,
                         background.extra.get("start", 0))

            self._step("footage", f"{len(timeline)} scenes, {len(shots)} shots")
            if background is not None and not split:
                # The whole Short plays over one continuous stretch of the background video.
                shots, joins, media, credits = [SceneTiming(0, 0.0, total)], [], [background], set()
            elif media_map:
                media = _media_for(shots, media_map)
                credits = set(credits or ())
            else:
                # split layout: the footage fills the top half, so search for the shape of that half
                budget = getattr(self, "_budget", None) or self._new_budget()
                visuals = Visuals(replace(s, resolution=split_sizes(s)[0]) if split else s,
                                  self.history.used_media(), llm=self.llm, budget=budget)
                if place_locked and place:
                    # Hybrid, one image per scene: a real Wikimedia photo of the place today, or an AI
                    # illustration for scenes set in the past. All shots of a scene share its image (a new
                    # camera move each), so a historical scene is generated once, not per shot. AI past scenes
                    # are only for the "history" format; the "place" format is present-day, real photos only.
                    # AI past scenes only for the "history" style, and kept grounded: first & last scene real,
                    # at least ~40% of scenes real, at most 5 AI scenes (see plan_ai_scenes).
                    modern = modern_scenes([sc.narration for sc in script.scenes], f"{place} {country}")
                    hist = ai_scene_flags(script.scenes, modern, script.style)
                    scene_jobs = [(sc.search_query, sc.image_prompt, h) for sc, h in zip(script.scenes, hist)]
                    if script.scenes:
                        log.info("Scenes: %d total, %d AI, %d real photos (first & last real)",
                                 len(hist), sum(hist), len(hist) - sum(hist))
                    if coords:
                        log.info("Coordinates: %.4f, %.4f (Commons images within 5 km)", *coords)
                    per_scene = visuals.for_place_scenes(
                        scene_jobs, place, country, work / "media", progress=self._sub,
                        min_images=s.min_place_images, lat=coords[0] if coords else None,
                        lon=coords[1] if coords else None, article=pick.source_text, title=script.title,
                        scene_texts=[sc.narration for sc in script.scenes])
                    media = [per_scene[st.index] for st in shots]
                else:
                    # AI images cost money or are rate-limited: the extra shots of a scene reuse its picture with
                    # a new camera move instead of asking for another one.
                    ai_first = bool(s.visual_sources) and s.visual_sources[0] in AI_SOURCES
                    wanted = [st for st in shots if st.part == 0 or not ai_first]
                    jobs = [(script.scenes[st.index].search_query, script.scenes[st.index].image_prompt,
                             st.duration + T) for st in wanted]
                    scene_media = visuals.for_scenes(jobs, script.topic, work / "media", progress=self._sub)
                    got = dict(zip(((st.index, st.part) for st in wanted), scene_media))
                    media = [got.get((st.index, st.part)) or got[(st.index, 0)] for st in shots]
                credits = visuals.credits
                image_credits = visuals.image_credits
            by_scene = {(st.index, st.part): m for st, m in zip(shots, media)}

            self._step("captions")
            chunks = caption_chunks(speech.words, s.caption_max_words, total=total)
            labels = ({"A": script.speaker_name("A"), "B": script.speaker_name("B")}
                      if script.style == "dialogue" and script.multi_speaker else None)
            messages = ([ChatMessage(sc.speaker, sc.narration, st) for sc, st in zip(script.scenes, speech.line_starts)]
                        if chat and speech.line_starts else None)
            card, card_until, on_screen = None, 0.0, chunks
            if script.style in CARD_STYLES:
                # The post card shows the title while it is read; captions start with the story.
                n0 = len(tokenize(script.scenes[0].narration, s.language))
                if 0 < n0 < len(speech.words):
                    card_until = min(speech.words[n0 - 1].end + 0.35, total * 0.6)
                    community, user = (script.cast + DEFAULT_CAST["reddit"][len(script.cast):])[:2]
                    card = (community, user, script.scenes[0].narration)
                    on_screen = caption_chunks(speech.words[n0:], s.caption_max_words, total=total)
            emoji = []  # each scene's emoji pops up as the scene starts (not over a chat or a post card)
            for k, (sc, tm) in enumerate(zip(script.scenes, timeline)):
                if sc.emoji and not chat and not (card and k == 0):
                    emoji.append((tm.start + 0.05, min(tm.end, tm.start + 1.65), sc.emoji))
            # Story videos (history/place) end on a calm payoff, so no "Follow for more!" end-card is burned in.
            # ... except the fixed closing line, shown over its last seconds as it is spoken.
            ov = (replace(s, end_cta=closing_for(s, script)) if script.style in STORY_STYLES else s)
            plan = build_overlays(ov, on_screen, total, script.hook_text, work, labels=labels, chat=messages,
                                  contact=script.speaker_name("A"), card=card, card_until=card_until,
                                  emphasis={k for sc in script.scenes for k in sc.emphasis}, emoji=emoji)

            self._step("render", f"{s.width}x{s.height}")
            video = folder / ("short.mp4" if s.vertical else "video.mp4")
            effects = sfx.events_for(scene_starts=[st.start for st, j in zip(shots[1:], joins) if not j],
                                     message_starts=speech.line_starts if messages else None,
                                     hook=bool(plan.hook_until or plan.card_until))
            if s.parallax and s.ken_burns and not chat:
                # 2.5D parallax: a depth map per picture (depth.py); a picture without one keeps the plain zoom
                stills = list(dict.fromkeys(m.path for m in media
                                            if m is not None and m.kind == "image" and m.path))
                maps = depth.maps_for(stills, work / "depth")
                for m in media:
                    if m is not None and m.path in maps:
                        m.extra["depth"] = str(maps[m.path])
                if stills:
                    log.info("Parallax: depth for %d of %d picture(s)%s", len(maps), len(stills),
                             "" if depth.available() else " (no depth model installed)")
            bed = None
            if s.ambience and script.style in STORY_STYLES:
                bed = ambience.for_place(total, place or pick.subject, (pick.source_text or "")[:1500],
                                         script.narration)
                log.info("Ambience: %s", bed.name)
            render_video(s, media, [st.duration for st in shots], speech.audio, total, plan, video, work, joins,
                         progress=self._sub, effects=effects, background=background if split else None,
                         ambience=bed)

            self._step("check")
            info = ffmpeg.probe(video)
            if (info["width"], info["height"]) != s.resolution or abs(info["duration"] - total) > 0.5:
                raise RuntimeError(f"Render check failed: got {info['width']}x{info['height']} "
                                   f"{info['duration']:.2f}s, expected {s.width}x{s.height} {total:.2f}s")
            # Never publish a render that froze (one stuck on a single picture for 50 s once passed the checks
            # above) or whose picture and sound differ in length: nothing is uploaded, and as the place itself
            # is fine it is given back for a later run (transient).
            problems = render_problems(video)
            if problems:
                log.warning("SKIPPED frozen render: %s (kept for inspection: %s)", "; ".join(problems), video)
                raise SkipTopic(f"frozen render: {'; '.join(problems)}", transient=True)
            cover_at = pick_cover(video, folder / "cover.jpg", work, total=total, avoid=[st.start for st in shots[1:]],
                                  until=card_until or plan.hook_until or min(2.8, total * 0.4))
            (folder / "captions.srt").write_text(srt(chunks), encoding="utf-8")

            # YouTube's synthetic-content disclosure and the description line go on only when AI images were used.
            used_ai = s.synthetic_media and any(m is not None and m.source in AI_SOURCES for m in media)
            # A place Short leads with the place's name (the listed place's own name when there is one).
            label_place, label_country = pick.place or place, pick.country or country
            title = final_title(script, s, place=label_place)
            credit_block = image_credits_block(image_credits) if s.credit_footage else ""
            extra = ([credit_block] if credit_block else []) + ([EMOJI_CREDIT] if plan.emoji and s.credit_footage else [])
            if used_ai:
                extra.append(AI_DISCLOSURE)
            if pick.source_url:
                extra.append(f"Source: {pick.source_url}")
            description = final_description(script, credits, s, extra=extra, place=label_place,
                                            country=label_country)
            localizations = {}
            wanted = [x for x in s.localize_metadata if x != s.language]
            if wanted and self.llm is not None and not s.offline:
                try:
                    for lang, v in localize_metadata(self.llm, script, wanted).items():
                        localizations[lang] = {"title": final_title(script, s, v["title"], place=label_place),
                                               "description": final_description(script, credits, s,
                                                                                v["description"], extra,
                                                                                label_place, label_country)}
                    log.info("Title and description localised: %s", ", ".join(localizations) or "none")
                except Cancelled:
                    raise
                except Exception as e:  # a nicety: never fail the video over it
                    log.warning("Localising the title and description failed: %s", redact(e))
            meta = {
                "title": title, "description": description, "tags": script.tags,
                "category_id": script.category_id, "language": s.language,
                "topic": script.topic, "source": pick.source, "style": script.style,
                "duration": round(info["duration"], 2), "resolution": f"{s.width}x{s.height}",
                "llm": writer, "score": script.score, "rubric": script.rubric, "review": script.review,
                "search_keywords": pick.keywords, "localizations": localizations, "cover_at": round(cover_at, 2),
                "cast": script.cast,
                "voice": f"{speech.engine}:{speech.voice}", "timing": speech.timing,
                "visuals": [{"source": m.source, "id": m.id, "kind": m.kind, "query": m.query}
                            for m in media + ([background] if split else [])],
                "synthetic_media": used_ai,
                "source_url": pick.source_url,
                "parent_id": parent_id, "created_at": now_iso(),
            }
            (folder / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

            rid = self.history.add_video(
                subject=pick.subject, source=pick.source, topic=script.topic, style=script.style,
                language=s.language, title=title, description=description, tags=script.tags,
                folder=str(folder), video_path=str(video), duration=info["duration"],
                llm=meta["llm"], voice=meta["voice"], status="rendered", score=script.score, parent_id=parent_id,
                resolved_place=(", ".join(x for x in (place, country) if x) or None),
                wiki_page=wiki_page or None, lat=coords[0] if coords else None, lon=coords[1] if coords else None,
                country=(pick.country or country or None),
                topic_key=(pick.key.lower() if pick.key and not parent_id else None))
            state["record_id"] = rid
            if not media_map:
                self.history.mark_media([m.key for m in media if m.source not in REUSABLE_SOURCES])
            if pick.key and not parent_id:
                self.history.mark_topic(pick.key)
            if pick.idea_id and not parent_id:
                self.history.link_idea(pick.idea_id, rid)

            took = time.time() - t0
            log.info("Rendered %s (%.1fs video) in %.0fs -> %s", title, info["duration"], took, video)
            result = Result(True, title, folder, video, "rendered", seconds=took, record_id=rid,
                            score=script.score, language=s.language)
            if upload:
                self._step("upload")
                self.upload_record(rid, result)
            else:
                notify.send(s, "rendered", title=title, detail=str(video))

            for lang in [x for x in dict.fromkeys(languages or []) if x != s.language]:
                self._step("translate", lang)
                result.variants.append(self._translation(script, pick, writer, lang, s, by_scene, credits,
                                                         rid, upload))
            self._step("done", title)
            return result
        finally:
            if not os.getenv("KEEP_WORK"):
                shutil.rmtree(work, ignore_errors=True)

    def _translation(self, script: Script, pick: Topic, writer: str, lang: str, s: Settings,
                     by_scene: dict[tuple[int, int], MediaItem], credits: set[str], parent_id: int,
                     upload: bool) -> Result:
        t0 = time.time()
        try:
            if self.llm is None:
                raise RuntimeError("translations need an LLM (not available in demo mode)")
            translated = translate_script(self.llm, script, lang)
            translated.score, translated.review, translated.rubric = script.score, script.review, script.rubric
            log.info("Translated to %s: %s", lang, translated.title)
            self._quiet = True  # the copy's own stages are one "translate" step for the progress bar
            try:
                return self.produce(translated, pick, writer, upload=upload, t0=t0, media_map=by_scene,
                                    credits=credits, parent_id=parent_id,
                                    settings=replace(s, language=lang, tts_voice="", tts_voice_b=""))
            finally:
                self._quiet = False
        except (youtube.NotAuthorized, Cancelled):
            raise
        except Exception as e:  # including LLMConfigError: the original video is already made
            log.error("Translation to %s failed: %s", lang, redact(e))
            return Result(False, status="failed", error=redact(e), language=lang, seconds=time.time() - t0)

    # ------------------------------------------------------------------ uploading
    @property
    def _refused_on(self) -> str:
        """The quota day on which YouTube itself refused an upload. Kept in the history database, so every
        Studio job, a restarted autopilot and the MCP server all know it."""
        return self.history.get_meta("youtube_refused_on") or ""

    @_refused_on.setter
    def _refused_on(self, day: str) -> None:
        self.history.set_meta("youtube_refused_on", day or None)

    def quota_left(self) -> int:
        day = quota_day_start()
        if self._refused_on == day:  # YouTube said no today: nothing more goes up until the reset
            return 0
        return self.s.daily_upload_limit - self.history.uploads_since(day)

    def upload_record(self, rid: int, result: Result | None = None) -> str:
        """Publish a rendered video to every PUBLISH_TO destination it hasn't reached yet: YouTube (uploaded,
        or scheduled into the next free slot) and the other networks (see crosspost). Calling it again only
        retries what didn't go out. Returns the video's new status."""
        rec = self.history.get(rid)
        if not rec or not rec.get("video_path") or not Path(rec["video_path"]).exists():
            log.error("Video #%s has no file to upload", rid)
            return "missing"
        to = list(dict.fromkeys(self.s.publish_to or ["youtube"]))
        folder = Path(rec["folder"])
        meta_file = folder / "metadata.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        posted = dict(meta.get("published") or {})
        on_youtube = "youtube" in to and not rec.get("youtube_id")
        others = [p for p in to if p != "youtube" and (posted.get(p) or {}).get("status") not in crosspost.DONE]
        if not on_youtube and not others:
            log.info("Video #%d is already on %s", rid, ", ".join(to))
            return rec["status"]
        if self.quota_left() <= 0:
            log.warning("Daily upload limit (%d) reached — video #%d queued for tomorrow", self.s.daily_upload_limit, rid)
            self.history.update_video(rid, status="queued")
            if result:
                result.status = "queued"
            notify.send(self.s, "queued", title=rec["title"], detail="daily upload limit reached")
            return "queued"
        status = rec["status"]
        when = _future(rec.get("publish_at"))
        if on_youtube:
            when = youtube.next_publish_slot(self.s, self.history.scheduled_times())
            status = self._to_youtube(rid, rec, meta, folder, when, result)
            if status not in ("uploaded", "scheduled"):
                when = None
        elif "youtube" not in to and when is None and not posted:
            when = youtube.next_publish_slot(self.s, self.history.scheduled_times())  # the slot is for the networks
        if others:
            results = crosspost.publish(self.s, Path(rec["video_path"]), meta, others, when)
            posted.update({p: r.to_dict() for p, r in results.items()})
            meta["published"] = posted
            meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            out = [r for r in results.values() if r.status in crosspost.DONE]
            failed = [r for r in results.values() if r.status not in crosspost.DONE]
            for r in out:
                notify.send(self.s, "uploaded", title=f"{rec['title']} on {r.platform}", url=r.url, detail=r.status)
            for r in failed:
                notify.send(self.s, "failed", title=f"{rec['title']} on {r.platform}", detail=r.error)
            if "youtube" not in to:  # without YouTube, the video's status is where the networks stand
                ok = bool(out) or any((posted.get(p) or {}).get("status") in crosspost.DONE for p in to)
                status = ("scheduled" if when and out and all(r.status == "scheduled" for r in out) else
                          "uploaded") if ok else "failed"
                self.history.update_video(
                    rid, status=status, uploaded_at=now_iso() if ok else rec.get("uploaded_at"),
                    publish_at=youtube.to_rfc3339(when) if when and ok else rec.get("publish_at"),
                    error=None if not failed else "; ".join(f"{r.platform}: {r.error}" for r in failed)[:500])
            if result:
                result.posts = {p: posted[p] for p in others}
                if "youtube" not in to:
                    result.status = status
        # The MP4 can go once every destination has it (KEEP_VIDEOS=false); otherwise a retry needs it.
        youtube_done = "youtube" not in to or status in ("uploaded", "scheduled")
        everywhere = youtube_done and all((posted.get(p) or {}).get("status") in crosspost.DONE
                                          for p in to if p != "youtube")
        if everywhere and not self.s.keep_videos:
            Path(rec["video_path"]).unlink(missing_ok=True)
            self.history.update_video(rid, video_path=None)
        return status

    def _to_youtube(self, rid: int, rec: dict, meta: dict, folder: Path, publish, result: Result | None) -> str:
        body = youtube.build_body(self.s, rec["title"], rec["description"] or "",
                                  json.loads(rec["tags"] or "[]"), meta.get("category_id", "27"),
                                  meta.get("language", self.s.language), publish,
                                  localizations=meta.get("localizations"),
                                  synthetic=meta.get("synthetic_media"))
        try:
            resp = youtube.upload(self.s, Path(rec["video_path"]), body)
        except youtube.QuotaExceeded:
            log.warning("YouTube refused the upload (quota or upload limit) — video #%d queued until midnight Pacific",
                        rid)
            self._refused_on = quota_day_start()
            self.history.update_video(rid, status="queued")
            if result:
                result.status = "queued"
            notify.send(self.s, "queued", title=rec["title"], detail="YouTube's upload limit reached")
            return "queued"
        except youtube.NotAuthorized:
            raise
        except Exception as e:
            log.error("Upload of #%d failed: %s", rid, e)
            self.history.update_video(rid, status="failed", error=str(e)[:500])
            if result:
                result.status, result.error = "upload-failed", str(e)
            notify.send(self.s, "failed", title=rec["title"], detail=f"upload failed: {redact(e)}")
            return "failed"
        vid = resp.get("id")
        if vid and self.s.upload_captions:
            lang = meta.get("language", self.s.language)
            youtube.upload_captions(self.s, vid, folder / "captions.srt", lang,
                                    LANGUAGES.get(lang.split("-")[0], lang))
        status = "scheduled" if publish else "uploaded"
        publish_iso = youtube.to_rfc3339(publish) if publish else None
        self.history.update_video(rid, status=status, youtube_id=vid, uploaded_at=now_iso(), publish_at=publish_iso,
                                  error=None)
        when = f", goes public {publish.strftime('%a %d %b %H:%M %Z')}" if publish else ""
        # The privacy status YouTube actually applied (not the one we asked for) - run-maker.ps1 reads this.
        actual = ((resp.get("status") or {}).get("privacyStatus") or "unknown").lower()
        log.info("%s (%s): https://youtube.com/shorts/%s%s", status.capitalize(), actual, vid, when)
        wanted = body["status"]["privacyStatus"]
        if actual != wanted:
            log.warning("ALERT: YouTube reports privacy %r, but %r was requested for %s", actual, wanted, vid)
        notify.send(self.s, status, title=rec["title"], url=f"https://youtube.com/shorts/{vid}",
                    detail=f"public {publish.strftime('%a %d %b %H:%M %Z')}" if publish else "")
        if result:
            result.status, result.youtube_id, result.publish_at = status, vid, publish_iso
        return status

    def flush_queue(self, include_rendered: bool = False) -> int:
        statuses = ("queued", "rendered") if include_rendered else ("queued",)
        done = 0
        for rec in self.history.pending_uploads(statuses):
            if self.quota_left() <= 0:
                break
            if self.upload_record(rec["id"]) in ("uploaded", "scheduled"):
                done += 1
        return done

    def _resolve_place_for_backfill(self, row: dict) -> tuple[str, str]:
        """Best resolved place for an existing row, and how it was found: the video's saved Wikipedia
        source_url, else the LLM resolving from its title/topic/script, else a simple heuristic."""
        folder = row.get("folder")
        title = (row.get("title") or "").strip()
        topic = (row.get("topic") or "").strip()
        narration, meta = "", {}
        if folder:
            try:
                meta = json.loads((Path(folder) / "metadata.json").read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            try:
                sj = json.loads((Path(folder) / "script.json").read_text(encoding="utf-8"))
                narration = " ".join(str(s.get("narration", "")) for s in (sj.get("scenes") or [])[:3])
                topic = topic or str(sj.get("topic", ""))
                title = title or str(sj.get("title", ""))
            except Exception:
                pass
        # 1. The Wikipedia article the video was grounded in IS its resolved place.
        m = re.search(r"/wiki/([^?#]+)", str(meta.get("source_url") or ""))
        if m:
            from urllib.parse import unquote
            return unquote(m.group(1)).replace("_", " ").strip(), "source_url"
        # 2. Resolve from the title/topic, exactly as production does. When the LLM runs and finds no single
        #    place, trust that (don't let the heuristic invent one from a non-place title like "Ostrich Eyes:").
        if self.llm is not None:
            try:
                place, country = resolve_place(self.llm, title, topic, narration)
                if place:
                    return ", ".join(x for x in (place, country) if x), "llm"
                return "", "unresolved"
            except Exception as e:
                log.warning("Backfill resolve failed for #%s: %s", row.get("id"), redact(e))
                # fall through to the heuristic only when the LLM could not be consulted
        # 3. Heuristic fallback (LLM offline or errored): a "Place, Country" topic, or the title's lead phrase.
        head = topic.split(":")[0].strip()
        if "," in head and not head.lower().endswith("in asia"):
            return head, "topic"
        lead = title.split(":")[0].strip()
        if ":" in title and lead and lead[0].isupper() and len(lead.split()) <= 4:
            return lead, "title"
        return "", "unresolved"

    def backfill_places(self) -> list[dict]:
        """Fill resolved_place for every history row that lacks it, so the place de-dup covers everything
        already made. Returns a record per row touched: {id, title, place, via}."""
        out: list[dict] = []
        for row in self.history.videos_for_place_backfill():
            if (row.get("resolved_place") or "").strip():
                continue
            place, via = self._resolve_place_for_backfill(row)
            if place:
                self.history.update_video(row["id"], resolved_place=place)
            out.append({"id": row["id"], "title": row.get("title") or "", "place": place or None, "via": via})
        return out

    def delete(self, rid: int) -> bool:
        """Remove a video from the library and delete its folder (never touches YouTube)."""
        rec = self.history.get(rid)
        if not rec:
            return False
        folder = Path(rec["folder"]) if rec.get("folder") else None
        if folder and folder.is_dir() and folder.resolve().is_relative_to(self.s.out_path.resolve()):
            shutil.rmtree(folder, ignore_errors=True)
        self.history.delete_video(rid)
        return True

    # ------------------------------------------------------------------ autopilot
    def autopilot(self, *, count: int | None = None, once: bool = False, upload: bool | None = None,
                  topic: str | None = None, source: str | None = None) -> int:
        s = self.s
        upload = s.upload if upload is None else upload
        if upload and "youtube" in (s.publish_to or ["youtube"]):
            youtube.require_privacy(s)
        produced, batch, empty_batches = 0, 0, 0
        mode = "upload" if upload else "no-upload"
        _ = self.llm  # fail fast on LLM configuration problems
        log.info("Autopilot started (%s, batch %d, workers %d%s)", mode, s.batch_size, s.workers,
                 f", target {count}" if count else "")
        try:
            while True:
                batch += 1
                if s.learn_from_stats and time.time() - self._stats_synced > 12 * 3600:
                    analytics.sync_stats(s, self.history)
                    self._stats_synced = time.time()
                if upload:
                    self.flush_queue()
                    if self.quota_left() <= 0 and self.history.pending_uploads():
                        wait = seconds_until_quota_reset()
                        log.info("Upload limit reached and videos are queued; sleeping %.1fh until quota resets",
                                 wait / 3600)
                        time.sleep(wait)
                        continue
                n = s.batch_size if count is None else min(s.batch_size, count - produced)
                workers = min(s.workers, n)
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    # Parallel videos each get their own Studio: progress, timing and cancel state are per video.
                    makers = [self] if workers == 1 else [Studio(s) for _ in range(n)]
                    futs = [ex.submit(makers[i % len(makers)].make, topic, source=source, upload=upload)
                            for i in range(n)]
                    results = [f.result() for f in futs]
                ok = sum(r.ok for r in results)
                produced += ok
                log.info("Batch %d: %d/%d succeeded (total %d)", batch, ok, n, produced)
                empty_batches = empty_batches + 1 if ok == 0 else 0
                if once or (count is not None and produced >= count):
                    break
                if empty_batches >= 3:
                    log.error("Three batches in a row produced nothing — stopping. Check the log above.")
                    break
                if s.batch_delay:
                    log.info("Next batch in %ds", s.batch_delay)
                    time.sleep(s.batch_delay)
        except KeyboardInterrupt:
            log.info("Stopped by user.")
        return produced
