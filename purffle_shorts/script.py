"""AI scriptwriting: one LLM call returns the whole Short — hook, scenes with per-scene footage
queries, title, description, hashtags and tags — so everything describes the same video.

A second call, the Script Doctor, scores the draft for retention and rewrites what is weak. Scripts can
also be translated for multi-language channels, and two-speaker formats (dialogue, chat) carry a
speaker per scene so each line gets its own voice."""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from .config import Settings
from .utils import clean_narration, emphasis_key, strip_emoji, truncate_words

log = logging.getLogger("purffle")

LANGUAGES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese",
    "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "mr": "Marathi", "ur": "Urdu",
    "ar": "Arabic", "ru": "Russian", "ja": "Japanese", "ko": "Korean", "zh": "Chinese (Mandarin)",
    "id": "Indonesian", "tr": "Turkish", "nl": "Dutch", "pl": "Polish", "vi": "Vietnamese", "th": "Thai",
    "fil": "Filipino", "uk": "Ukrainian", "sv": "Swedish",
}

STYLES = {
    "facts": "Rapid-fire surprising facts about one specific subject, each one more surprising than the last.",
    "story": "A tight true story: a hook that opens a loop, rising tension, then a satisfying twist or payoff.",
    "history": "A story-driven mini-documentary about one real place: open on the concrete stakes, follow one "
               "human thread (the builders, a ruler, a rescue, a disappearance) to a turning point, and land a "
               "calm, reflective payoff. Cinematic and unhurried — a story, never a list of facts.",
    "place": "A story-driven portrait of one real place AS IT IS TODAY: open on what is at stake, then reveal "
             "what makes this place special — its setting and landscape, how it looks and feels, the life and "
             "culture around it, and any local legend — and land a calm, reflective payoff. Cinematic and "
             "unhurried, built only on what a visitor can actually see; no invented or dated history.",
    "listicle": "A top-3 countdown (number 3, number 2, number 1) where number 1 is the most surprising.",
    "myth": "Myth vs. fact: state a belief most people hold, then bust it with clear evidence.",
    "quiz": "Open with a question the viewer will try to answer, build suspense, reveal the answer at the end.",
    "motivational": "A punchy real-life micro-story or principle that ends with a memorable one-line takeaway.",
    "news": "Explain a current story neutrally: what happened, why it matters, what happens next.",
    "explainer": "Explain one idea so a 12-year-old gets it, using one vivid analogy.",
    "dialogue": "A fast back-and-forth between two people, A and B. A is curious or skeptical and asks; B "
                "answers with surprising, specific facts. The last line is a punchline.",
    "chat": "A text-message conversation between A and B that tells a gripping story in real time, with "
            "a twist near the end. Written exactly like real texts: short, casual, emotional.",
    "reddit": "A first-person story told like a viral Reddit post (a confession, an 'am I wrong?' or a 'today I "
              "messed up'). Scene 1 is the post's title, read aloud; the rest is the story in casual first "
              "person, building to a twist or an update at the end.",
}
MULTI_SPEAKER = {"dialogue", "chat"}
CARD_STYLES = {"reddit"}                  # single narrator, but the cast names the community and the poster
# Place-locked story formats: a calm, unhurried narration about one real place (60-90s, no CTA). "history"
# adds AI-illustrated past scenes; "place" is present-day only, real photos, for places without real history.
STORY_STYLES = {"history", "place"}
AUTO_STYLES = ["facts", "facts", "story", "story", "listicle", "myth", "quiz", "explainer"]
DEFAULT_CAST = {"dialogue": ["Alex", "Sam"], "chat": ["Unknown", "Me"], "reddit": ["r/stories", "u/throwaway"]}

# YouTube video category ids
CATEGORIES = {
    "education": "27", "science": "28", "entertainment": "24", "people": "22", "howto": "26",
    "news": "25", "gaming": "20", "autos": "2", "sports": "17", "travel": "19", "comedy": "23",
    "film": "1", "music": "10", "pets": "15",
}

SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "speaker": {"type": "string", "enum": ["A", "B"]},
        "narration": {"type": "string"},
        "search_query": {"type": "string"},
        "image_prompt": {"type": "string"},
        "historical": {"type": "boolean"},
        "emphasis": {"type": "array", "items": {"type": "string"}},
        "emoji": {"type": "string"},
    },
    "required": ["speaker", "narration", "search_query", "image_prompt", "historical", "emphasis", "emoji"],
    "additionalProperties": False,
}

SCRIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "title": {"type": "string"},
        "hook_text": {"type": "string"},
        "cast": {"type": "array", "items": {"type": "string"}},
        "scenes": {"type": "array", "items": SCENE_SCHEMA},
        "description": {"type": "string"},
        "hashtags": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "category": {"type": "string", "enum": list(CATEGORIES)},
    },
    "required": ["topic", "title", "hook_text", "cast", "scenes", "description", "hashtags", "tags", "category"],
    "additionalProperties": False,
}

# The Script Doctor grades six things separately (0-10 each); the retention score is their weighted sum.
# Separate, concrete questions give steadier and more explainable scores than one overall number.
RUBRIC = {
    "hook": (0.30, "the first line stops the scroll within 2 seconds (bold claim, question or surprise)"),
    "curiosity": (0.15, "open loops that make the viewer need the next line"),
    "pacing": (0.15, "no filler, no slow moment, every line moves forward"),
    "specificity": (0.15, "concrete names, numbers and details instead of vague statements"),
    "payoff": (0.15, "the ending delivers on the hook and lands a satisfying final beat"),
    "accuracy": (0.10, "every claim is well established (10 = no risk of a false or exaggerated claim)"),
}
RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "integer"} for k in RUBRIC},
    "required": list(RUBRIC),
    "additionalProperties": False,
}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "rubric": RUBRIC_SCHEMA,
        "issues": {"type": "array", "items": {"type": "string"}},
        "script": SCRIPT_SCHEMA,
    },
    "required": ["rubric", "issues", "script"],
    "additionalProperties": False,
}
SCORE_SCHEMA = {
    "type": "object",
    "properties": {"rubric": RUBRIC_SCHEMA, "issues": {"type": "array", "items": {"type": "string"}}},
    "required": ["rubric", "issues"],
    "additionalProperties": False,
}
REVIEW_TEMPERATURE = 0.2  # grading should be repeatable; writing stays creative

WORDS_PER_SECOND = 2.6
STORY_VOICE_WPS = 2.3      # the story narrator's measured pace (2.1-2.5 words a second over ten voice-overs)
MIN_RATE_WORDS = 60        # below this a voice-over is too short to measure the pace from


@dataclass
class Scene:
    narration: str
    search_query: str
    image_prompt: str = ""
    speaker: str = "A"
    historical: bool = False                           # True = a past scene (AI illustration), False = place today
    emphasis: list[str] = field(default_factory=list)  # words of the narration highlighted on screen
    emoji: str = ""                                    # one emoji popped in above the captions


@dataclass
class Script:
    topic: str
    title: str
    hook_text: str
    scenes: list[Scene]
    description: str
    hashtags: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    category: str = "education"
    style: str = "facts"
    language: str = "en"
    cast: list[str] = field(default_factory=list)
    score: int | None = None           # Script Doctor retention score (0-100) of this exact script
    review: list[str] = field(default_factory=list)  # what the Script Doctor found
    rubric: dict[str, int] = field(default_factory=dict)  # the sub-scores behind ``score`` (0-10 each)
    title_alternates: list[str] = field(default_factory=list)  # the other claim-checked titles, best first

    @property
    def narration(self) -> str:
        return " ".join(s.narration for s in self.scenes)

    @property
    def category_id(self) -> str:
        return CATEGORIES.get(self.category, "27")

    @property
    def multi_speaker(self) -> bool:
        return any(s.speaker == "B" for s in self.scenes)

    def speaker_name(self, speaker: str) -> str:
        i = 1 if speaker == "B" else 0
        return self.cast[i] if i < len(self.cast) else speaker

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Script:
        known = {f.name for f in fields(cls)}
        scene_keys = {f.name for f in fields(Scene)}
        d = {k: v for k, v in dict(d).items() if k in known}
        d["scenes"] = [Scene(**{k: v for k, v in s.items() if k in scene_keys}) for s in d.get("scenes", [])]
        return cls(**d)


def pick_style(settings: Settings, source: str) -> str:
    if settings.style in STYLES:
        return settings.style
    if source == "trending":
        return "news"
    if source in ("wikipedia", "rss"):
        return "history"
    if source == "reddit":
        return "story"
    return random.choice(AUTO_STYLES)


HISTORY_MIN_SECONDS = 50          # the story format targets ~50s (the middle of the 45-60s window)
HISTORY_RANGE = (45, 60)          # a history/place video must render within this many seconds


def effective_seconds(style: str, target_seconds: int) -> int:
    """The length actually written for a style. The story format targets ~75s (and never under 60), so it fits
    a mystery, a human thread, a turning point and a calm payoff even when the global target is tuned shorter."""
    return max(target_seconds, HISTORY_MIN_SECONDS) if style in STORY_STYLES else target_seconds


def scene_plan(style: str, target_seconds: int) -> tuple[int, int]:
    """(words, scenes) for a target length. Chat messages are short, so a chat has more of them."""
    target_seconds = effective_seconds(style, target_seconds)
    words = int(target_seconds * WORDS_PER_SECOND)
    if style in STORY_STYLES:
        return words, max(6, min(12, round(target_seconds / 8.0)))   # longer, cinematic beats
    if style == "chat":
        return words, max(6, min(18, round(target_seconds / 2.8)))
    if style == "dialogue":
        return words, max(6, min(14, round(target_seconds / 3.5)))
    if style == "reddit":
        return words, max(5, min(12, round(target_seconds / 4.5)))
    return words, max(4, min(10, round(target_seconds / 5.5)))


# Week 2 (Mogao Caves): every fact was right and the video still read like a Wikipedia list ("The site
# contains...", "the complex comprises..."). A story is the SAME true facts, chosen and ordered around one
# person the article names: setup -> turning point -> payoff.
STORY_SHAPE_RULE = (
    "- Tell it as a STORY, not an encyclopedia entry. Pick ONE human thread that the background itself "
    "describes: a person or group it names and what they did (who found, built, sealed, saved, sold or lost "
    "it). Order the facts SETUP (who, where, the situation) -> TURNING POINT (the moment everything changed) "
    "-> PAYOFF (what it cost or meant, and what is left today). The drama comes from that order and from "
    "strong plain words (sealed, broke open, carried off, vanished) - never from invented events, scenes, "
    "dialogue or details. Call each person exactly what the background calls them - its name and its title or "
    "role (\"the Taoist Wang Yuanlu\", never \"a monk\" unless it says monk): a wrong title fails the check and "
    "takes the sentence with it. If the background names nobody, follow the place itself through one change. Do NOT "
    "list several rulers, dates or battle details. ONLY what the background states; never invent names, "
    "dates, numbers or quotes.\n"
    "- Never encyclopedia phrasing: no \"the site contains\", \"comprises\", \"consists of\", \"is located\", "
    "\"is known for\", \"is home to\", \"features\", \"spanning\", \"overall\", \"notable\", \"a total of\". "
    "Say what happened, to whom, and when.\n"
    "- The TURNING POINT is an EVENT that happened to people - an attack, a fall, a survival, a discovery, a "
    "loss - never a birth, a founding date or an administrative fact (\"the planner was born here\" is not a "
    "story). Tell ONE event: name at most TWO years in the whole narration and never a list of years (not "
    "\"earthquakes in 1645, 1699, 1754 and 1796\" but \"earthquake after earthquake\").\n"
    "- At least 6 scenes of one or two short sentences each.\n")
# Week 4 (retention 60%, average view 0:23 down from 0:28): viewers left in the middle. A second hook near the 20th
# second, and never a run of background facts.
MIDDLE_RULE = (
    "- KEEP THE MIDDLE MOVING: about 20 seconds in (roughly words 40-60 of the narration) put a SECOND HOOK - "
    "a turn (\"But then ...\", \"Until ...\") or an open question (\"So why did ...?\") that makes the viewer "
    "stay for the answer. Never more than TWO sentences of background facts in a row: after two, an event "
    "happens, something changes, or a question is asked.\n")
# Week 2: the spoken opening, like the title, is a curiosity question or a contrast (see STAKES_RULE).
HOOK_LINE_RULE = (
    "- Scene 1 narration opens with a CURIOSITY QUESTION or a SURPRISING CONTRAST in one line (8-14 words, no "
    "greeting) with human stakes from the background - people, and what they survived, lost, risked or "
    "uncovered (\"How did one of history's richest cities vanish in months?\"). No year in it; never a birth, "
    "a founding date or an administrative fact.\n")
_ENCYCLOPEDIA_RE = re.compile(
    r"\b(the (?:site|complex|area|park|temple|caves?|monastery|fort|city|town|island) (?:contains?|comprises|"
    r"consists of|features|includes)|comprises|consists of|is (?:located|situated)|is known for|is home to|"
    r"spanning|overall(?=,)|is notable|notably|a total of|is (?:one of|among) the (?:largest|oldest|finest))\b", re.I)


def encyclopedia_phrases(text: str) -> list[str]:
    """The encyclopedia phrasings in ``text`` ("the site contains", "comprises"...), in order, de-duplicated."""
    return list(dict.fromkeys(m.group(0).lower() for m in _ENCYCLOPEDIA_RE.finditer(text or "")))


def _format_rules(style: str) -> str:
    if style == "history":
        return ("- speaker is always \"A\": one calm, cinematic narrator.\n"
                + HOOK_LINE_RULE + STORY_SHAPE_RULE + MIDDLE_RULE)
    if style == "place":
        return ("- speaker is always \"A\": one calm, cinematic narrator.\n"
                + HOOK_LINE_RULE +
                "- Reveal what makes THIS place special TODAY: its setting and landscape, how it looks and "
                "feels, the life and culture around it, and any local legend (say \"legend says\"). Do NOT "
                "narrate dated historical events, rulers, battles, dynasties or founding dates — describe the "
                "place a visitor sees now.\n" + MIDDLE_RULE)
    if style == "dialogue":
        return ("- Each scene is ONE line spoken by ONE person. Alternate speakers: A, B, A, B...\n"
                "- cast: two short first names, [name of A, name of B]. Nobody says their own name.\n")
    if style == "chat":
        return ("- Each scene is ONE text message (max 18 words) from A or B. Messages may be 1-3 words. "
                "Consecutive messages from the same person are fine.\n"
                "- cast: [contact name shown at the top of the chat (e.g. Mom, Unknown Number, Jake), \"Me\"]. "
                "B is \"Me\", the phone's owner.\n"
                "- No emojis. The story must be fiction that is clearly plausible, never about real people.\n")
    if style == "reddit":
        return ("- speaker is always \"A\": the poster, telling it in the first person.\n"
                "- Scene 1 narration is ONLY the post title: a first-person question or confession, max 16 words. "
                "Spell things out for the voice (\"Am I wrong for\", not \"AITA\"; no abbreviations like TIFU).\n"
                "- cast: [a fitting community name starting with r/ (e.g. r/confessions, r/pettyrevenge), "
                "a made-up username starting with u/]. hook_text is not shown for this format.\n"
                "- Fiction written like a real post: invent every person, never name real people. No emojis.\n")
    return "- speaker is always \"A\" (one narrator). cast: [\"Narrator\"].\n"


def build_prompt(subject: str, style: str, settings: Settings, avoid: list[str], context: str = "",
                 insights: str = "", keywords: str = "", place_title: bool = False) -> tuple[str, str]:
    """``place_title``: the video is about one real place whose name is put in front of the title and whose
    description is a one-line summary (see pipeline.place_title / place_description)."""
    lang = LANGUAGES.get(settings.language, settings.language)
    words, n_scenes = scene_plan(style, settings.target_seconds)
    eff = effective_seconds(style, settings.target_seconds)
    history = style == "history"
    story = style in STORY_STYLES
    ending = ("- The final scene answers the opening question, then ends with ONE short, open question to the "
              "viewer that invites a reply (e.g. \"Which lost city would you visit?\"). Never ask them to like, "
              "share, comment, subscribe or follow.\n"
              if story else
              "- The last scene lands the payoff, then a short call to action (max 8 words), e.g. asking viewers "
              "to comment or follow.\n")
    length_rule = ("- This is a 45-60 second video: write BETWEEN 125 and 150 words total, and never fewer than "
                   "125. Keep the middle tight — one turning point, no lists of rulers, names or battle details.\n"
                   if story else "")
    if history:
        visual_rules = (
            "- search_query: 2-5 English words naming the real present-day place or landmark of that scene (e.g. "
            "\"Hampi Virupaksha temple\", \"Vittala stone chariot\"), so a real photo of it can be found.\n"
            "- image_prompt: for a PAST scene, one vivid English sentence recreating that historical moment — the "
            "ordinary people (builders, traders, rulers, pilgrims), their clothing and the architecture as they "
            "were then. Describe only what is in the scene: people, buildings, landscape and hand-made objects of "
            "that period (tools of wood, stone and iron, cloth, baskets, clay pots, carts, boats). Never a map, "
            "flag, banner, document, sign, written text or any modern object, and nothing gory or funerary: no "
            "skeletons, corpses, blood, wounds, graves or burials - show living people at work, worship or "
            "travel. NEVER depict a god, goddess, deity or religious "
            "figure; a myth is told in the narration as \"legend says\" and shown with a real photo of the "
            "temple, so mark such a scene historical=false.\n"
            "- historical: true only for a scene of real PAST people/events we may illustrate; false for a scene "
            "of the place TODAY (ruins, landscape, what a visitor sees now) AND for any myth or any scene about a "
            "deity. Use a MIX, with real-place scenes first and last.\n")
    elif style == "place":
        visual_rules = (
            "- search_query: 2-5 English words naming the real present-day place, landmark or landscape of that "
            "scene (e.g. \"Pulga village Himachal\", \"Parvati valley pine forest\"), so a real photo of it can "
            "be found.\n"
            "- image_prompt: repeat the same present-day place words (no AI image is generated for this format).\n"
            "- historical: ALWAYS false for this format — every scene shows the place as it is today.\n")
    else:
        visual_rules = (
            "- search_query: 1-4 English words describing concrete, filmable stock footage for that scene (e.g. "
            "\"octopus underwater\", \"old library books\"). No abstract words.\n"
            "- image_prompt: one vivid English sentence for an AI image of that scene, no text or letters in the image.\n"
            "- historical: always false for this format.\n")
    history_rule = ("- Build the story from the place's history before 1900. Leave out wars, battles, killings and "
                    "deaths from 1900 on (the world wars, colonial-era and modern conflicts), even if the article "
                    "tells them; if the place is known mostly for one, tell an older story from the article.\n"
                    if story else "")
    title_rule = ("- title: max 60 characters, a curiosity question or contrast; the place's name may appear "
                  "naturally but never as a \"PLACE: fact\" label. No hashtags, no quotes."
                  if place_title else
                  "- title: max 60 characters, curiosity-driven but honest, no hashtags, no quotes.")
    if story:
        title_rule += ("\n" + STAKES_RULE)
    hook_rule = ("a curiosity question or surprising contrast with the same human stakes as the title (who "
                 "survived, lost, risked or uncovered what), from the background, with no year in it." if story else
                 "a bold claim or question that stops the scroll in under 2 seconds.")
    hook_text_rule = (": a short curiosity question or contrast with human stakes, no year, never a vague "
                      "mystery phrase" if story else "")
    description_rule = ("- description: ONE sentence summarising the video that names the place and its country. "
                        "No hashtags." if place_title else
                        "- description: 2-3 sentences plus one question that invites comments. No hashtags.")
    system = (
        "You are a top YouTube Shorts scriptwriter and editor. You write fast, factual, highly "
        "re-watchable vertical videos. You reply with a single JSON object and nothing else."
    )
    avoid_block = ""
    if avoid:
        avoid_block = "Do NOT repeat any of these recent videos:\n" + "\n".join(f"- {a}" for a in avoid[:40]) + "\n\n"
    ctx = f"Background information (use it, don't invent beyond it):\n{context.strip()}\n\n" if context else ""
    if story and context:
        ctx += ("Ground the story in that background ONLY: every factual claim — names, dates, numbers, events — "
                "must come from it. If a detail is a tradition or legend not stated there, say \"legend says\" "
                "or leave it out. Never invent a fact.\n"
                "EVERY sentence of the narration, the title and the hook are checked against that background "
                "afterwards, and a sentence that states anything it does not is DELETED. So build each sentence "
                "on one passage of the background and say only what that passage says, in your own plain words. "
                "Do NOT add weather, sounds, light, smells, feelings, motives, crowds, materials, tools or "
                "methods the background does not state. Do NOT turn something that \"can\" or \"may\" happen "
                "into something that did, or \"some\" into \"thousands\". The drama must come from the real "
                "facts: pick the most striking ones and tell them plainly. Write SHORT sentences, ONE fact "
                "each (max 18 words), so a deleted sentence never takes true facts with it.\n\n")
    ins = f"{insights.strip()}\n\n" if insights else ""
    ins += f"{keywords.strip()}\n\n" if keywords else ""
    user = f"""Write one YouTube Short.

Subject: {subject}
If the subject is broad, choose ONE specific, surprising, lesser-known topic inside it.
Format: {STYLES[style]}
Audience: {settings.audience}
Language: {lang} for narration, title, hook_text, cast and description. search_query and image_prompt are ALWAYS English.

{ctx}{ins}{avoid_block}Rules:
- Total narration about {words} words (~{eff} seconds spoken), split into about {n_scenes} scenes.
{length_rule}{_format_rules(style)}- Scene 1 is the hook: {hook_rule} Never "In this video", never a greeting.
- Every line earns its place: concrete details, numbers, names. Only well-established facts; no made-up statistics.
{history_rule}{ending}- Narration is spoken by a voice: no emojis, hashtags, labels, brackets or stage directions.
{visual_rules}- emphasis: the 1-2 words of that scene's narration that carry it (a number, a name, the surprising word), copied exactly as written there. They are highlighted on screen; use [] when nothing stands out.
- emoji: ONE emoji that fits that scene, popped up on screen above the captions (e.g. 🐙 for an octopus, 🤯 for a twist), or "" when none fits. Never put emoji in the narration.
{title_rule}
- hook_text: max 6 words shown on screen during the first seconds{hook_text_rule}.
{description_rule}
- hashtags: 3-5 relevant hashtags. tags: 8-15 search keywords.
- category: one of {", ".join(CATEGORIES)}.

Return JSON with keys: topic, title, hook_text, cast, scenes (array of {{speaker, narration, search_query, image_prompt, historical, emphasis, emoji}}), description, hashtags, tags, category."""
    return system, user


def _clean_tag(tag: str) -> str:
    return re.sub(r"[<>\"#]", "", strip_emoji(str(tag))).strip()


def _clean_hashtag(tag: str) -> str:
    t = re.sub(r"[^\w]", "", strip_emoji(str(tag)), flags=re.UNICODE)
    return f"#{t}" if t else ""


def _speaker(value) -> str:
    return "B" if str(value or "A").strip().upper().startswith("B") else "A"


def _handle(name: str, prefix: str) -> str:
    """'confessions' -> 'r/confessions'; spaces become underscores, as in real handles."""
    core = re.sub(r"^/?[ru]/", "", name.strip(), flags=re.I)
    core = re.sub(r"\s+", "_", core).strip("_/") or "anonymous"
    return prefix + core[:22]


_KEY_WORD = re.compile(r"\w", re.UNICODE)
_STOP = {"the", "and", "but", "for", "with", "that", "this", "was", "are", "you", "your", "its", "his", "her",
         "they", "them", "their", "from", "have", "has", "had", "not", "all", "can", "will", "just", "into"}


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF]")


def one_emoji(value) -> str:
    """The first emoji in ``value`` (with its variation selector, skin tone or zero-width-joined parts),
    or "" when there is none."""
    text = str(value or "").strip()
    m = _EMOJI.search(text)
    if not m:
        return ""
    out, i = m.group(), m.end()
    while i < len(text) and (text[i] in "\ufe0f\u200d" or "\U0001F3FB" <= text[i] <= "\U0001F3FF"
                             or (text[i - 1] == "\u200d" and _EMOJI.match(text[i]))):
        out += text[i]
        i += 1
    return out.rstrip("\u200d")


def _emphasis(value, narration: str, limit: int = 3) -> list[str]:
    """The LLM's emphasis words that really occur in the narration (so they can be found when the line is
    spoken), split into single words, without common little words."""
    spoken = {emphasis_key(w) for w in narration.split()}
    out: list[str] = []
    items = value if isinstance(value, list) else [value] if isinstance(value, str) else []
    for item in items:
        for w in str(item).split():
            k = emphasis_key(w)
            if k and _KEY_WORD.search(k) and k in spoken and k not in _STOP and k not in out:
                out.append(k)
    return out[:limit]


def normalize(data: dict, subject: str, style: str, language: str) -> Script:
    multi = style in MULTI_SPEAKER
    raw_scenes = data.get("scenes") or []
    scenes: list[Scene] = []
    for s in raw_scenes:
        if isinstance(s, str):
            s = {"narration": s}
        narration = clean_narration(str(s.get("narration", "")))
        if not narration:
            continue
        query = _clean_tag(s.get("search_query") or "") or subject
        scenes.append(Scene(narration=narration, search_query=truncate_words(query, 60),
                            image_prompt=str(s.get("image_prompt") or query).strip(),
                            speaker=_speaker(s.get("speaker")) if multi else "A",
                            historical=bool(s.get("historical")),
                            emphasis=_emphasis(s.get("emphasis"), narration), emoji=one_emoji(s.get("emoji"))))
    if not scenes:
        raise ValueError("script has no narration")
    if style in STORY_STYLES and scenes:
        # A story may end on an OPEN question to the viewer ("Which city would you visit?") but never on a
        # platform CTA ("like and subscribe"). Strip only the platform CTA the model tacked on — a trailing
        # clause (joined by ; , — or "and") and any whole platform-CTA sentence — leaving the open question.
        last = scenes[-1]
        text = _CTA_TAIL.sub("", last.narration).strip(" ;:,.—–-")
        kept = [p for p in re.split(r"(?<=[.!?])\s+", text) if p and not _PLATFORM_CTA.search(p)]
        cleaned = " ".join(kept).strip() or text
        if cleaned:
            if cleaned[-1] not in ".!?":
                cleaned += "."
            last.narration = clean_narration(cleaned)
    limit = 20 if style == "chat" else 12
    while len(scenes) > limit:  # merge the shortest same-speaker neighbours to keep cuts watchable
        pairs = [k for k in range(len(scenes) - 1) if scenes[k].speaker == scenes[k + 1].speaker]
        if not pairs:
            break
        i = min(pairs, key=lambda k: len(scenes[k].narration) + len(scenes[k + 1].narration))
        a, b = scenes[i], scenes.pop(i + 1)
        a.narration = f"{a.narration} {b.narration}"

    title = re.sub(r"#\w+", "", strip_emoji(str(data.get("title") or subject)))
    title = re.sub(r"[<>\"“”]", "", title).strip(" '-:")
    title = truncate_words(title or subject.title(), 60)   # keep titles under 60 characters

    hook = re.sub(r"[<>\"“”]", "", strip_emoji(str(data.get("hook_text") or ""))).strip()
    hook = truncate_words(hook, 48) if hook else truncate_words(title, 40)

    hashtags, seen = ["#shorts"], {"#shorts"}
    for h in data.get("hashtags") or []:
        h = _clean_hashtag(h)
        if h and h.lower() not in seen:
            seen.add(h.lower())
            hashtags.append(h)
    hashtags = hashtags[:6]

    tags, total, seen_t = [], 0, set()
    for t in list(data.get("tags") or []) + [subject, "shorts"]:
        t = truncate_words(_clean_tag(t), 60)
        cost = len(t) + (2 if " " in t else 0) + 1
        if t and t.lower() not in seen_t and total + cost <= 450:  # YouTube's tag limit is 500 chars
            seen_t.add(t.lower())
            tags.append(t)
            total += cost

    category = str(data.get("category") or "education").lower()
    if category not in CATEGORIES:
        category = "education"

    cast = [truncate_words(re.sub(r"[<>\"{}\[\]]", "", strip_emoji(str(c))).strip(), 24)
            for c in (data.get("cast") or []) if str(c).strip()]
    if multi or style in CARD_STYLES:
        defaults = DEFAULT_CAST[style]
        cast = (cast + defaults[len(cast):])[:2] if len(cast) < 2 else cast[:2]
        if style == "reddit":
            cast = [_handle(cast[0], "r/"), _handle(cast[1], "u/")]
    else:
        cast = []

    description = re.sub(r"(?<!\w)#\w+", "", strip_emoji(str(data.get("description") or ""))).strip()
    score = data.get("score")
    rubric = data.get("rubric") if isinstance(data.get("rubric"), dict) else {}
    return Script(
        topic=str(data.get("topic") or subject).strip(),
        title=title,
        hook_text=hook,
        scenes=scenes,
        description=description,
        hashtags=hashtags,
        tags=tags,
        category=category,
        style=style,
        language=language,
        cast=cast,
        score=int(score) if isinstance(score, (int, float)) else None,
        review=[str(x) for x in data.get("review") or []][:8],
        rubric={k: int(v) for k, v in rubric.items() if k in RUBRIC and isinstance(v, (int, float))},
    )


def word_count(text: str, language: str = "en") -> int:
    if language.split("-")[0] in ("zh", "ja"):
        return round(len(re.sub(r"\s", "", text)) / 2.2)  # ~characters per spoken "word" beat
    return len(text.split())


def write_script(llm, subject: str, settings: Settings, *, source: str = "niche",
                 avoid: list[str] | None = None, context: str = "", style: str | None = None,
                 insights: str = "", keywords: str = "", place_title: bool = False) -> Script:
    style = style if style in STYLES else pick_style(settings, source)
    if llm is None:
        return offline_script(subject, settings, style)
    system, user = build_prompt(subject, style, settings, avoid or [], context, insights, keywords, place_title)
    # The story format writes a longer script from a longer (grounded) prompt; reasoning models need extra
    # completion-token headroom or they hit the limit before closing the JSON.
    data = llm.complete_json(system, user, SCRIPT_SCHEMA, max_tokens=12000 if style in STORY_STYLES else 4000)
    script = normalize(data, subject, style, settings.language)
    log.info("Script (%s, %d words, %d scenes): %s", style, word_count(script.narration, settings.language),
             len(script.scenes), script.title)
    return script


def fit_story_length(llm, script: Script, seconds: float, lo: float = HISTORY_RANGE[0],
                     hi: float = HISTORY_RANGE[1], source: str = "") -> Script | None:
    """ONE rewrite of a story script whose voice-over ran ``seconds`` (outside ``lo``-``hi``): expanded or
    trimmed to the number of words that fills the middle of the window at the voice's REAL speaking rate.
    Same title, hook, scenes, facts. An expansion may add only facts stated in ``source`` (the article the
    story is grounded in). None if the rewrite failed (the caller then skips the video)."""
    n = word_count(script.narration, script.language)
    if not n or seconds <= 0:
        return None
    rate = n / seconds                                          # words per second, as actually spoken
    if n < MIN_RATE_WORDS:
        # A script the claim check cut down to a few words says little about the voice's pace: 19 words in
        # 7.2s gave 2.64 w/s, the rewrite was sized for that, and the 142-word result ran 63s. Use the
        # narrator's usual pace instead.
        rate = STORY_VOICE_WPS
    lo_w, hi_w = int(rate * (lo + 2)), int(rate * (hi - 2))     # a little inside the window
    if seconds < lo and source:
        # What is added is checked against the source afterwards and some of it may be deleted again, and the
        # pace varies by a few percent: aim for the middle of the window.
        lo_w, hi_w = int(rate * (lo + 5)), int(rate * (hi - 5))
    verb = "too short" if seconds < lo else "too long"
    log.info("Voice-over is %.1fs (%s for %g-%gs); rewriting once to %d-%d words", seconds, verb, lo, hi,
             lo_w, hi_w)
    try:
        return _resize_story(llm, script, script.topic, lo_w, hi_w,
                             f"{verb} (~{n} words, {seconds:.0f}s spoken; it must run {lo:g}-{hi:g}s)", source)
    except Exception as e:  # noqa: BLE001
        log.warning("Length rewrite failed (%s)", e)
        return None


def _resize_story(llm, script: Script, subject: str, lo_words: int, hi_words: int, why: str,
                  source: str = "") -> Script:
    """One targeted rewrite of the narration's LENGTH only, preserving title, hook, scene order, each
    scene's search_query/image_prompt/historical flag, and every stated fact (no invented specifics). To get
    longer it may only add facts stated in ``source``: "vivid detail" used to be asked for here, and with no
    source to draw on the model made it up."""
    # The existing sentences have already been checked against the source: they stay word for word, so the
    # second check only has to judge what is new. (A free rewrite reworded verified sentences, the re-check
    # dropped some of them, and the video ended up shorter than before.)
    if why.startswith("too short"):
        how = ("Keep EVERY existing sentence exactly as it is, word for word, in its scene. ADD new sentences "
               "to the scenes where they fit: each new sentence is short (max 18 words) and states ONE fact "
               + ("that the SOURCE below states and the draft does not tell yet (what happened, who, when, how "
                  "big), in plain words" if source else
                  "that the draft already implies, adding no new facts")
               + ". Each new sentence moves the SAME story on - the person or event the draft follows, in "
                 "setup -> turning point -> payoff order - and is told as something that happened, in your own "
                 "words. Say MORE about the SAME event: never start a new event, and never bring in other "
                 "people, periods or places. Never copy the source's wording and never describe like an "
                 "encyclopedia (no \"the "
                 "site contains\", \"comprises\", \"consists of\", \"spanning\", \"overall\", \"is known for\")")
    else:
        how = ("Shorten it by DELETING whole sentences or side clauses (repetition and side details first). "
               "Do NOT reword the sentences that stay")
    system = ("You are a top YouTube Shorts scriptwriter and editor. You reply with a single JSON object "
              "and nothing else.")
    user = (
        f"This {script.style} Short script is {why}. Change the NARRATION of the scenes so the whole script "
        f"is BETWEEN {lo_words} and {hi_words} words. {how}. "
        f"Keep the SAME title, hook_text, the SAME number of scenes and "
        f"their order, and each scene's search_query, image_prompt and historical flag unchanged. Do NOT invent "
        f"names, dates, numbers, events, weather, feelings or motives: every sentence is checked against the "
        f"source afterwards and an unsupported one is deleted. Keep the ending as ONE short, "
        f"open question to the viewer. Reply with the same JSON shape.\n\n"
        f"Draft:\n{json.dumps(script.to_dict(), ensure_ascii=False)}"
        + (f"\n\nSOURCE:\n{source}" if source else ""))
    data = llm.complete_json(system, user, SCRIPT_SCHEMA, max_tokens=12000)
    merged = script.to_dict()                       # keep tags, hashtags, description, category, topic
    if data.get("scenes"):
        merged["scenes"] = data["scenes"]
    out = normalize(merged, subject, script.style, script.language)
    out.score, out.review, out.rubric = script.score, script.review, script.rubric
    return out


# ---------------------------------------------------------------------------------- curiosity headlines (#3, week 2)
# Week 1: concrete stakes beat vague mystery words. Week 2: dry date statements ("VIGAN: Juan de Salcedo Founded
# City 1572") got 50-150 views while the best titles ever were curiosity QUESTIONS with human stakes - "How did
# one of history's richest cities vanish in months?" (1.1K), "How did one villager's roof survive massive
# snow?" (454). So the title, the on-screen hook and the spoken opening are a curiosity question or a
# surprising contrast about people - who survived, lost, risked or uncovered what - with no years and no
# "PLACE: fact" label. Everything they take for granted is still checked against the article (factcheck).
STAKES_RULE = (
    "  It must stand ALONE: never start with It, This, That, They, He, She, Also, However, And, But or Later, "
    "and name the PLACE (its own name, not just \"the mosque\") or a person; LEAD with the place or the event, "
    "never with an obscure person's name (\"Mandu falls to a spy's betrayal\", not \"King X meets Y\"). "
    "It may be a QUESTION or a STATEMENT. Lead with the most concrete DRAMATIC EVENT in the background (a "
    "disaster, war, siege, betrayal, rescue, disappearance, curse) or a specific NAMED PERSON, never a generic "
    "noun (\"a monarch\", \"a jungle castle\"); a statement is the event itself (\"A 7.2 magnitude earthquake "
    "struck Bohol\"). Never a heritage designation (UNESCO, World Heritage), \"still stands\" or a founding "
    "fact. It must be a CURIOSITY QUESTION, a SURPRISING CONTRAST or such an event, with HUMAN STAKES taken "
    "from the background: "
    "people, and what they survived, lost, risked, hid or uncovered (e.g. \"How did one of history's richest "
    "cities vanish in months?\", \"How did one villager's roof survive massive snow?\", \"Why did a whole "
    "city build its houses on water?\"). NO years or dates in it (no \"1572\", no \"7th-century\"). Never the "
    "\"PLACE: fact\" format; the place's name may appear naturally. Never a birth, a founding date or an "
    "administrative fact as the hook. Whatever the question takes for granted must be stated by the "
    "background: it is checked, and an unsupported one is rejected. Never vague filler words: mystery, secret, "
    "hidden, echoes, whispers, untold, forgotten, legend, \"what happened?\".")
_VAGUE_RE = re.compile(r"\b(myster(?:y|ies|ious)|secrets?|secretly|hidden|echo(?:es|ing)?|whisper\w*|untold|"
                       r"unknown|enigma\w*|legend(?:s|ary)?|forgotten|lost to time|you won'?t believe|"
                       r"what happened|vanished overnight|stand(?:s)? untouched|truth about)\b", re.I)
_CONCRETE_RE = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|hundred|thousand|"
                          r"million|dozens?|centur(?:y|ies)|richest|largest|biggest|oldest|first|last|only|"
                          r"tallest|longest|deepest|highest|greatest|fastest|months?|weeks?|days?|years?)\b", re.I)
# A year or dated period: "1572", "366 CE", "AD 800", "7th-century", "the 1860s"
YEAR_RE = re.compile(r"\b(?:1\d{3}|20\d{2}|[1-9]\d{0,2}\s*(?:CE|BCE|AD|BC))s?\b|\bAD\s*\d{1,4}\b|"
                     r"\b\d{1,2}(?:st|nd|rd|th)[\s‑-]*centur(?:y|ies)\b", re.I)
_LABEL_RE = re.compile(r"^\s*[A-Z][A-Z0-9'’ .&-]{2,}:\s")          # "VIGAN: ..." / "KOTA KUALA: ..."
_CONTRAST_RE = re.compile(r"\b(but|yet|while|only|still|even|instead|never|without|outlived|outlasted|against|"
                          r"despite|whole|every)\b", re.I)
_STAKES_RE = re.compile(
    r"\b(surviv\w*|vanish\w*|disappear\w*|lost|lose|loses|fell|fall|fallen|sacked|burn\w*|destroy\w*|ruin\w*|"
    r"abandon\w*|fled|flee\w*|escap\w*|hid|hide|hiding|buried|sealed|uncover\w*|discover\w*|found|saved|rescu\w*|"
    r"risk\w*|stol\w*|carried off|died|die|kill\w*|conquer\w*|besieg\w*|invad\w*|attack\w*|defend\w*|built|"
    r"carv\w*|dug|walled|guard\w*|swallow\w*|drown\w*|flood\w*|quake|earthquake|storm|fire|richest|people|"
    r"build|homes?|houses?|lived|gone|left|stood|stand|stands|"
    r"villagers?|monks?|priests?|kings?|queens?|emperors?|sultans?|soldiers?|traders?|families|who|whose)\b",
    re.I)
_DRY_RE = re.compile(r"\b(was born|born|founded|founding|established|became (?:the )?(?:capital|district|"
                     r"municipality|seat)|administrative|incorporated|gazetted|declared a)\b", re.I)


# Week 3 analytics: the best title was a concrete dramatic EVENT stated outright ("A 7.2 magnitude earthquake
# struck Bohol": 401 views, 69% stayed); the worst were dull fallbacks ("UNESCO declared the ruins a World
# Heritage Site": 59, "Gurjari Mahal still stands": 50); vague subjects ("a monarch", "a jungle castle") sat
# mid-pack. So a title may be a question OR a statement, candidates are ranked by a dramatic event or a named
# person, and a designation, "still stands" or a founding fact is never a headline.
_EVENT_RE = re.compile(
    r"\b(earthquakes?|quakes?|tsunamis?|floods?|flooded|fires?|burn(?:ed|t|ing)?|eruptions?|erupted|storms?|"
    r"typhoons?|cyclones?|famine|plague|epidemic|collaps\w*|destroy\w*|devastat\w*|struck|"
    r"wars?|battles?|sieges?|besieg\w*|invad\w*|invasions?|attack\w*|raid\w*|sack(?:ed|ing)?|conquer\w*|"
    r"massacres?|slaughter\w*|assassinat\w*|murder\w*|executed|beheaded|"
    r"betray\w*|treachery|treason|rebel\w*|revolts?|uprising|mutin\w*|coup|"
    r"rescu\w*|surviv\w*|escap\w*|fled|flee\w*|smuggl\w*|stol\w*|"
    r"disappear\w*|vanish\w*|abandon\w*|buried|swallowed|drown\w*|"
    r"curses?|cursed|haunt\w*|exiled|imprison\w*|trapped|ambush\w*|poison\w*|"
    r"loses|lost|died|death)\b", re.I)
# A specific named person: two capitalised words in a row ("Kellie-Smith" counts as one), not after a full stop.
_NAMED_PERSON_RE = re.compile(
    r"(?<![.!?]\s)(?<!^)\b(?:(?:King|Queen|Emperor|Sultan|Rajah|Raja|Maharaja|Prince|Princess|General|Admiral|"
    r"Captain|Sir|Lord|Lady|Saint|St\.?|Dr\.?)\s+[A-Z][\w'’-]+(?:\s+[A-Z][\w'’-]+)?|"
    r"[A-Z][a-z]+[\w'’-]*\s+(?:de |van |von |bin |ibn |al-)?[A-Z][a-z]+[\w'’-]*)\b")
_GENERIC_SUBJECT_RE = re.compile(
    r"\b(?:an?|the|one)\s+(?:monarch|king|ruler|noble|man|woman|jungle castle|castle|temple|ruins?|"
    r"old (?:fort|castle|temple)|ancient (?:city|temple|fort)|local|villager)\b", re.I)
# Never a headline: a heritage designation, "still stands", or a founding fact.
DESIGNATION_RE = re.compile(
    r"\b(?:unesco|world heritage|heritage (?:site|list|status|listing)|heritage[- ]listed|national (?:monument|"
    r"heritage|treasure)|declared (?:a |an |the )?(?:[\w-]+ ){0,4}(?:site|monument|heritage)|inscribed|"
    r"listed as|still (?:stands?|standing|survives?|remains?|exists?)|stands? (?:today|to this day|still)|"
    r"survives? today|today(?:,)? (?:it )?(?:stands|remains|is)|was (?:founded|established|built|constructed|"
    r"erected|completed)|were (?:founded|established|built|constructed)|founded (?:by|in)|established (?:by|in)|"
    r"built (?:by|in|for)|construction (?:began|started)|began construction|its founding|the founding)\b", re.I)


# Nov 30: the fallback title went out as "It also protected the sacred remains of Ngawang Namgyal" - a sentence cut
# from the middle of the story. A title or on-screen hook is read on its own: it must not start with a pronoun or
# a connector, and it must name the place or a person.
_DETACHED_RE = re.compile(
    r"^\W*(?:it|its|this|that|these|those|they|them|their|he|she|his|her|also|however|and|but|later|then|"
    r"meanwhile|moreover|furthermore|thus|so)\b", re.I)
_LEAD_CONNECTOR_RE = re.compile(r"^\W*(?:(?:also|however|and|but|later|then|meanwhile|moreover|furthermore|thus|so)"
                                r"\b[\s,]*)+", re.I)
_NOT_A_NAME = {"a", "an", "the", "why", "how", "what", "who", "whom", "whose", "when", "where", "which", "did", "do",
               "does", "is", "was", "were", "are", "can", "could", "would", "will", "after", "before", "today",
               "once", "every", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}


def detached_reason(text: str) -> str:
    """Why ``text`` cannot stand alone as a title or hook - it starts with a pronoun or a connector - or ""."""
    m = _DETACHED_RE.match(text or "")
    return f"starts with {m.group(0).strip(' ,.-').lower()!r}, a fragment that needs the sentence before it" if m else ""


_DEMONYM_SUFFIX_RE = re.compile(r"(?:ish|ese|ian|ans?|ic|i)$", re.I)
_ETHNONYMS = {"uzbek", "tajik", "kazakh", "kyrgyz", "turkmen", "mongol", "thai", "khmer", "lao", "hmong", "tamil",
              "bengali", "punjabi", "pashtun", "uighur", "uyghur", "han", "manchu", "malay", "javanese", "balinese",
              "tibetan", "persian", "arab", "turkic", "perso", "turkish", "mughal", "sino", "indo", "afghan", "sikh", "hindu",
              "buddhist", "muslim", "russian", "chinese", "japanese", "korean", "indian", "burmese", "nepali",
              "sinhalese", "dutch", "portuguese", "spanish", "french", "british", "english", "german", "ottoman",
              "timurid", "tatar", "kurdish", "pakistani", "vietnamese", "filipino", "cham", "shan", "karen"}


def _is_demonym_compound(word: str) -> bool:
    """"Russian-Uzbek", "Indo-Islamic", "Sino-Tibetan": a hyphenated adjective of peoples, not a person's
    double-barrelled surname (Dec 12: it counted as a person, so "Mixed Russian-Uzbek interiors" 'named a person'
    and went out as the whole title, with no place name)."""
    parts = [p.lower() for p in word.split("-") if p]
    return len(parts) >= 2 and all(p in _ETHNONYMS or bool(_DEMONYM_SUFFIX_RE.search(p)) for p in parts)


def _is_demonym(word: str) -> bool:
    """A people's adjective ("Russian", "Uzbek", "Scottish") or a hyphenated compound of them: not a name."""
    w = word.lower().strip("-")
    return w in _ETHNONYMS or bool(re.search(r"(?:ish|ese|ian|ans?)$", w)) or _is_demonym_compound(word)


def names_a_person(text: str) -> bool:
    """True when ``text`` names a person: two capitalised words in a row ("Ngawang Namgyal", "King Rama"), a
    capitalised word after the first ("... Kellie-Smith ..."), or a hyphenated surname. The first word of a
    sentence-case headline is capitalised anyway and does not count; nor does a demonym ("Scottish")."""
    if _title_case(text):
        return False                      # Title Case capitalises everything: it names no one
    words = re.findall(r"[A-Z][\w'’-]*", text or "")
    toks = (text or "").split()
    first = toks[0].strip("\"'“”‘’") if toks else ""
    if re.search(r"\b[A-Z][a-z][\w'’-]*\s+(?:(?:de|van|von|bin|ibn|al-|of)\s+)?[A-Z][a-z][\w'’-]*", text or ""):
        pair = re.findall(r"\b[A-Z][a-z][\w'’-]*\s+(?:(?:de|van|von|bin|ibn|al-|of)\s+)?[A-Z][a-z][\w'’-]*", text)
        if any(p.split()[0].lower() not in _NOT_A_NAME and not _is_demonym(p.split()[-1]) for p in pair):
            return True
    for w in words:
        if (w == first or w.lower() in _NOT_A_NAME or not re.fullmatch(r"[A-Z][a-z][\w'’-]*", w)
                or re.search(r"(?:ish|ese|ian|ans?)$", w) or _is_demonym_compound(w)):
            continue
        if re.fullmatch(r"[A-Z][a-z]+-[A-Z][a-z]+", w) or text.find(w) > 0:
            return True
    return False


def names_reason(text: str, names) -> str:
    """"" when ``text`` names the place (one of its distinctive words ``names``) or a person, else why not."""
    if not names:
        return ""
    have = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'’-]+", text or "")}
    if have & {n.lower() for n in names} or names_a_person(text):
        return ""
    return "names neither the place nor a person"


GENERIC_PLACE_WORDS = {
    "mosque", "masjid", "fort", "fortress", "temple", "castle", "palace", "tower", "church", "cathedral", "monastery",
    "gompa", "dzong", "stupa", "shrine", "pagoda", "citadel", "cave", "caves", "park", "island", "islands", "valley",
    "town", "city", "village", "ruins", "wall", "walls", "gate", "bridge", "lake", "river", "mountain", "mountains",
    "beach", "bay", "old", "new", "great", "ancient", "historic", "heritage", "national", "royal", "sacred", "holy",
    "ancient", "complex", "site", "area", "district", "province", "region", "kingdom", "empire", "dynasty", "hill",
    "hills", "fortified", "archaeological", "cultural", "landscape", "monument", "monuments", "museum", "market"}


def _title_case(text: str) -> bool:
    """True for a Title Case headline ("Coral Minaret Stands Beside Cemetery"), where capitals say nothing about
    names: most of its longer words are capitalised."""
    content = [w for w in re.findall(r"[A-Za-z][\w'’-]*", text or "") if len(w) > 3]
    return len(content) >= 4 and sum(w[0].isupper() for w in content) / len(content) >= 0.6


_HONORIFIC_START_RE = re.compile(
    r"^\W*(?:King|Queen|Emperor|Empress|Sultan|Rajah|Raja|Maharaja|Prince|Princess|General|Admiral|Captain|Sir|"
    r"Lord|Lady|Saint|St\.?|Dr\.?|Khan|Shah|Tsar)\s+([A-Z][\w'’-]+)")


def starts_with_person(text: str, names=None) -> bool:
    """True when a title opens with a person's name ("King Devanampiyatissa Meets Mahinda", "Ngawang Namgyal
    built ...", "Kellie-Smith died ...") - the viewer has never heard of them. A word of the place's own name
    (``names``) is not a person: "Punakha Dzong also protected ..." leads with the place."""
    have = {n.lower() for n in (names or ())}
    m = _HONORIFIC_START_RE.match(text or "")
    if m:
        return m.group(1).lower() not in have
    if _title_case(text):
        return False
    m = re.match(r"^\W*([A-Z][a-z][\w'’-]*)(?:\s+(?:(?:de|van|von|bin|ibn|of)\s+)?([A-Z][a-z][\w'’-]*))?", text or "")
    if not m:
        return False
    first, second = m.group(1), m.group(2)
    if first.lower() in _NOT_A_NAME or first.lower() in have or re.search(r"(?:ish|ese|ian|ans?)$", first):
        return False
    if re.match(r"^\W*[A-Z][a-z]+-[A-Z][a-z]+", text or ""):
        return True                                                      # a hyphenated surname: "Kellie-Smith"
    return bool(second) and second.lower() not in have and second.lower() not in _NOT_A_NAME


def name_tokens(*phrases: str) -> frozenset[str]:
    """The distinctive words of a place's names ("Punakha Dzong, Bhutan" -> punakha, dzong, bhutan)."""
    words = {w.lower() for p in phrases for w in re.findall(r"[A-Za-z][A-Za-z'’-]+", p or "") if len(w) > 3}
    # A generic word is not a name: "Mosque survived centuries?" does not name the Old Friday Mosque (week 4).
    distinctive = words - GENERIC_PLACE_WORDS - {"national", "park"}
    return frozenset(distinctive or words)


def standalone_rewrite(sentence: str, place: str) -> str:
    """A narration sentence as a title that stands alone: leading connectors ("Also", "Later", "But") are dropped
    and a leading "It" or "Its" becomes the place's name, so "It also protected the sacred remains of
    Ngawang Namgyal" is "Punakha Dzong also protected the sacred remains of Ngawang Namgyal". "" when that
    cannot be done without guessing who "he", "she", "they", "this" or "that" is. A sentence that then names neither the place nor
    a person gets the place put on the end ("An earthquake destroyed the city" -> "... the city in Nisa")."""
    s = _LEAD_CONNECTOR_RE.sub("", (sentence or "").strip()).strip()
    if not s:
        return ""
    if re.match(r"^(this|that)\b", s, re.I):
        return ""                                   # "this fortress", "that year": who or what, we cannot say
    m = re.match(r"^it\b\s*", s, re.I)
    if m:
        if not place:
            return ""
        s = f"{place} {s[m.end():]}"
    else:
        m = re.match(r"^its\b\s*", s, re.I)
        if m:
            if not place:
                return ""
            s = f"{place}'s {s[m.end():]}"
    if detached_reason(s):
        return ""
    if place and names_reason(s, name_tokens(place)):
        s = f"{s.rstrip('.')} in {place}"
    return s[:1].upper() + s[1:]


# Dec 12-14: "Puning's GDP Reached 61.358 Billion RMB" went out as a headline. Economic and statistical facts are
# not a story: no GDP, billions, percentages, revenue or populations as the headline.
_ECONOMIC_RE = re.compile(
    r"\bGDP\b|gross domestic|\bbillions?\b|\btrillions?\b|\d\s?%|\bper ?cent\b|\bpercent(?:age)?\b|\brevenues?\b|"
    r"\bper capita\b|\bRMB\b|\byuan\b|[$€£¥₹]\s?\d|\b(?:population|economy|economic output|exports?|imports?|"
    r"unemployment|inflation|tax(?:es)? revenue|market share)\b", re.I)


def economic_reason(text: str) -> str:
    """Why a headline is an economic or statistical fact (GDP, billions, a percentage, a population), or ""."""
    m = _ECONOMIC_RE.search(text or "")
    return f"an economic or statistical fact ({m.group(0)!r}) is not a story" if m else ""


PLACE_FIRST_CHARS = 40
PLACE_FIRST_BONUS = 4.0           # more than a named person paired with an event (2.5)


def place_first(text: str, names) -> bool:
    """True when the place's name (one of its distinctive words ``names``) appears in the first 40 characters."""
    head = {re.sub(r"['’]s?$", "", w.lower()) for w in re.findall(r"[A-Za-z][A-Za-z'’-]+", (text or "")[:PLACE_FIRST_CHARS])}
    return bool(head & {n.lower() for n in (names or ())})


CLOSING_MAX_SECONDS = 3.0


def add_closing(script: Script, line: str) -> Script:
    """A place story ends on the fixed ``line`` ("Follow for a hidden place in Asia every day."): appended to the
    LAST scene's narration, so it is voiced, captioned and keeps that scene's picture. Only story styles, only
    once. Added after the claim check (which would drop it as not factual)."""
    if not line or script.style not in STORY_STYLES or not script.scenes:
        return script
    last = script.scenes[-1]
    if last.narration.rstrip().endswith(line):
        return script
    return replace(script, scenes=[*script.scenes[:-1], replace(last, narration=f"{last.narration.rstrip()} {line}")])


def strip_closing(script: Script, line: str) -> Script:
    """``script`` without the closing line (so a length rewrite and the claim check never see it)."""
    if not line or not script.scenes or not script.scenes[-1].narration.rstrip().endswith(line):
        return script
    last = script.scenes[-1]
    text = last.narration.rstrip()[: -len(line)].rstrip()
    return replace(script, scenes=[*script.scenes[:-1], replace(last, narration=text)])


def headline_score(text: str, names=None) -> float:
    """How strong a headline is, for ranking candidates: a concrete dramatic event (disaster, war, betrayal,
    rescue, disappearance) first, a named person only when paired with such an event, human stakes third;
    generic subjects ("a monarch", "a jungle castle") and dry or designation facts count against it. With
    ``names`` (the place's distinctive words), a title that OPENS with an obscure person's name loses points:
    lead with the place or the event ("Mandu falls to a spy's betrayal", not "King X Meets Y")."""
    text = (text or "").strip()
    events = len(_EVENT_RE.findall(text))
    score = 3.0 * min(2, events)
    if events and _NAMED_PERSON_RE.search(text):
        score += 2.5                       # a named person counts only paired with a dramatic event (week 4)
    score += 0.5 * min(3, len(_STAKES_RE.findall(text)))
    if re.search(r"\d", text):
        score += 0.5                                        # a concrete figure ("7.2 magnitude", "70 craftsmen")
    if _GENERIC_SUBJECT_RE.search(text):
        score -= 1.5
    if names and starts_with_person(text, names):
        score -= 4.0
    if names and place_first(text, names):
        score += PLACE_FIRST_BONUS      # week 6: the top videos open with the place; the weak ones with a person
    if _DRY_RE.search(text) or DESIGNATION_RE.search(text) or _ECONOMIC_RE.search(text):
        score -= 6.0
    return score


def vague_hook_reason(text: str, kind: str = "title", names=None) -> str:
    """Why a title, on-screen hook or spoken opening falls short of a curiosity headline, or "".
    ``kind``: "title" | "hook_text" | "opening" - years and the "PLACE: fact" label are banned from the title
    and the hook; all three must ask a question or set up a contrast, with human stakes. A title or hook
    must also stand alone: no pronoun or connector first ("It also protected ..."), and - when ``names`` (the
    place's distinctive words) is given - it names the place or a person."""
    text = (text or "").strip()
    if not text:
        return ""
    if kind in ("title", "hook_text"):
        d = detached_reason(text) or names_reason(text, names)
        if d:
            return d
    if kind == "title" and names and starts_with_person(text, names):
        return "opens with a person's name; lead with the place or the event"
    m = _VAGUE_RE.search(text)
    if m:
        return f"vague word {m.group(0)!r}"
    econ = economic_reason(text)
    if econ:
        return econ
    if kind in ("title", "hook_text"):
        y = YEAR_RE.search(text)
        if y:
            return f"a year in it ({y.group(0)!r})"
        if _LABEL_RE.search(text):
            return "the 'PLACE: fact' format"
    d = _DRY_RE.search(text)
    if d:
        return f"a birth, founding or administrative fact ({d.group(0)!r}) is not a story"
    if kind in ("title", "hook_text"):
        d = DESIGNATION_RE.search(text)
        if d:
            return f"a designation, \"still stands\" or founding fact ({d.group(0)!r}) is not a story"
    if not (text.rstrip().endswith("?") or _CONTRAST_RE.search(text)
            or _EVENT_RE.search(text) or _NAMED_PERSON_RE.search(text)):      # a dramatic STATEMENT is fine
        return "not a curiosity question, a contrast or a dramatic event"
    if not (_STAKES_RE.search(text) or _EVENT_RE.search(text)):
        return "no human stakes (who survived, lost, risked or uncovered what)"
    return ""


HOOK_SCHEMA = {"type": "object", "additionalProperties": False,
               "properties": {"title": {"type": "string"}, "hook_text": {"type": "string"},
                              "opening": {"type": "string"}},
               "required": ["title", "hook_text", "opening"]}


def _numbers(text: str) -> set[str]:
    """The numbers written with digits in ``text``, without thousands separators ("2,000" -> "2000")."""
    return {m.replace(",", "") for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")}


def ensure_concrete_hook(llm, script: Script, place_title: bool = False) -> Script:
    """A story script's title, on-screen hook and spoken opening must be curiosity questions or contrasts with
    human stakes (vague_hook_reason). If any falls short, ONE rewrite of the three from the script's own facts;
    a part that still falls short is kept as the better of the two and logged."""
    if script.style not in STORY_STYLES or not script.scenes:
        return script
    parts = {"title": script.title, "hook_text": script.hook_text, "opening": script.scenes[0].narration}
    weak = {k: vague_hook_reason(v, k) for k, v in parts.items()}
    if not any(weak.values()) or llm is None:
        return script
    log.info("Hook falls short (%s); rewriting it once as a curiosity question",
             "; ".join(f"{k}: {v}" for k, v in weak.items() if v))
    user = (
        "Rewrite the title, on-screen hook_text and spoken opening of this YouTube Short. Each must be a "
        "CURIOSITY QUESTION or a SURPRISING CONTRAST with HUMAN STAKES taken from the narration below - people, "
        "and what they survived, lost, risked, hid or uncovered (e.g. \"How did one of history's richest cities "
        "vanish in months?\", \"How did one villager's roof survive massive snow?\"). NO years or dates in the "
        "title or the hook_text. Never \"PLACE: fact\"; the place's name may appear naturally. Never build it "
        "on a birth, a founding date or an administrative fact - use the most dramatic EVENT the narration "
        "tells. Whatever a question takes for granted must be stated by the narration. Never vague words: "
        "mystery, secret, hidden, echoes, whispers, untold, forgotten, legend, unknown, \"what happened\". "
        "Do NOT invent facts. title: max 60 characters. hook_text: max 6 words. opening: one sentence that "
        "replaces the first line of the narration.\n\n"
        f"Current title: {script.title}\nCurrent hook_text: {script.hook_text}\n"
        f"Narration: {script.narration}")
    try:
        d = llm.complete_json("You are a top YouTube Shorts editor. Reply with strict JSON.", user, HOOK_SCHEMA,
                              max_tokens=1500, temperature=0.4)
    except Exception as e:  # noqa: BLE001
        log.warning("Hook rewrite failed (%s); keeping the original", e)
        return script
    new = {k: str((d or {}).get(k, "")).strip() for k in parts} if isinstance(d, dict) else {}
    # A number the narration does not state is an invented one (Mogao: "thousands" became "2,000 Manuscripts",
    # and the claim check then rejected the title and the hook, so the whole video was skipped).
    known = _numbers(script.narration)
    for k in list(new):
        made_up = _numbers(new[k]) - known
        if made_up:
            log.info("Hook rewrite: %s keeps its old wording (%s not in the narration)", k,
                     ", ".join(sorted(made_up)))
            new[k] = ""
    if new.get("title") and not vague_hook_reason(new["title"], "title"):
        script.title = truncate_words(re.sub(r"[<>\"“”]", "", strip_emoji(new["title"])).strip(" '-:"), 60)
    if new.get("hook_text") and not vague_hook_reason(new["hook_text"], "hook_text"):
        script.hook_text = truncate_words(re.sub(r"[<>\"“”]", "", strip_emoji(new["hook_text"])).strip(), 48)
    if new.get("opening") and not vague_hook_reason(new["opening"], "opening"):
        script.scenes[0].narration = clean_narration(new["opening"])
    still = [k for k in parts if vague_hook_reason({"title": script.title, "hook_text": script.hook_text,
                                                     "opening": script.scenes[0].narration}[k], k)]
    if still:
        log.warning("Hook still falls short after one rewrite: %s", ", ".join(still))
    return script


# ---------------------------------------------------------------------------------- one event, not a list of years
# San Agustin (Nov 15): "The stone edifice survived earthquakes in 1645, 1699, 1754, 1796, 1825, and 1852." - a
# list of years is not a story, and as one 11-second sentence it kept a single picture on screen that long.
MAX_YEARS = 2                    # distinct years a whole narration may name


def narration_years(script: Script) -> list[str]:
    """The distinct years/dated periods the narration names, in order."""
    return list(dict.fromkeys(m.group(0).strip() for m in YEAR_RE.finditer(script.narration)))


def ensure_one_event(llm, script: Script) -> Script:
    """A story naming more than MAX_YEARS years is rewritten ONCE around its one central event: the other dates
    go ("later", "a century on" only where the narration already implies it), lists of years become one
    phrase. Runs before the claim check, which judges the result. Unchanged if the rewrite fails or still lists
    years."""
    years = narration_years(script)
    if script.style not in STORY_STYLES or len(years) <= MAX_YEARS or llm is None:
        return script
    log.info("Narration names %d years (%s); rewriting it once around one event", len(years), ", ".join(years))
    user = (
        f"This {script.style} Short's narration names {len(years)} different years ({', '.join(years)}). A "
        "list of years is not a story. Rewrite the NARRATION of the scenes so it names AT MOST TWO years in "
        "total: keep the date of the ONE central event, drop the others, and turn any list of dates into one "
        "phrase (\"it survived earthquake after earthquake\"). Keep the SAME scenes in the same order, each "
        "scene's search_query, image_prompt and historical flag, and every other fact; add nothing new. Keep "
        "the closing question. Reply with the same JSON shape.\n\n"
        f"Draft:\n{json.dumps(script.to_dict(), ensure_ascii=False)}")
    try:
        data = llm.complete_json("You are a top YouTube Shorts editor. Reply with a single JSON object.", user,
                                 SCRIPT_SCHEMA, max_tokens=8000)
    except Exception as e:  # noqa: BLE001
        log.warning("Years rewrite failed (%s); keeping the narration", e)
        return script
    if not isinstance(data, dict) or not data.get("scenes"):
        return script
    merged = script.to_dict()
    merged["scenes"] = data["scenes"]
    out = normalize(merged, script.topic, script.style, script.language)
    out.score, out.review, out.rubric = script.score, script.review, script.rubric
    if len(narration_years(out)) > MAX_YEARS or len(out.scenes) < max(1, len(script.scenes) - 1):
        log.warning("Years rewrite still lists %d years; keeping the original", len(narration_years(out)))
        return script
    return out


# ---------------------------------------------------------------------------------- recent violence (#5)
_VIOLENCE_RE = re.compile(r"\b(killed|killing|kill|died|dies|deaths?|dead|deadly|massacres?|massacred|shot|shooting|"
                          r"bomb\w*|blasts?|explosions?|attacks?|attacked|protests?|protesters?|riots?|rioting|"
                          r"uprising|coup|crackdown|insurgen\w*|militants?|terror\w*|assassinat\w*|clashes|"
                          r"curfew|martyrs?|war|wars|genocide|executed|executions?|refugees?|casualties|"
                          r"violen(?:ce|t)|opened fire|opening fire|fired (?:on|at|into)|gunfire|slaughter\w*|"
                          r"wounded|earthquake killed|tragedy|tragedies)\b", re.I)
_RECENT_RE = re.compile(r"\b(19\d\d|20\d\d)s?\b|\b(recent(?:ly)?|last year|this year|nowadays|today'?s)\b",
                        re.I)
# Dates that place an event before 1900: a year before 1900 ("in 1221", "366 CE", "AD 800", "200 BCE"), a
# century before the 20th ("the 5th century"), or an era word ("ancient", "a dynasty", "legend says").
_OLD_YEAR_RE = re.compile(r"\b(?:in|since|by|around|about|circa|c\.|from|until|year|AD)\s+(\d{1,4})\b(?![,.]\d)|"
                          r"\b(\d{1,4})\s*(?:CE|AD|A\.D\.)\b|\b\d{1,4}\s*(?:BCE|BC|B\.C\.)", re.I)
_OLD_CENTURY_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)[- ]century\b", re.I)
_OLD_ERA_RE = re.compile(r"\b(ancient|medieval|mediaeval|prehistoric|dynast(?:y|ies)|empires?|kingdoms?|"
                         r"sultanates?|centuries ago|millennia|legend(?:s)? says?|legend has it|bronze age|iron age|"
                         r"neolithic|antiquity)\b", re.I)
_ARTICLE_YEAR_RE = re.compile(r"(?<![\d,.])\b(1\d{3}|20\d{2})\b(?![,.]\d)")
_THREAD_STOP = {"the", "and", "with", "that", "this", "from", "into", "onto", "their", "there", "were", "was",
                "when", "then", "after", "before", "which", "while", "they", "them", "over", "under", "turned",
                "resulting", "result", "people", "place", "island", "city", "town", "today"}


def _date_kind(text: str) -> str:
    """"recent" (1900 or later, or 'recently'), "old" (dated before 1900 or by an era) or "" (no date)."""
    if _RECENT_RE.search(text):
        return "recent"
    for m in _OLD_YEAR_RE.finditer(text):
        y = next((g for g in m.groups() if g), None)
        if y is None or int(y) < 1900:          # a BCE date has no captured year: old
            return "old"
    if any(int(m.group(1)) <= 19 for m in _OLD_CENTURY_RE.finditer(text)) or _OLD_ERA_RE.search(text):
        return "old"
    return ""


def _stem(w: str) -> str:
    return re.sub(r"(?:ing|ed|es|s)$", "", w) if len(w) > 4 else w


def _thread_tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _THREAD_STOP}


# Dec 10, Bidar Fort: the title "How a Ruler Died Inside His Own Palace" was dated 2011 by the article sentence
# "The song 'Ishq Sufiyaana' from the hit Bollywood film of 2011, The Dirty Picture was shot at the fort" - "shot" is
# a violence word and the sentence shares "fort" and "palace" with the title. A sentence about a film, a book, a
# song, tourism, restoration or a museum does not tell the death or the event, so it neither matches a script
# sentence nor dates it. ("Shot" with a camera, "killed" in a novel's plot, a restored palace: none is the event.)
_NOT_THE_EVENT_RE = re.compile(
    r"\b(films?|filmed|filming|movies?|bollywood|hollywood|tollywood|kollywood|cinema\w*|songs?|soundtrack|"
    r"albums?|music videos?|novels?|books?|authors?|poems?|poets?|documentar(?:y|ies)|televis\w*|tv (?:series|show)|"
    r"web series|episodes?|serials?|screenplay|actors?|actress(?:es)?|directors?|shooting locations?|"
    r"tourists?|tourism|tourist attractions?|visitors?|sightseeing|travell?ers?|guides?|restor\w+|renovat\w+|"
    r"conserv\w+|archaeological survey|museums?|exhibitions?|festivals?|heritage site|unesco|"
    r"entry fee|opening hours|open to the public)\b", re.I)


def _tells_an_event(sentence: str) -> bool:
    """False for an article sentence that is about a film, book, tourism, restoration or the like."""
    return not _NOT_THE_EVENT_RE.search(sentence)


def _article_hits(sentence: str, article: str) -> list[tuple[str, list[str]]]:
    """The article's sentences that tell the same violence or death as ``sentence``: those naming it that share
    the most words (at least 2) with it, each with up to 4 sentences before it in its paragraph. Sentences about
    films, books, tourism, restoration and the like do not tell an event and are left out, as are such sentences
    among the ones before it (they date the film, not the death)."""
    if not article:
        return []
    mine = _thread_tokens(sentence)
    best, hits = 0, []
    for para in re.split(r"\n\s*\n|\n(?==)", article):
        sents = [x for x in re.split(r"(?<=[.!?])\s+|\n", para) if x.strip()]
        for i, s in enumerate(sents):
            if not _VIOLENCE_RE.search(s) or not _tells_an_event(s):
                continue
            shared = len(mine & _thread_tokens(s))
            if shared < 2 or shared < best:
                continue
            if shared > best:
                best, hits = shared, []
            hits.append((s, [b for b in sents[max(0, i - 4):i] if _tells_an_event(b)]))
    return hits


def _article_date(sentence: str, article: str) -> tuple[str, str]:
    """When the article dates the event a script sentence tells: ("recent"|"old"|"", evidence). The article's
    sentences about it are those naming violence that share the most words with the script's sentence; the
    date is taken from that sentence or, failing that, from the sentences before it in the same paragraph
    (Wikipedia often dates a passage once: "part of the breakaway state (1959-1963) ... soldiers opened fire")."""
    hits = _article_hits(sentence, article)
    kinds = []
    for s, before in hits:
        for ctx in [s, *reversed(before)]:
            years = [int(y) for y in _ARTICLE_YEAR_RE.findall(ctx)]
            kind = ("recent" if any(y >= 1900 for y in years) else "old") if years else _date_kind(ctx)
            if kind:
                kinds.append((kind, ctx.strip()[:90]))
                break
    for kind in ("recent", "old"):            # any recent dating wins: fail closed
        ev = next((e for k, e in kinds if k == kind), None)
        if ev is not None:
            return kind, ev
    return "", ""


# Nov 21: "Kellie-Smith died of pneumonia during a short trip to Lisbon in 1926" skipped Kellie's Castle as
# recent violence. A death from illness, disease, old age or natural causes is not violence; war, executions,
# massacres, riots, protests and disasters with casualties still are.
_DEATH_ONLY_RE = re.compile(r"^(?:died|dies|deaths?|dead)$", re.I)
_NATURAL_DEATH_RE = re.compile(
    r"\b(?:of|from)\s+(?:an?\s+|the\s+|his\s+|her\s+)?(?:illness|sickness|disease|pneumonia|fever|malaria|"
    r"cancer|tuberculosis|consumption|typhoid|influenza|flu|heart (?:attack|failure|disease)|stroke|old age|"
    r"natural causes|age|infection|complications)\b|\b(?:in (?:his|her) sleep|peacefully|of old age|"
    r"after (?:a|an) (?:long |short |brief )?illness)\b", re.I)
_DEATH_WORD_RE = re.compile(r"\b(?:died|dies|deaths?|dead|deadly|kill\w*|executed|executions?|casualties|"
                            r"massacre\w*|slaughter\w*|murder\w*|perished|lost (?:their|his|her) li(?:fe|ves))\b",
                            re.I)
_MASS_DEATH_RE = re.compile(r"\b(?:epidemic|pandemic|outbreak|plague|famine|hundreds|thousands|millions|"
                            r"dozens|many people|victims|toll)\b", re.I)


def natural_death(sentence: str) -> bool:
    """True when the only "violence" in ``sentence`` is one person's death from illness, disease, old age or
    natural causes (no killing, war or disaster words, no mass deaths)."""
    words = [m.group(0) for m in _VIOLENCE_RE.finditer(sentence)]
    return (bool(words) and all(_DEATH_ONLY_RE.match(w) for w in words)
            and bool(_NATURAL_DEATH_RE.search(sentence)) and not _MASS_DEATH_RE.search(sentence))


def _deaths_only(sentence: str) -> bool:
    """True when the only violence words in ``sentence`` are plain death words (died, dies, death, dead) and it
    names no mass deaths - a sentence that could be telling one person's natural death."""
    words = [m.group(0) for m in _VIOLENCE_RE.finditer(sentence)]
    return bool(words) and all(_DEATH_ONLY_RE.match(w) for w in words) and not _MASS_DEATH_RE.search(sentence)


def _article_natural_death(sentence: str, told: str, article: str) -> str:
    """Nov 22: the hook "Dream dies, ruin lives" and the opening "By 1926 the Scottish planter died" name no
    illness, but the article sentence that tells that death does: "Kellie-Smith died at the age of 56 of
    pneumonia ... in 1926". When a plain death sentence of the script is matched (by its own words, else by
    everything the script says about deaths) to article sentences that ALL tell a natural death, that article
    sentence is returned and the death is not violence. Any matched killing, war or mass death -> "" (blocks)."""
    if not article or not _deaths_only(sentence):
        return ""
    for probe in (sentence, told):
        hits = [s for s, _ in _article_hits(probe, article)]
        if hits:
            return hits[0] if all(natural_death(s) for s in hits) else ""
    # Nothing matched by words ("Dream dies, ruin lives"): the script is grounded in the article, so when every
    # death the article tells is a natural one, a plain "died" in the script can only be one of them.
    told_deaths = [s for s in re.split(r"(?<=[.!?])\s+|\n", article) if _DEATH_WORD_RE.search(s)]
    return told_deaths[0] if told_deaths and all(natural_death(s) for s in told_deaths) else ""


def recent_violence_reason(script: Script, article: str = "") -> str:
    """Why a script is about recent deaths, protests, riots or political violence (1900 or later), or "": the
    channel tells stories of the deep past, not of recent suffering. Each sentence of the title, hook and
    narration that names such an event is dated, in this order:

    1. by its own words - a 1900+ year or 'recently' blocks; a date before 1900 or an era word clears it;
    2. by the ARTICLE the story is grounded in: the passage that tells the same event (and the sentences
       before it in that paragraph) - a script that leaves the year out still tells a 1960 shooting;
    3. by the script's own nearest earlier date (or any date in it).

    An event that none of these dates is blocked too (fail closed): an undated "soldiers opened fire,
    resulting in deaths" is not assumed to be old."""
    text = "\n".join([script.title, script.hook_text] + [sc.narration for sc in script.scenes])
    sentences = [x for x in re.split(r"(?<=[.!?;])\s+|\n", text) if x.strip()]
    deaths = " ".join(x for x in sentences if _VIOLENCE_RE.search(x))
    for i, sentence in enumerate(sentences):
        v = _VIOLENCE_RE.search(sentence)
        if not v or natural_death(sentence) or _article_natural_death(sentence, deaths, article):
            continue
        own = _date_kind(sentence)
        if own == "recent":
            r = _RECENT_RE.search(sentence)
            return f"recent violence or deaths: {v.group(0)!r} with {r.group(0)!r} in \"{sentence.strip()[:90]}\""
        if own == "old":
            continue
        kind, ev = _article_date(sentence, article)
        if not kind:
            # A short line ("A protest turned deadly") shares too few words with the article: date the event
            # from everything the script says about the violence.
            kind, ev = _article_date(deaths, article)
        if kind == "recent":
            return (f"recent violence or deaths: {v.group(0)!r} in \"{sentence.strip()[:70]}\" - the article "
                    f"dates it: \"{ev}\"")
        if kind == "old":
            continue
        earlier = [_date_kind(x) for x in reversed(sentences[:i])]
        ctx = next((k for k in earlier if k), "") or next((k for k in map(_date_kind, sentences[i + 1:]) if k), "")
        if ctx == "old":
            continue
        why = "the script around it is dated 1900 or later" if ctx == "recent" else "nothing dates it"
        return f"violence or deaths not shown to be old history: {v.group(0)!r} in \"{sentence.strip()[:80]}\" ({why})"
    return ""


def heal_headline(script: Script, article: str = "") -> Script:
    """The violence check found something in the script. When ONLY the title and/or hook carry it - the narration
    alone is clean - swap in the next claim-checked title (``title_alternates``) that is clean, and a hook made from
    the clean title, instead of skipping the place. Returns the script unchanged when the narration itself is the
    problem or no clean headline exists (the caller then skips as before)."""
    if not recent_violence_reason(script, article):
        return script
    if recent_violence_reason(replace(script, title="", hook_text=""), article):
        return script                                    # the narration tells it: a real skip
    candidates = [script.title, *script.title_alternates]
    clean = [t for t in dict.fromkeys(candidates) if t and not recent_violence_reason(
        replace(script, title=t, hook_text=""), article)]
    if not clean:
        return script
    title = clean[0]
    hook = script.hook_text
    if recent_violence_reason(replace(script, title=title, hook_text=hook), article):
        hook = truncate_words(title, 48)
        for t in clean:                                  # a different clean headline reads better as the hook
            if t != title and len(t) <= 48:
                hook = t
                break
    healed = replace(script, title=title, hook_text=hook,
                     title_alternates=[t for t in clean if t != title])
    return healed if not recent_violence_reason(healed, article) else script


# --------------------------------------------------------------------------------------------------
# Script Doctor — a second pass that scores the draft for retention and fixes what is weak.
# --------------------------------------------------------------------------------------------------
_GREETING = re.compile(r"^(hi|hey|hello|welcome|what'?s up|in this video|today (we|i|i'm|we're)|let'?s talk)\b", re.I)
_CTA = re.compile(r"\b(follow|comment|subscribe|share|like|save|tell me|let me know|which one|would you)\b", re.I)
# PLATFORM calls to action only (not open viewer questions): a story may end on "Which city would you visit?"
# but never on "like and subscribe". Used to strip the latter from a story ending while keeping the former.
_PLATFORM_CTA = re.compile(r"\b(follow|subscribe|like|share|comment|save|hit|smash|ring|"
                           r"notifications?|link in bio|turn on)\b", re.I)
# A call-to-action clause tacked onto the end of a line (after ; , — or "and"), e.g. "; subscribe for more".
_CTA_TAIL = re.compile(r"[\s;:,.—–-]+(?:and\s+|so\s+|now\s+|then\s+|please\s+|don't forget to\s+|be sure to\s+)*"
                       r"(follow|subscribe|like|share|comment|save|hit|smash|ring)\b.*$", re.I)
_FILLER = re.compile(r"\b(basically|actually|literally|really|very|just|kind of|sort of|you know|honestly)\b", re.I)
_NUMBER = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                     r"(thir|four|fif|six|seven|eigh|nine)teen|(twen|thir|for|fif|six|seven|eigh|nine)ty|"
                     r"hundred|thousand|million|billion|trillion|half|twice|dozen|percent)\b", re.I)
_COMMON = {"about", "after", "again", "because", "before", "being", "could", "every", "first", "their", "there",
           "these", "thing", "things", "those", "which", "while", "would", "other", "still", "where", "really"}
FACTUAL_STYLES = {"facts", "listicle", "myth", "news", "explainer", "quiz"}
CALM_STYLES = STORY_STYLES         # a reflective payoff, not a "like and subscribe" call to action


_TURN_RE = re.compile(
    r"\b(but|yet|until|then|suddenly|however|instead|except|so why|what if|why|how|who|what|whose|nobody|no one|"
    r"never|still|only|even|before|after|when)\b|\?", re.I)


def mid_story_problems(script: Script) -> list[str]:
    """Week 4: where a story loses viewers. (1) no second hook - a turn or a question - in the sentences spoken
    around the 20th second; (2) three or more sentences of plain background in a row, ones with no event, no
    stakes, no turn and no question. Empty for a story that keeps moving."""
    if script.style not in STORY_STYLES:
        return []
    sents = [s for sc in script.scenes for s in re.split(r"(?<=[.!?])\s+", sc.narration.strip()) if s.strip()]
    out: list[str] = []
    seen, window = 0.0, []
    for s in sents:
        start = seen / STORY_VOICE_WPS
        seen += word_count(s, script.language)
        if 15.0 <= start <= 27.0 or (start < 15.0 <= seen / STORY_VOICE_WPS):
            window.append(s)
    if sents and seen / STORY_VOICE_WPS > 30 and not any(_TURN_RE.search(s) for s in window):
        out.append("No second hook near the 20th second: a turn (\"But then ...\") or an open question is "
                   "needed there to hold viewers.")
    run = 0
    for s in sents:
        if _EVENT_RE.search(s) or _STAKES_RE.search(s) or _TURN_RE.search(s):
            run = 0
            continue
        run += 1
        if run == 3:
            out.append("Three sentences of background in a row (\"" + s.strip()[:50] + "...\"): after two, "
                       "something must happen or a question be asked.")
            break
    return out


def lint_script(script: Script, settings: Settings) -> list[str]:
    """Deterministic checks a retention editor would make, so the review never misses the obvious ones."""
    out: list[str] = []
    lang = script.language.split("-")[0]
    english = lang == "en"
    hook = script.scenes[0].narration if script.scenes else ""
    opening = re.split(r"(?<=[.!?。！？])\s+", hook.strip(), maxsplit=1)[0]  # the first spoken sentence
    n_hook = word_count(opening, script.language)
    if script.style not in CARD_STYLES and script.style not in MULTI_SPEAKER and n_hook > 16:
        out.append(f"The first spoken sentence is {n_hook} words; a scroll-stopping opening is under 14.")
    if english and _GREETING.search(hook.strip()):
        out.append("The hook opens with a greeting or 'in this video' instead of the most interesting line.")
    target = scene_plan(script.style, settings.target_seconds)[0]
    n = word_count(script.narration, script.language)
    if script.style in STORY_STYLES:
        secs = n / WORDS_PER_SECOND
        lo, hi = HISTORY_RANGE
        if secs < lo:
            out.append(f"About {n} words (~{secs:.0f}s); a {script.style} Short must run {lo}-{hi}s — expand to 115-155 words.")
        elif secs > hi + 5:
            out.append(f"About {n} words (~{secs:.0f}s); trim it to the {lo}-{hi}s range.")
    elif target and abs(n - target) > 0.25 * target:
        out.append(f"About {n} words for a {settings.target_seconds}-second video (~{target} words fit).")
    if english:
        out += mid_story_problems(script)                     # week 4: a second hook near 20 s, no long background run
    ending = " ".join(sc.narration for sc in script.scenes[-2:])
    if english and script.scenes and script.style not in CALM_STYLES and not (_CTA.search(ending) or "?" in ending):
        out.append("The ending has no call to action (comment, follow or a question).")
    if lang not in ("zh", "ja"):
        for k, sc in enumerate(script.scenes, 1):
            longest = max((len(x.split()) for x in re.split(r"[.!?]+", sc.narration)), default=0)
            if longest > 28:
                out.append(f"Scene {k} has a {longest}-word sentence; split it so it can be followed by ear.")
                break
    if english:
        topic = {w.lower() for w in re.findall(r"[A-Za-z]+", script.topic)}
        counts: dict[str, int] = {}
        for w in re.findall(r"[A-Za-z']+", script.narration.lower()):
            if len(w) > 4 and w not in _COMMON and w not in topic:
                counts[w] = counts.get(w, 0) + 1
        word, times = max(counts.items(), key=lambda kv: kv[1], default=("", 0))
        if times >= 4:
            out.append(f"'{word}' is said {times} times; vary the wording.")
        fillers = len(_FILLER.findall(script.narration))
        if fillers > 3:
            out.append(f"{fillers} filler words (basically, really, just...) slow the pace.")
        if script.style in FACTUAL_STYLES and not _NUMBER.search(script.narration):
            out.append("No concrete number anywhere; one precise figure makes facts land harder.")
        if script.style in STORY_STYLES:
            found = encyclopedia_phrases(script.narration)
            if found:
                out.append(f"Reads like an encyclopedia ({', '.join(repr(x) for x in found[:3])}); tell what "
                           "happened instead.")
    return out


def split_scenes(script: Script, seconds: list[float], max_seconds: float = 8.0, min_scenes: int = 6) -> Script:
    """The same narration in more, shorter scenes, so the picture changes often enough: every scene whose
    voice-over runs longer than ``max_seconds`` - and, while there are fewer than ``min_scenes``, the longest
    one - is cut in two at the sentence boundary nearest its middle. ``seconds`` is each scene's spoken length.
    The new scene keeps its parent's search_query, image_prompt and historical flag (each scene still gets
    its own picture). A one-sentence scene longer than ``max_seconds`` is cut too - at the comma nearest its
    middle, else at the word nearest it (San Agustin, Nov 15: one 11-second sentence kept one AI picture on
    screen). Shorter one-sentence scenes stay whole. The words, and so the voice-over, do not change."""
    scenes, secs = list(script.scenes), list(seconds)
    if len(secs) != len(scenes):
        return script

    def halves(sc: Scene, long: bool = False) -> tuple[str, str] | None:
        text = sc.narration.strip()
        parts = [p for p in re.split(r"(?<=[.!?;])\s+", text) if p]
        if len(parts) < 2 and long:
            # one long sentence: its clauses (after a comma), else its words
            parts = [p for p in re.split(r"(?<=,)\s+", text) if p]
            if len(parts) < 2 or min(len(p.split()) for p in parts) < 3:
                words = text.split()
                if len(words) < 6:
                    return None
                mid = min(range(3, len(words) - 2), key=lambda k: abs(len(" ".join(words[:k])) - len(text) / 2))
                return " ".join(words[:mid]), " ".join(words[mid:])
        if len(parts) < 2:
            return None
        total = sum(len(p) for p in parts)
        best = min(range(1, len(parts)), key=lambda k: abs(sum(len(p) for p in parts[:k]) - total / 2))
        return " ".join(parts[:best]), " ".join(parts[best:])

    for _ in range(64):
        order = sorted(range(len(scenes)), key=lambda i: -secs[i])
        pick = next((i for i in order if secs[i] > max_seconds and halves(scenes[i], long=True)), None)
        long = pick is not None
        if pick is None and len(scenes) < min_scenes:
            pick = next((i for i in order if halves(scenes[i])), None)
        if pick is None:
            break
        sc = scenes[pick]
        a, b = halves(sc, long=long)
        share = len(a) / max(1, len(a) + len(b))
        first = replace(sc, narration=a, emphasis=[e for e in sc.emphasis if e in a])
        second = replace(sc, narration=b, emphasis=[e for e in sc.emphasis if e in b], emoji="")
        scenes[pick:pick + 1] = [first, second]
        secs[pick:pick + 1] = [secs[pick] * share, secs[pick] * (1 - share)]
    if len(scenes) == len(script.scenes):
        return script
    return replace(script, scenes=scenes)


def rubric_score(rubric: dict | None) -> int | None:
    """Weighted 0-100 retention score from 0-10 sub-scores (missing parts count as average)."""
    if not isinstance(rubric, dict):
        return None
    total, seen = 0.0, 0
    for key, (weight, _) in RUBRIC.items():
        try:
            v = max(0.0, min(10.0, float(rubric[key])))
            seen += 1
        except (KeyError, TypeError, ValueError):
            v = 5.0
        total += weight * v
    return round(total * 10) if seen else None


def _score_of(data: dict) -> tuple[int | None, dict[str, int]]:
    rubric = data.get("rubric")
    score = rubric_score(rubric)
    clean = ({k: max(0, min(10, int(v))) for k, v in rubric.items() if k in RUBRIC and isinstance(v, (int, float))}
             if isinstance(rubric, dict) else {})
    if score is None:  # a plain overall score (older prompts, simple models)
        try:
            score = max(0, min(100, int(data.get("score"))))
        except (TypeError, ValueError):
            score = None
    return score, clean


# The Script Doctor rewrites without seeing the source article, and "make vague lines concrete" used to be
# answered with invented detail. A true story is afterwards checked sentence by sentence (factcheck).
_TRUE_STORY_RULE = ("- This is a TRUE story. Every sentence is checked against its source article afterwards and "
                    "one that states anything new is deleted. Do NOT add any name, date, number, event, weather, "
                    "sound, feeling, motive, material or method that the draft does not already state. Sharpen "
                    "it by choosing, ordering and wording what is there.\n")


def review_prompt(script: Script, settings: Settings, rewrite: bool, checks: list[str] | None = None) -> tuple[str, str]:
    words, n_scenes = scene_plan(script.style, settings.target_seconds)
    lang = LANGUAGES.get(script.language, script.language)
    draft = {k: v for k, v in script.to_dict().items() if k not in ("style", "language", "score", "review", "rubric")}
    system = ("You are a ruthless YouTube Shorts retention editor. You know that viewers decide in 1-2 "
              "seconds and swipe away at any slow moment. You reply with a single JSON object and nothing else.")
    rubric = "\n".join(f"- {k}: {why}" for k, (_, why) in RUBRIC.items())
    found = ("Automatic checks already found:\n" + "\n".join(f"- {c}" for c in checks) + "\n") if checks else ""
    task = (f"""Then rewrite it into the strongest version you can. Keep the same subject, format, language ({lang}),
the same JSON structure and about {words} words in about {n_scenes} scenes. Fix every issue you listed and every
automatic finding: sharpen the hook, cut filler, make vague lines concrete, remove any claim that may not be true,
keep the payoff for the end, end with a short call to action. Put the rewritten script in "script".
Format rules to keep:
{_format_rules(script.style)}{_TRUE_STORY_RULE if script.style in STORY_STYLES else ""}""" if rewrite else 'Return only "rubric" and "issues".')
    user = f"""Review this YouTube Short script ({STYLES[script.style]}).

{json.dumps(draft, ensure_ascii=False, indent=1)}

Grade it in "rubric" with a whole number from 0 to 10 for each of:
{rubric}
Be strict and calibrated: 5 is an average Short, 8 is better than most viral Shorts, 10 is nearly impossible.
List the concrete problems in "issues" (max 5, short sentences, most important first).
{found}{task}"""
    return system, user


def _grade(llm, script: Script, settings: Settings) -> tuple[int | None, dict[str, int], list[str]]:
    system, user = review_prompt(script, settings, rewrite=False, checks=lint_script(script, settings))
    data = llm.complete_json(system, user, SCORE_SCHEMA, max_tokens=2000, temperature=REVIEW_TEMPERATURE)
    score, rubric = _score_of(data)
    return score, rubric, [str(i).strip() for i in data.get("issues") or [] if str(i).strip()][:5]


def review_script(llm, script: Script, settings: Settings) -> Script:
    """Score the script and (in rewrite mode) replace it with an improved version. The rewrite is graded
    again and only kept when it scores at least as well as the draft, so the stored score belongs to the
    script that is actually used (if that second grading fails, the rewrite is used with the draft's score).
    With SCRIPT_REVIEW_ROUNDS above 1 a script still below SCRIPT_TARGET_SCORE is reviewed again. Never
    fails the video: any unusable answer keeps what we have."""
    mode = settings.script_review
    if llm is None or mode == "off":
        return script
    if mode == "score":
        try:
            score, rubric, issues = _grade(llm, script, settings)
        except Exception as e:
            log.warning("Script Doctor skipped: %s", e)
            return script
        script.score, script.rubric, script.review = score, rubric, _with_checks(issues, script, settings)
        log.info("Script Doctor: %s/100%s", score if score is not None else "?", f" — {issues[0]}" if issues else "")
        return script

    best, best_score, best_rubric, best_issues = script, None, {}, []
    target = scene_plan(script.style, settings.target_seconds)[0]
    for round_no in range(1, max(1, settings.script_review_rounds) + 1):
        system, user = review_prompt(best, settings, rewrite=True, checks=lint_script(best, settings))
        try:
            rewrite_tokens = 12000 if best.style in STORY_STYLES else 5000   # a rewritten story is long; leave room
            data = llm.complete_json(system, user, REVIEW_SCHEMA, max_tokens=rewrite_tokens,
                                     temperature=REVIEW_TEMPERATURE)
        except Exception as e:
            log.warning("Script Doctor skipped: %s", e)
            break
        score, rubric = _score_of(data)
        issues = [str(i).strip() for i in data.get("issues") or [] if str(i).strip()][:5]
        if round_no == 1 or best_score is None:
            best_score, best_rubric, best_issues = score, rubric, issues
        better = None
        if isinstance(data.get("script"), dict):
            try:
                cand = normalize(data["script"], script.topic, script.style, script.language)
                n = word_count(cand.narration, script.language)
                if 0.5 * target <= n <= 1.7 * target:
                    better = cand
                else:
                    log.warning("Script Doctor rewrite ignored: %d words for a %d-word target", n, target)
            except ValueError as e:
                log.warning("Script Doctor rewrite ignored: %s", e)
        if better is None:
            break
        try:
            new_score, new_rubric, new_issues = _grade(llm, better, settings)
        except Exception as e:  # can't verify: trust the editor's rewrite, keep the draft's score
            log.warning("Script Doctor could not grade its rewrite (%s); using it", e)
            best = better
            break
        if new_score is not None and best_score is not None and new_score < best_score:
            log.info("Script Doctor rewrite scored %d, below the draft's %d: kept the draft", new_score, best_score)
            break
        best, best_score = better, new_score if new_score is not None else best_score
        best_rubric, best_issues = new_rubric, new_issues  # never show the draft's sub-scores for the rewrite
        if best_score is not None and best_score >= settings.script_target_score:
            break
    best.score, best.rubric = best_score, best_rubric
    best.review = _with_checks(best_issues, best, settings)
    changed = "rewritten" if best is not script else "kept"
    log.info("Script Doctor: %s/100, %s%s", best_score if best_score is not None else "?", changed,
             f" — {best.review[0]}" if best.review else "")
    return best


def _with_checks(issues: list[str], script: Script, settings: Settings) -> list[str]:
    """The editor's remaining notes, then up to three automatic findings it didn't already mention."""
    out = list(issues)
    for c in lint_script(script, settings)[:3]:
        if len(out) >= 8:
            break
        out.append(f"Check: {c}")
    return out


# --------------------------------------------------------------------------------------------------
# Translation — one idea, many languages, same footage.
# --------------------------------------------------------------------------------------------------
def translate_script(llm, script: Script, language: str) -> Script:
    lang = LANGUAGES.get(language, language)
    src = {k: v for k, v in script.to_dict().items() if k not in ("style", "language", "score", "review", "rubric")}
    system = ("You are a native-level translator and YouTube Shorts adapter. You reply with a single JSON "
              "object and nothing else.")
    user = f"""Adapt this YouTube Short into {lang}.

{json.dumps(src, ensure_ascii=False, indent=1)}

Rules:
- Translate title, hook_text, cast, description and every scene's narration into natural spoken {lang},
  the way a native creator would say it (not word for word). Keep numbers and names accurate.
- Keep EXACTLY {len(script.scenes)} scenes in the same order, with the same speaker for each.
- Keep search_query and image_prompt unchanged (English).
- emphasis: the same key words in {lang}, copied exactly from your translated narration.
- Hashtags and tags in {lang} where people search in {lang}, otherwise English.
Return the same JSON structure."""
    data = llm.complete_json(system, user, SCRIPT_SCHEMA, temperature=0.4)  # faithful, not creative
    out = normalize(data, script.topic, script.style, language)
    if len(out.scenes) != len(script.scenes):
        raise ValueError(f"translation to {language} has {len(out.scenes)} scenes, expected {len(script.scenes)}")
    for mine, theirs in zip(out.scenes, script.scenes):
        mine.search_query, mine.image_prompt, mine.speaker = theirs.search_query, theirs.image_prompt, theirs.speaker
        mine.historical = theirs.historical
    out.category = script.category
    if script.style in CARD_STYLES:
        out.cast = list(script.cast)  # r/community and u/name are handles, not words to translate
    return out


LOCALIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"language": {"type": "string"}, "title": {"type": "string"},
                               "description": {"type": "string"}},
                "required": ["language", "title", "description"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["items"],
    "additionalProperties": False,
}


def localize_metadata(llm, script: Script, languages: list[str]) -> dict[str, dict[str, str]]:
    """The title and description in other languages, for YouTube's per-language metadata: viewers whose
    YouTube is set to one of them see the video under a title in their own language. One LLM call."""
    langs = [x for x in dict.fromkeys(languages) if x and x != script.language]
    if not langs:
        return {}
    names = ", ".join(f"{x} ({LANGUAGES.get(x.split('-')[0], x)})" for x in langs)
    system = ("You are a native-level translator for YouTube creators. You reply with a single JSON object "
              "and nothing else.")
    user = f"""Translate this YouTube Short's title and description into each of these languages: {names}.

Title: {script.title}
Description: {script.description}

Write them the way a native creator in that language would (not word for word), and keep names and numbers
exact. Title: max 90 characters, no hashtags, no quotes. Description: the same sentences, no hashtags.
Return JSON: {{"items": [{{"language": code, "title": ..., "description": ...}}, ...]}} with the codes above."""
    data = llm.complete_json(system, user, LOCALIZE_SCHEMA, max_tokens=4000, temperature=0.3)
    out: dict[str, dict[str, str]] = {}
    for item in data.get("items") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("language") or "").strip()
        title = re.sub(r"#\w+", "", strip_emoji(str(item.get("title") or ""))).strip(" '\"-:")
        if code in langs and title:
            desc = re.sub(r"(?<!\w)#\w+", "", strip_emoji(str(item.get("description") or ""))).strip()
            out[code] = {"title": truncate_words(title, 90), "description": desc}
    return out


def load_script(path: str | Path, settings: Settings) -> Script:
    """Read a script you wrote or edited yourself (e.g. the ``script.json`` of an earlier video) and
    clean it up exactly like an AI-written one, so it can be rendered without calling an LLM."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object with 'title' and 'scenes'")
    return script_from_data(data, settings, fallback_subject=Path(path).stem)


def script_from_data(data: dict, settings: Settings, fallback_subject: str = "my video") -> Script:
    subject = str(data.get("topic") or data.get("title") or fallback_subject)
    style = data.get("style") if data.get("style") in STYLES else "facts"
    if style not in MULTI_SPEAKER and any(_speaker(s.get("speaker")) == "B" for s in data.get("scenes") or []
                                          if isinstance(s, dict)):
        style = "dialogue"
    language = str(data.get("language") or settings.language)
    return normalize(data, subject, style, language)


# --------------------------------------------------------------------------------------------------
# Offline writer — lets `demo` produce a real video with no API keys at all.
# --------------------------------------------------------------------------------------------------
_DEMO = {
    "title": "Octopuses Are Basically Aliens",
    "hook_text": "THIS ANIMAL HAS 3 HEARTS",
    "scenes": [
        ("An octopus has three hearts, and one of them stops when it swims.", "octopus swimming",
         ["three hearts"], "🐙"),
        ("Its blood is blue, because it carries oxygen with copper instead of iron.", "blue ocean water",
         ["blue", "copper"], "🩸"),
        ("Most of its neurons are not in its head. They are spread through its eight arms.", "octopus tentacles",
         ["neurons", "eight"], "🧠"),
        ("Each arm can taste what it touches, using thousands of sensors in its suckers.", "octopus suckers closeup",
         ["taste"], "👅"),
        ("And it changes color in a split second to vanish against the reef.", "coral reef fish", ["vanish"],
         "🫥"),
        ("Which fact surprised you most? Follow for more.", "deep sea diver", [], "🤯"),
    ],
    "description": "Three hearts, blue blood and arms that can taste. The octopus might be the strangest "
                   "animal on Earth. Which fact surprised you most?",
    "hashtags": ["#octopus", "#ocean", "#animals", "#facts"],
    "tags": ["octopus facts", "ocean animals", "marine biology", "weird animals", "animal facts"],
    "category": "education",
}

_DEMO_DIALOGUE = [
    ("A", "Wait, octopuses have three hearts?", "octopus swimming"),
    ("B", "Three. And one of them stops beating every time it swims.", "octopus underwater"),
    ("A", "That can't be healthy.", "coral reef"),
    ("B", "It's why they'd rather crawl. Swimming wears them out.", "octopus crawling"),
    ("A", "Okay, but why is their blood blue?", "blue ocean water"),
    ("B", "Copper. Their blood carries oxygen with copper instead of iron.", "deep sea"),
    ("A", "So they're basically aliens.", "jellyfish glowing"),
    ("B", "Pretty much. Follow for more ocean weirdness.", "ocean waves"),
]

_DEMO_REDDIT = [
    ("Am I wrong for feeding my neighbor's cat every night for a whole year?", "orange cat window"),
    ("Every evening at seven, this orange cat sat outside my kitchen door and cried like it hadn't eaten in days.",
     "cat door"),
    ("So I bought him food. Good food. It became our little routine.", "cat eating"),
    ("Last week my neighbor knocked and asked why her cat was getting so fat.", "front door"),
    ("Turns out she feeds him at six. The family across the street feeds him at eight.", "suburban street"),
    ("He has been eating three dinners a night, at three different houses.", "fat cat sleeping"),
    ("We made a group chat. He is on a diet now, and he is furious about it.", "grumpy cat"),
    ("Would you have kept feeding him? Follow for the update.", "cat sunset"),
]

_DEMO_CHAT = [
    ("A", "are you still at the aquarium", "aquarium tunnel"),
    ("B", "yeah why", "aquarium fish"),
    ("A", "the octopus tank. look at it", "octopus tank"),
    ("B", "it's empty??", "empty aquarium"),
    ("A", "it's not empty. look closer", "coral reef"),
    ("B", "omg it's on the glass. it was the same color as the rock", "octopus camouflage"),
    ("A", "they can change color in under a second", "octopus color"),
    ("B", "that's actually terrifying", "dark ocean"),
    ("A", "wait till you hear it has three hearts", "octopus swimming"),
    ("B", "ok follow for part 2", "ocean waves"),
]


def offline_script(subject: str, settings: Settings, style: str = "facts") -> Script:
    s = (subject or "").strip()
    if style in MULTI_SPEAKER:
        lines = _DEMO_DIALOGUE if style == "dialogue" else _DEMO_CHAT
        data = dict(_DEMO, topic="octopus superpowers", cast=DEFAULT_CAST[style] if style == "dialogue"
                    else ["Maya", "Me"],
                    scenes=[{"speaker": sp, "narration": n, "search_query": q, "image_prompt": q}
                            for sp, n, q in lines])
        if style == "chat":
            data.update(title="She Was Staring At An Empty Tank", hook_text="IT WAS NEVER EMPTY")
        else:
            data.update(title="Wait, Octopuses Have Three Hearts?", hook_text="3 HEARTS?!")
        return normalize(data, "octopus superpowers", style, "en")
    if style == "reddit":
        data = dict(_DEMO, topic="a cat with three families", title="He Was Eating Three Dinners A Night",
                    hook_text="THREE DINNERS A NIGHT", cast=["r/confessions", "u/quiet_otter22"],
                    description="My neighbor's cat had a secret. Would you have kept feeding him?",
                    hashtags=["#redditstories", "#cats", "#storytime"],
                    tags=["reddit stories", "cat story", "funny cat", "storytime", "confession"],
                    category="entertainment",
                    scenes=[{"narration": n, "search_query": q, "image_prompt": q} for n, q in _DEMO_REDDIT])
        return normalize(data, "a cat with three families", "reddit", "en")
    if not s or "octopus" in s.lower() or s.lower() in {"demo", "random"}:
        d = _DEMO
        data = dict(d, topic="octopus superpowers",
                    scenes=[{"narration": n, "search_query": q, "image_prompt": q, "emphasis": e, "emoji": m}
                            for n, q, e, m in d["scenes"]])
        return normalize(data, "octopus superpowers", "facts", "en")
    lines = [
        f"Most people think they know {s}. They don't.",
        f"The story of {s} is stranger than it looks.",
        "The details surprised even the experts who studied it.",
        "And one small fact changes how you see the whole thing.",
        "Would you have guessed that? Follow for more.",
    ]
    data = {
        "topic": s, "title": f"The Truth About {s.title()}", "hook_text": "YOU WON'T EXPECT THIS",
        "scenes": [{"narration": n, "search_query": s, "image_prompt": s} for n in lines],
        "description": f"A quick look at {s}. What would you add?",
        "hashtags": ["#facts"], "tags": [s, "facts"], "category": "education",
    }
    return normalize(data, s, style if style not in MULTI_SPEAKER else "facts", settings.language)
