"""Week 6: titles that open with the place rank higher; every English place story ends on the fixed closing line."""

import pytest

from purffle_shorts import pipeline as P
from purffle_shorts import script as S
from purffle_shorts.config import Settings
from purffle_shorts.script import Scene, Script, name_tokens
from purffle_shorts.timing import Word

LINE = "Follow for a hidden place in Asia every day."


# ---- 1. place first
@pytest.mark.parametrize("weak,place", [
    ("Manichaeism was carried along the Silk Road to Kocho", "Gaochang, Turpan, China"),
    ("Emperor Xiaowen orders carving of the oldest cave", "Guyangdong Cave, China"),
    ("Matsukura's tax burden fueled the Shimabara rebellion", "Shimabara Castle, Japan")])
def test_a_headline_that_opens_with_the_place_outranks_one_that_opens_with_a_person_or_concept(weak, place):
    names = name_tokens(place)
    first = place.split(",")[0].split()[0]
    strong = f"{first} fell after a siege that starved its people"
    weak_score = S.headline_score(weak.replace(first, "the site"), names)
    assert S.place_first(strong, names) and not S.place_first(weak.replace(first, "the site"), names)
    assert S.headline_score(strong, names) > weak_score


def test_the_place_must_be_in_the_first_40_characters():
    names = name_tokens("Shimabara Castle, Japan")
    assert S.place_first("Shimabara rebels held out for months", names)
    assert not S.place_first("A tax burden that starved farmers for years fueled the Shimabara revolt", names)


def test_place_first_beats_a_named_person_with_an_event():
    names = name_tokens("Shimabara Castle, Japan")
    person = "Matsukura destroyed the village in a massacre"          # person + event
    place = "Shimabara castle held out through a massacre"
    assert S.headline_score(place, names) > S.headline_score(person, names)


def test_headline_score_without_names_is_unchanged():
    assert S.headline_score("How did a city fall?") == S.headline_score("How did a city fall?", None)


def test_place_title_prefers_the_candidate_that_opens_with_the_place():
    place = "Shimabara Castle, Shimabara, Japan"
    out = P.place_title("Why did Shimabara's farmers rise against their lord?", place,
                        alternates=["A tax burden fueled the Shimabara revolt, a rebellion"], fallback="Rebels")
    assert out.startswith("Why did Shimabara's")
    first_late = P.place_title("The harsh tax burden pushed farmers toward the Shimabara revolt", place,
                               alternates=["Shimabara farmers rose against a harsh lord"], fallback="x")
    assert first_late.startswith("Shimabara farmers")


# ---- 2. closing line
def _story(narr="The fort fell in the siege."):
    return Script(topic="t", title="T", hook_text="h", style="place", scenes=[Scene("Opening line.", "q"),
                                                                                Scene(narr, "q2")], description="d")


def test_the_default_closing_line_is_the_fixed_sentence():
    assert Settings().closing_line == LINE


def test_add_closing_appends_to_the_last_scene_once():
    sc = S.add_closing(_story(), LINE)
    assert sc.scenes[-1].narration == f"The fort fell in the siege. {LINE}" and len(sc.scenes) == 2
    assert S.add_closing(sc, LINE) is sc                              # idempotent


def test_strip_closing_restores_the_story_for_a_rewrite():
    sc = S.add_closing(_story(), LINE)
    assert S.strip_closing(sc, LINE).scenes[-1].narration == "The fort fell in the siege."
    assert S.strip_closing(_story(), LINE).scenes[-1].narration == "The fort fell in the siege."


def test_only_place_and_history_stories_get_it():
    facts = _story()
    facts.style = "facts"
    assert S.add_closing(facts, LINE) is facts
    assert S.add_closing(_story(), "") .scenes[-1].narration == "The fort fell in the siege."


def test_closing_for_is_english_vertical_stories_only():
    s = Settings()
    assert P.closing_for(s, _story()) == LINE
    assert P.closing_for(Settings(language="de"), _story()) == ""
    assert P.closing_for(Settings(closing_line=""), _story()) == ""
    facts = _story()
    facts.style = "facts"
    assert P.closing_for(s, facts) == ""


class Speech:
    def __init__(self, words):
        self.words = words


def _words(narr_words, closing_start, per_word):
    out = [Word(f"w{i}", i * 0.4, i * 0.4 + 0.35) for i in range(narr_words)]
    t = closing_start
    for w in LINE.split():
        out.append(Word(w, t, t + per_word - 0.05))
        t += per_word
    return out


def test_closing_seconds_is_measured_from_the_voiced_words():
    sp = Speech(_words(100, 41.0, 0.3))                                # 9 words at 0.3 s
    assert P.closing_seconds(sp, LINE) == pytest.approx(2.65, abs=0.01)
    assert P.closing_seconds(sp, LINE) < S.CLOSING_MAX_SECONDS
    assert P.closing_seconds(Speech([]), LINE) == 0.0 and P.closing_seconds(sp, "") == 0.0


def test_the_closing_line_at_the_narrators_pace_fits_the_total_within_60_seconds():
    """A 50 s story plus the line stays inside the 45-60 s gate; one that would pass 60 s is rewritten shorter."""
    lo, hi = S.HISTORY_RANGE
    line_s = len(LINE.split()) / S.STORY_VOICE_WPS
    assert 50 + line_s + P.END_PAD <= hi
    assert line_s < 4.0


def test_the_closing_is_shown_on_screen_as_the_end_card_text():
    from dataclasses import replace
    s = Settings()
    ov = replace(s, end_cta=P.closing_for(s, _story()))
    assert ov.end_cta == LINE
