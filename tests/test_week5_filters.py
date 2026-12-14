"""Week-5 review: the niche fallback proposed weak places, a GDP headline and "Mixed Russian-Uzbek interiors" (no
place name) went out. Unit tests only."""

import pytest

from purffle_shorts import pipeline as P
from purffle_shorts import script as S
from purffle_shorts import topics as T

STORY = "The fortress was besieged in 1565 and its kingdom fell after a dynasty of rulers lost the war. " * 60
PUNING = ("Puning is a county-level city in Guangdong, China. In 2019 its GDP reached 61.358 billion RMB, with a GDP per "
          "capita of 40,000 yuan. The city has a population of 2.3 million. " * 40)


# ---- the niche fallback uses the Scout's filters before a script is written
def test_a_storied_article_passes():
    assert T.story_place_reason("Bidar Fort, Karnataka, India", STORY) == ""


def test_a_thin_article_is_rejected():
    assert "too thin" in T.story_place_reason("Somewhere, Laos", "Old fort besieged in 1565. " * 20)


def test_an_article_without_real_history_is_rejected():
    assert "history" in T.story_place_reason("Somewhere, Laos", "A pleasant place with a market and a river. " * 100)


def test_a_modern_city_full_of_economic_statistics_is_rejected():
    assert T.economic_article_reason(PUNING)
    assert T.story_place_reason("Puning, Guangdong, China", PUNING + STORY)


def test_a_historic_town_with_one_figure_is_not_an_economic_article():
    assert T.economic_article_reason("Pingyao is a city in Shanxi. Its banks held silver worth a billion taels. " + STORY) == ""


def test_niche_place_skips_a_candidate_that_fails_the_filters(monkeypatch):
    pages = {"Puning": {"title": "Puning", "lat": 23.3, "lon": 116.1, "text": PUNING + STORY, "url": ""},
             "Kangra Fort": {"title": "Kangra Fort", "lat": 32.1, "lon": 76.2, "text": STORY, "url": ""}}
    monkeypatch.setattr(T, "article_page", lambda title, lang="en", max_chars=5000, strict=False: pages.get(title))

    class H:
        def recent_places(self, d): return []
        def place_recently_made(self, **k): return ""
        def country_quota_reason(self, *a): return ""

    class LLM:
        def complete_json(self, *a, **k):
            return {"places": [{"place": "Puning", "region": "Guangdong", "country": "China", "wikipedia_title": "Puning"},
                               {"place": "Kangra Fort", "region": "HP", "country": "India", "wikipedia_title": "Kangra Fort"}]}

    class St:
        language, relax_pacing, place_country_gap_days, place_country_week_max = "en", False, 3, 2

    got = T.niche_place(LLM(), St(), H(), "forts")
    assert got.place == "Kangra Fort"


# ---- economic / statistical headlines are rejected
@pytest.mark.parametrize("text", [
    "Puning's GDP Reached 61.358 Billion RMB", "Why did the city's economy grow 12%?", "A population of 2 million lives here",
    "How a $5 billion port was built", "Revenue from the fort tripled", "GDP per capita rose"])
def test_economic_facts_are_not_headlines(text):
    assert S.economic_reason(text)
    for kind in ("title", "hook_text", "opening"):
        assert "economic" in S.vague_hook_reason(text, kind)
    assert S.headline_score(text) < S.headline_score("How did the besieged city survive the siege?")


@pytest.mark.parametrize("text", ["How did villagers survive the siege?", "Hometown for millions abroad",
                                  "Why did the khan's mother refuse the palace?"])
def test_a_human_headline_is_not_economic(text):
    assert S.economic_reason(text) == ""


# ---- "Mixed Russian-Uzbek interiors" went out with no place name
@pytest.mark.parametrize("word", ["Russian-Uzbek", "Indo-Islamic", "Sino-Tibetan", "Thai-Khmer", "Perso-Arabic"])
def test_a_hyphenated_peoples_adjective_is_not_a_person(word):
    assert not S.names_a_person(f"Mixed {word} interiors")


def test_a_double_barrelled_surname_is_still_a_person():
    assert S.names_a_person("The fort of Kellie-Smith fell")


def test_dec_12_title_now_names_the_place():
    t = "Architect Mir Ubaydullo arranged 114 rooms around seven courtyards"
    out = P.place_title(t, "Kokand Khanate Palace, Fergana Valley, Uzbekistan", fallback="Mixed Russian-Uzbek interiors")
    assert "Mixed Russian-Uzbek interiors" not in out.split(" | ")[0] or "Kokand" in out
    assert "kokand" in out.lower() or "khanate" in out.lower() or "uzbekistan" in out.lower() or "fergana" in out.lower()
    assert out.endswith("#shorts")


def test_a_fallback_hook_that_names_nothing_gets_the_place_put_on_it():
    out = P.place_title("A headline that is way too long to fit into the sixty character budget of a title", "Kokand Khanate Palace",
                        fallback="Mixed Russian-Uzbek interiors")
    assert "Kokand" in out and out.endswith("#shorts") and len(out) <= P.TITLE_MAX
