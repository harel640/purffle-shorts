"""Week 7 (Dec 22 14:00 run): a violence word only in the title/hook swaps the headline instead of skipping the
place; the writer is told to use pre-1900 history; articles about a 20th-century battle are rejected by text."""

import pytest

from purffle_shorts import script as S
from purffle_shorts import topics
from purffle_shorts.config import Settings
from purffle_shorts.script import Scene, Script, build_prompt

ARTICLE = ("Dien Bien Phu is a valley in northwest Vietnam. Its farmers have grown rice there for centuries. "
           "In 1954 the Battle of Dien Bien Phu was fought here between the Viet Minh and French forces. "
           "Afterwards the trenches were cleared and the fields were planted with rice.")


def _script(hook="War turned into rice farms?", narration=None, title="Dien Bien Phu's War Valley Now Grows Rice",
            alts=()):
    narration = narration or ["In 1954 this valley was a battlefield.", "Farmers cleared the trenches and sowed rice.",
                              "Today the fields cover the old lines."]
    return Script(topic="Dien Bien Phu", title=title, hook_text=hook,
                  scenes=[Scene(narration=n, search_query="valley", image_prompt="valley") for n in narration],
                  description="d", style="history", title_alternates=list(alts))


def test_the_dec_22_case_only_the_hook_and_title_trip_the_check():
    sc = _script()
    assert S.recent_violence_reason(sc, ARTICLE)
    assert not S.recent_violence_reason(S.replace(sc, title="", hook_text=""), ARTICLE)


def test_a_clean_alternate_title_and_a_clean_hook_replace_the_flagged_ones():
    sc = _script(alts=["Dien Bien Phu: the valley that became rice farms"])
    healed = S.heal_headline(sc, ARTICLE)
    assert healed is not sc
    assert not S.recent_violence_reason(healed, ARTICLE)
    assert healed.title == "Dien Bien Phu: the valley that became rice farms"
    assert "war" not in healed.hook_text.lower() and healed.hook_text
    assert [x.narration for x in healed.scenes] == [x.narration for x in sc.scenes]   # narration untouched


def test_a_clean_title_with_only_a_flagged_hook_gets_a_clean_hook():
    sc = _script(title="Dien Bien Phu's Valley Now Grows Rice")
    healed = S.heal_headline(sc, ARTICLE)
    assert healed.title == sc.title and "war" not in healed.hook_text.lower()
    assert not S.recent_violence_reason(healed, ARTICLE)


def test_when_the_narration_tells_the_violence_the_place_is_still_skipped():
    sc = _script(narration=["In 1954 soldiers opened fire and hundreds were killed.", "The valley lay in ruins."],
                 alts=["Dien Bien Phu: the valley that became rice farms"])
    assert S.heal_headline(sc, ARTICLE) is sc


def test_when_every_candidate_title_is_flagged_the_place_is_still_skipped():
    sc = _script(alts=["Dien Bien Phu war that ended French rule", "A deadly siege at Dien Bien Phu"])
    assert S.heal_headline(sc, ARTICLE) is sc


def test_a_script_that_passes_is_returned_unchanged():
    sc = _script(hook="Rice grows where trenches were", title="Dien Bien Phu's Valley Now Grows Rice")
    assert S.heal_headline(sc, ARTICLE) is sc


def test_the_violence_check_runs_before_images_and_the_voice(monkeypatch):
    import inspect
    from purffle_shorts import pipeline as P
    src = inspect.getsource(P.Studio.draft)
    assert src.index("heal_headline") < src.index("_length_before_voice")


# ---- the prompt
@pytest.mark.parametrize("style", ["history", "place"])
def test_story_prompts_say_to_use_pre_1900_history(style):
    _s, user = build_prompt("Fort San Diego", style, Settings(), [])
    assert "before 1900" in user and "wars" in user


def test_a_non_story_prompt_has_no_history_rule():
    _s, user = build_prompt("space", "facts", Settings(), [])
    assert "before 1900" not in user


# ---- the article check
DIEN = ("Điện Biên Phủ is a ward in Điện Biên province, Vietnam. It is widely known for the Battle of Điện Biên Phủ "
        "in 1954, fought between the Việt Minh forces and the French Union forces. The battle ended French colonial "
        "rule in Indochina. During the campaign, Việt Minh troops surrounded the French garrison. The siege lasted "
        "fifty-six days in 1954. The garrison surrendered in May 1954. The ward has rice fields. " * 3)
CORREGIDOR = ("Corregidor is an island at the entrance of Manila Bay in the Philippines. It was fortified during the "
              "American colonial period. During World War II, Corregidor played an important role during the "
              "invasion and liberation of the Philippines from the Imperial Japanese Army. The island was heavily "
              "bombarded in 1945 during the Pacific War, and the ruins are a military memorial. It has a lighthouse. ")
FORT_SANTIAGO = ("Fort Santiago is a citadel in Intramuros, Manila. It was built in 1590 by the Spanish colonial "
                 "government on the site of a Rajah's fort from the 16th century. The fortress held prisoners for "
                 "centuries under the Spanish empire. In 1898 it passed to the Americans. During World War II the "
                 "Japanese forces used it as a prison, and it was bombed in 1945. ")
FAMEN = ("Famen Temple is a Buddhist temple in Shaanxi, China, built in the Eastern Han dynasty. In 874 AD an "
         "emperor of the Tang dynasty received a finger bone relic here. The temple was rebuilt in the 16th century. "
         "In 1987 the crypt was found. ")


@pytest.mark.parametrize("text", [DIEN, CORREGIDOR])
def test_a_twentieth_century_battle_article_is_rejected(text):
    assert "20th-century battle" in topics.war_article_reason(text)
    assert topics.story_place_check("X", text * 20)[0] in ("modern war", "no real history")


@pytest.mark.parametrize("text", [FORT_SANTIAGO, FAMEN, ""])
def test_a_place_with_centuries_of_history_and_one_war_chapter_passes(text):
    assert topics.war_article_reason(text) == ""
    assert topics.war_article_reason(text * 8) == ""
