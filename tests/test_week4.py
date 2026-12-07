"""Week-4 analytics (retention 60.1%, average view 0:23 down from 0:28):
1. "Mosque survived centuries? #shorts" and "Mosque's minaret after pilgrimage #shorts" went out with no place name;
2. a person scores only paired with a dramatic event, and a title leads with the place or the event;
3. the middle of the story: a second hook near the 20th second, no long run of background facts."""

import pytest

from purffle_shorts import script as S
from purffle_shorts.config import Settings
from purffle_shorts.pipeline import final_title, place_title
from purffle_shorts.script import Scene, Script, headline_score, name_tokens, names_reason, starts_with_person

# ------------------------------------------------------------------ 1. the titles that went out
MOSQUE_1 = "Mosque survived centuries? #shorts"
MOSQUE_2 = "Mosque's minaret after pilgrimage #shorts"


def test_the_two_exact_titles_name_no_place_and_the_rule_says_so():
    itchan = name_tokens("Itchan Kala", "Itchan Kala, Khiva, Uzbekistan")
    friday = name_tokens("Old Friday Mosque", "Old Friday Mosque, Malé, Maldives")
    assert names_reason("Mosque survived centuries?", itchan) != ""           # "mosque" is a generic word
    assert names_reason("Mosque's minaret after pilgrimage", friday) != ""
    assert names_reason("Itchan Kala's mosque survived centuries", itchan) == ""


def test_a_title_with_a_year_no_longer_hands_the_title_to_the_nameless_hook():
    """The Dec 2 path: the claim-checked title had "10th-century" in it, place_title swapped in the on-screen hook."""
    out = place_title("How did a 10th‑century mosque survive centuries using stone?", "Itchan Kala",
                      fallback="Mosque survived centuries?")
    assert "Itchan Kala" in out and out != MOSQUE_1 and out.endswith("#shorts")
    assert "10th" not in out and len(out) <= 68


def test_the_dec_3_path_the_hook_replaced_a_17th_century_title():
    out = place_title("Coral Minaret Stands Beside 17th‑Century Cemetery", "Old Friday Mosque",
                      fallback="Mosque's minaret after pilgrimage")
    assert "Old Friday Mosque" in out and out != MOSQUE_2 and "17th" not in out


def test_final_title_passes_the_place_through():
    s = Script(topic="Old Friday Mosque", title="Coral Minaret Stands Beside 17th‑Century Cemetery",
               hook_text="Mosque's minaret after pilgrimage", description="", style="history", scenes=[])
    assert "Old Friday Mosque" in final_title(s, Settings(), place="Old Friday Mosque")


@pytest.mark.parametrize("text,place", [("Why did Punakha Dzong burn?", "Punakha Dzong"),
                                        ("Raiders sacked Mandu in one night", "Mandu")])
def test_a_title_that_already_names_the_place_is_unchanged(text, place):
    assert place_title(text, place, fallback="x y z") == f"{text} #shorts"


def test_a_headline_with_no_place_and_no_fitting_alternative_gets_the_place_on_the_end():
    out = place_title("Mosque survived centuries?", "Old Friday Mosque", fallback="")
    assert out == "Mosque survived centuries? | Old Friday Mosque #shorts"


def test_a_too_long_headline_is_never_cut_into_a_nameless_one():
    out = place_title("A coral mosque kept its tall minaret standing for centuries after storm and war", "Itchan Kala",
                      fallback="")
    assert "Itchan Kala" in out and len(out) <= 68


# ------------------------------------------------------------------ 2. a person scores only with an event
NAMES = name_tokens("Mandu", "Mandu, Madhya Pradesh, India")


def test_a_person_without_an_event_scores_nothing_for_being_a_person():
    assert headline_score("King Devanampiyatissa Meets Mahinda") <= 1.0           # no 2.5 bonus for the name alone
    assert headline_score("The kingdom loved Baz Bahadur") < 1.0
    assert headline_score("Baz Bahadur lost Mandu in a surprise attack") > headline_score("Baz Bahadur loved music")


def test_a_person_paired_with_a_dramatic_event_still_earns_the_bonus():
    with_name = headline_score("A short trip to Lisbon killed Ibrahim Iskandar")
    without = headline_score("A short trip to Lisbon killed a king")
    assert with_name > 0.0 and with_name - without >= 1.0


@pytest.mark.parametrize("title", ["King Devanampiyatissa Meets Mahinda", "Ngawang Namgyal built a fortress in the clouds",
                                   "Kellie-Smith died on a short trip to Lisbon", "Sultan Mahmud rebuilt the walls"])
def test_a_title_may_not_open_with_a_persons_name(title):
    assert starts_with_person(title, NAMES)
    assert S.vague_hook_reason(title, "title", NAMES) != ""


@pytest.mark.parametrize("title", ["Mandu falls to a spy's betrayal", "Why did Mandu's sultan fall?",
                                   "A spy's betrayal cost Mandu its walls"])
def test_a_title_that_leads_with_the_place_or_the_event_is_fine(title):
    assert not starts_with_person(title, NAMES)
    assert S.vague_hook_reason(title, "title", NAMES) == ""
    assert not starts_with_person("Punakha Dzong also protected the remains", name_tokens("Punakha Dzong"))


def test_the_place_led_title_outranks_the_person_led_one():
    lead_place = headline_score("Mandu falls to a spy's betrayal", NAMES)
    lead_person = headline_score("King Devanampiyatissa Meets Mahinda", NAMES)
    assert lead_place > lead_person + 4


def test_title_case_is_not_read_as_a_name():
    assert not starts_with_person("Coral Minaret Stands Beside Cemetery", name_tokens("Old Friday Mosque"))
    assert not S.names_a_person("Coral Minaret Stands Beside Cemetery")


def test_the_prompts_lead_with_the_place_or_the_event():
    from purffle_shorts import factcheck as F
    for text in (S.STAKES_RULE, F._HEADLINE_RULES):
        assert "obscure person" in text and "LEAD with the place or the event" in text.replace("  ", " ") \
            or "lead with the place or the event" in text


# ------------------------------------------------------------------ 3. the middle of the story
def _story(*lines):
    return Script(topic="t", title="t", hook_text="h", description="d", style="history",
                  scenes=[Scene(x, "q") for x in lines])


HOOKED = _story(
    "How did a village vanish in a single night?",
    "The river town of Mandu sat above the valley. Its sultans built walls of red stone around it.",
    "Merchants filled its markets. Scholars filled its halls. A queen kept a library there.",
    "But then the river rose and nobody came back for the harvest. So why did the gates stay shut?",
    "Raiders sacked the lower town. The survivors climbed to the fort. They never came down again.",
    "Today only the walls remain, and the wind. Which ruin would you visit first?")


FLAT = _story(
    "Mandu is a town in a valley of the Vindhya range.",
    "The town has red stone walls and a mosque with a wide courtyard.",
    "The mosque has many pillars and a tall dome in the old style.",
    "The walls enclose a lake, a palace and a long road to the gate.",
    "The palace has several halls and an old garden with trees and paths.",
    "There are also tombs near the lake and a market in the lower town.",
    "The valley is green in summer and brown in winter, and the road is long.")


def test_the_prompt_asks_for_a_second_hook_and_short_background_runs():
    sys_, user = S.build_prompt("Mandu", "history", Settings(), avoid=[], context="x" * 50)
    assert "SECOND HOOK" in user and "about 20 seconds in" in user
    assert "TWO sentences of background facts in a row" in user
    _, place_user = S.build_prompt("Mandu", "place", Settings(), avoid=[], context="x" * 50)
    assert "SECOND HOOK" in place_user


def test_a_story_with_a_turn_at_20_seconds_and_no_long_background_run_is_clean():
    assert S.mid_story_problems(HOOKED) == []


def test_a_flat_story_is_flagged_twice():
    problems = S.mid_story_problems(FLAT)
    assert any("second hook" in p for p in problems) and any("background in a row" in p for p in problems)


def test_the_lint_reports_them_for_a_story():
    assert any("second hook" in m for m in S.lint_script(FLAT, Settings()))


def test_other_formats_are_not_checked():
    s = _story("Hello there.")
    s.style = "facts"
    assert S.mid_story_problems(s) == []
