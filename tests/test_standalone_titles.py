"""Nov 30 09:00 (Punakha Dzong): no candidate was supported, and the last-resort title was a bare sentence cut
from the middle of the story - "It also protected the sacred remains of Ngawang Namgyal" - which went out as the
video's title. A title or on-screen hook must stand alone: no pronoun or connector first, and it names the place or
a person. The fallback rewrites the best sentence into such a title and claim-checks it."""

import json

import pytest

from purffle_shorts import factcheck as F
from purffle_shorts.script import (Scene, Script, detached_reason, name_tokens, names_a_person, names_reason,
                                   standalone_rewrite, vague_hook_reason)

BAD = "It also protected the sacred remains of Ngawang Namgyal"
NAMES = name_tokens("Punakha Dzong", "Punakha Dzong, Bhutan")


# ------------------------------------------------------------------ the rule
def test_the_exact_title_that_went_out_is_rejected():
    assert detached_reason(BAD) and "'it'" in detached_reason(BAD)
    assert vague_hook_reason(BAD, "title") != "" and vague_hook_reason(BAD, "hook_text") != ""
    assert vague_hook_reason(BAD, "title", NAMES) != ""


@pytest.mark.parametrize("start", ["It", "This", "That", "They", "He", "She", "Also", "However", "And", "But",
                                   "Later", "Its", "Their", "Then", "Meanwhile"])
def test_a_pronoun_or_connector_start_is_rejected(start):
    text = f"{start} protected Punakha Dzong for centuries"
    assert detached_reason(text) and vague_hook_reason(text, "title", NAMES) != ""
    assert vague_hook_reason(text, "hook_text") != ""


@pytest.mark.parametrize("text", ["Why did Punakha Dzong burn?", "Ngawang Namgyal built a fortress in the clouds",
                                  "How did a monk outwit an army at Punakha?"])
def test_a_headline_that_names_the_place_or_a_person_stands_alone(text):
    assert detached_reason(text) == "" and names_reason(text, NAMES) == ""


@pytest.mark.parametrize("text", ["Who guarded the gold?", "How did a monk outwit an army?",
                                  "A fortress that was built in a year", "Dzong on fire"])    # "Dzong" is generic
def test_a_headline_that_names_nobody_is_rejected(text):
    assert "neither the place nor a person" in vague_hook_reason(text, "title", NAMES)
    assert "neither the place nor a person" in vague_hook_reason(text, "hook_text", NAMES)


def test_names_a_person_needs_a_name_not_an_acronym_or_a_demonym():
    assert names_a_person("Ngawang Namgyal founded it") and names_a_person("A tale of Kellie-Smith")
    assert not names_a_person("An earthquake in the first decade BC destroyed the city")
    assert not names_a_person("Did a Scottish planter's dream die?")
    assert not names_a_person("Why did the city fall?")


# ------------------------------------------------------------------ the rewrite
def test_the_bad_sentence_is_rewritten_to_stand_alone():
    out = standalone_rewrite(BAD, "Punakha Dzong")
    assert out == "Punakha Dzong also protected the sacred remains of Ngawang Namgyal"
    assert detached_reason(out) == "" and names_reason(out, NAMES) == ""


@pytest.mark.parametrize("sentence,want", [
    ("Later it was rebuilt after a fire", "Punakha Dzong was rebuilt after a fire"),
    ("However, its walls held for centuries", "Punakha Dzong's walls held for centuries"),
])
def test_connectors_go_and_it_becomes_the_place(sentence, want):
    assert standalone_rewrite(sentence, "Punakha Dzong") == want


def test_he_she_they_are_never_guessed():
    for s in ("He also guarded the sacred remains", "She built the fort", "They fled to Tibet", "Their army returned",
              "But this fortress never fell", "That year the river rose"):
        assert standalone_rewrite(s, "Punakha Dzong") == ""


def test_a_sentence_naming_nobody_gets_the_place_put_on_the_end():
    assert standalone_rewrite("An earthquake destroyed the city", "Nisa") == "An earthquake destroyed the city in Nisa"
    assert standalone_rewrite("Monks guard the relics", "") == "Monks guard the relics"      # nothing to add


# ------------------------------------------------------------------ the fallback inside the claim check
SOURCE = ("Punakha Dzong is the administrative centre of Punakha District in Bhutan. The dzong was built in 1637 "
          "by Ngawang Namgyal. It also protected the sacred remains of Ngawang Namgyal. A fire burned the dzong "
          "in 1986.")
SAFE = "protected the sacred remains of Ngawang Namgyal"


class FakeLLM:
    """Supports an item when a key of ``table`` is in its text; every headline call returns nothing."""

    def __init__(self, table):
        self.table, self.batches = table, []

    def complete_json(self, system, user, schema=None, **k):
        if schema is F.HEADLINE_SCHEMA:
            return {"titles": [], "hooks": [], "openings": []}
        items = json.loads(user.rsplit("ITEMS:\n", 1)[1])
        self.batches.append(items)
        out = []
        for it in items:
            quote = next((q for key, q in self.table.items() if key in it["text"]), "")
            out.append({"id": it["id"], "verdict": "supported" if quote else "unsupported", "quote": quote,
                        "unsupported_part": "" if quote else it["text"]})
        return {"items": out}


def _script():
    return Script(topic="Punakha Dzong", title="Why is a dzong a fortress?", hook_text="", description="",
                  style="history", scenes=[Scene("It also protected the sacred remains of Ngawang Namgyal.", "q")])


def test_the_fallback_title_is_a_standalone_rewrite_that_is_claim_checked():
    table = {SAFE: "It also protected the sacred remains of Ngawang Namgyal."}
    llm = FakeLLM(table)
    s, report = F.verify_claims(llm, _script(), SOURCE, place_words="Punakha Dzong Bhutan",
                                place_name="Punakha Dzong")
    assert s.title != BAD and detached_reason(s.title) == "" and names_reason(s.title, NAMES) == ""
    assert s.title == "Punakha Dzong also protected the sacred remains of Ngawang Namgyal"
    # the rewrite itself was judged as a TITLE by the checker, and is a supported row of the report
    asked = [it["text"] for batch in llm.batches for it in batch if it.get("role") == "TITLE"]
    assert s.title in asked
    row = next(r for r in report["items"] if r.get("rewritten") and r["kind"] == "title")
    assert row["verdict"] == "supported" and row["text"] == s.title


def test_a_rewrite_the_checker_does_not_support_is_not_used():
    table = {"A fire burned": "A fire burned the dzong"}               # nothing supports "...protected the remains..."
    s = Script(topic="Punakha Dzong", title="Why?", hook_text="", description="", style="history",
               scenes=[Scene("A fire burned the dzong.", "q")])
    out, _ = F.verify_claims(FakeLLM(table), s, SOURCE, place_words="Punakha Dzong", place_name="Punakha Dzong")
    assert out.title == "A fire burned the dzong in Punakha Dzong"      # the supported sentence, naming the place


def test_a_candidate_that_cannot_stand_alone_is_never_used():
    class Cand(FakeLLM):
        def complete_json(self, system, user, schema=None, **k):
            if schema is F.HEADLINE_SCHEMA:
                return {"titles": ["It also protected the sacred remains of Ngawang Namgyal"], "hooks": [],
                        "openings": []}
            return super().complete_json(system, user, schema, **k)

    table = {SAFE: "It also protected the sacred remains of Ngawang Namgyal."}
    out, _ = F.verify_claims(Cand(table), _script(), SOURCE, place_words="Punakha Dzong Bhutan",
                             place_name="Punakha Dzong")
    assert out.title != BAD and detached_reason(out.title) == ""


def test_the_headline_prompts_ask_for_standalone_titles():
    assert "STAND ALONE" in F._HEADLINE_RULES and "It, This, That, They, He, She" in F._HEADLINE_RULES
