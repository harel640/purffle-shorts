"""Nov 27 19:00 and Nov 29 09:00 failed because the weekly list ran dry and the niche fallback kept landing on
Hampi and Pulga, made within the last 90 days - each run spent a script, a claim check and a rewrite first.
The launcher now asks `list-status` how many places are usable (to top the list up), and a niche topic names
its place BEFORE the script and rejects a used or held one."""

import json
import logging
from datetime import datetime, timedelta, timezone

import pytest

from purffle_shorts import cli, topics as T
from purffle_shorts.config import Settings
from purffle_shorts.history import History
from purffle_shorts.media import SkipTopic


def _list(tmp_path, places, days_old=1):
    gen = (datetime.now(timezone.utc) - timedelta(days=days_old)).isoformat(timespec="seconds")
    p = tmp_path / "topic-list.json"
    p.write_text(json.dumps({"generated": gen, "places": places}), encoding="utf-8")
    return p


def _p(name, country, **kw):
    return {"rank": 1, "place": name, "region": "", "country": country, "wikipedia_title": name, **kw}


# ------------------------------------------------------------------ list-status
def test_list_status_counts_usable_used_recent_and_held_places(tmp_path):
    places = [_p("Gokarna", "India"), _p("Kumbhalgarh", "India"), _p("Hampi", "India"), _p("Nisa", "Turkmenistan"),
              _p("Otrar", "Kazakhstan"), _p("Takeda", "Japan")]
    s = Settings(topic_list_file=str(_list(tmp_path, places)), place_country_gap_days=0, place_country_week_max=2)
    h = History(tmp_path / "history.db")
    stamp = json.loads((tmp_path / "topic-list.json").read_text())["generated"][:10]
    h.claim_topic(f"list:{stamp}:Nisa|Turkmenistan")                   # used
    h.add_video(status="uploaded", title="x", resolved_place="Hampi, India", country="India")   # made recently
    h.add_video(status="uploaded", title="y", resolved_place="Somewhere, India", country="India")   # India: 2 this week
    st = T.list_status(s, h)
    assert (st["total"], st["used"], st["recent"], st["waiting"], st["usable"]) == (6, 1, 1, 2, 2), st


def test_list_status_says_why_there_is_no_list(tmp_path):
    h = History(tmp_path / "history.db")
    for s, text in ((Settings(), "no topic list"), (Settings(topic_list_file=str(tmp_path / "x.json")), "not found"),
                    (Settings(topic_list_file=str(_list(tmp_path, [_p("A", "India")], days_old=30))), "stale")):
        st = T.list_status(s, h)
        assert st["usable"] == 0 and text in st["why"]


def test_list_status_does_not_claim_anything(tmp_path):
    s = Settings(topic_list_file=str(_list(tmp_path, [_p("Gokarna", "India")])))
    h = History(tmp_path / "history.db")
    T.list_status(s, h)
    assert T.from_list(s, h).place == "Gokarna"                          # still free to pick


def test_the_list_status_command_prints_one_line_for_the_launcher(tmp_path, capsys, monkeypatch):
    s = Settings(topic_list_file=str(_list(tmp_path, [_p("Gokarna", "India"), _p("Nisa", "Turkmenistan")])),
                 data_dir=str(tmp_path))
    assert cli.cmd_list_status(None, s) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("LIST usable=2 waiting=0 used=0 recent=0 total=2")


# ------------------------------------------------------------------ niche place resolved before the script
class _LLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete_json(self, system, user, schema=None, **kw):
        self.prompts.append(user)
        return {"places": self.replies.pop(0)}


def _cand(place, country, title=None):
    return {"place": place, "region": "", "country": country, "wikipedia_title": title or place}


def _pages(monkeypatch, pages):
    monkeypatch.setattr(T, "article_page", lambda title, lang="en", max_chars=5000, strict=False: pages.get(title))


STORY = ("The fortress was besieged in 1565 and its kingdom fell after a dynasty of rulers lost the war. " * 60)


def _page(title, lat, lon):
    return {"title": title, "lat": lat, "lon": lon, "text": STORY, "url": ""}      # a real, storied article


PAGES = {"Hampi": _page("Hampi", 15.335, 76.462), "Pulga": _page("Pulga", 32.0, 77.3),
         "Nisa": _page("Nisa, Turkmenistan", 37.9, 58.2)}


def test_a_place_made_in_the_last_90_days_is_rejected_before_any_script(tmp_path, monkeypatch, caplog):
    h = History(tmp_path / "history.db")
    h.add_video(status="uploaded", title="x", resolved_place="Hampi, India", country="India", wiki_page="Hampi",
                lat=15.335, lon=76.462)
    h.add_video(status="uploaded", title="y", resolved_place="Pulga, Himachal Pradesh, India", country="India",
                wiki_page="Pulga", lat=32.0, lon=77.3)
    _pages(monkeypatch, PAGES)
    llm = _LLM([_cand("Hampi", "India"), _cand("Pulga", "India"), _cand("Nisa", "Turkmenistan", "Nisa")])
    with caplog.at_level(logging.INFO, logger="purffle"):
        t = T.niche_place(llm, Settings(), h, "offbeat towns in Asia")
    assert t.place == "Nisa" and t.wiki_title == "Nisa, Turkmenistan" and (t.lat, t.lon) == (37.9, 58.2)
    assert t.source == "niche" and t.key == "" and t.subject == "Nisa, Turkmenistan"
    assert "Hampi, India rejected before the script" in caplog.text


def test_the_prompt_names_the_places_made_in_the_last_90_days(tmp_path, monkeypatch):
    h = History(tmp_path / "history.db")
    h.add_video(status="uploaded", title="x", resolved_place="Hampi, India", country="India")
    _pages(monkeypatch, PAGES)
    llm = _LLM([_cand("Nisa", "Turkmenistan", "Nisa")])
    T.niche_place(llm, Settings(), h, "offbeat towns in Asia")
    assert "Hampi, India" in llm.prompts[0] and "last 90 days" in llm.prompts[0]
    assert "offbeat towns in Asia" in llm.prompts[0]


def test_a_second_round_avoids_what_the_first_one_proposed(tmp_path, monkeypatch):
    h = History(tmp_path / "history.db")
    h.add_video(status="uploaded", title="x", resolved_place="Hampi, India", country="India", wiki_page="Hampi")
    _pages(monkeypatch, PAGES)
    llm = _LLM([_cand("Hampi", "India")], [_cand("Nisa", "Turkmenistan", "Nisa")])
    assert T.niche_place(llm, Settings(), h, "x").place == "Nisa"
    assert len(llm.prompts) == 2 and "Hampi, India" in llm.prompts[1]


def test_a_held_country_is_rejected_and_named_in_the_prompt(tmp_path, monkeypatch):
    h = History(tmp_path / "history.db")
    for i in range(2):
        h.add_video(status="uploaded", title=str(i), resolved_place=f"Other{i}, India", country="India")
    _pages(monkeypatch, PAGES)
    s = Settings(place_country_week_max=2)
    llm = _LLM([_cand("Pulga", "India"), _cand("Nisa", "Turkmenistan", "Nisa")])
    assert T.niche_place(llm, s, h, "x").place == "Nisa"
    assert "India" in llm.prompts[0] and "enough videos this week" in llm.prompts[0]


def test_nothing_new_to_propose_skips_without_writing_a_script(tmp_path, monkeypatch):
    h = History(tmp_path / "history.db")
    h.add_video(status="uploaded", title="x", resolved_place="Hampi, India", country="India", wiki_page="Hampi")
    h.add_video(status="uploaded", title="y", resolved_place="Pulga, India", country="India", wiki_page="Pulga")
    _pages(monkeypatch, PAGES)
    llm = _LLM([_cand("Hampi", "India"), _cand("Pulga", "India")], [_cand("Hampi", "India")])
    with pytest.raises(SkipTopic) as e:
        T.niche_place(llm, Settings(), h, "x")
    assert "Hampi" in str(e.value) and "Pulga" in str(e.value)


def test_a_missing_article_is_rejected(tmp_path, monkeypatch):
    h = History(tmp_path / "history.db")
    _pages(monkeypatch, PAGES)
    llm = _LLM([_cand("Nowhere Fort", "India"), _cand("Nisa", "Turkmenistan", "Nisa")])
    assert T.niche_place(llm, Settings(), h, "x").place == "Nisa"


def test_an_llm_outage_leaves_the_old_way_in_charge(tmp_path):
    class Down:
        def complete_json(self, *a, **k):
            raise RuntimeError("all providers failed")
    assert T.niche_place(Down(), Settings(), History(tmp_path / "history.db"), "x") is None


def test_draft_names_the_niche_place_before_writing_the_script(tmp_path, monkeypatch):
    from purffle_shorts import pipeline as P
    calls = []

    def stop(*a, **k):
        calls.append("script")
        raise RuntimeError("stop here")

    placed = T.Topic("Nisa, Turkmenistan", "niche", wiki_title="Nisa, Turkmenistan", place="Nisa",
                     country="Turkmenistan", lat=37.9, lon=58.2)
    monkeypatch.setattr(T, "niche_place", lambda *a, **k: (calls.append("place") or placed))
    monkeypatch.setattr(P, "write_script", stop)
    monkeypatch.setattr(P, "grounding_article", lambda pick, lang="en": ("Nisa text " * 50, "http://x"))
    monkeypatch.setattr(P, "pick_topic", lambda *a, **k: T.Topic("offbeat towns in Asia", "niche"))
    s = Settings(data_dir=str(tmp_path), visual_sources=["wikimedia"], safety_filter=False, script_review="off")
    st = P.Studio(s)
    monkeypatch.setattr(P.Studio, "llm", property(lambda self: object()))
    with pytest.raises(RuntimeError):
        st.draft()
    assert calls == ["place", "script"]
    assert st._pick.place == "Nisa" and st._pick.wiki_title == "Nisa, Turkmenistan"


# ------------------------------------------------------------------ Dec 7: pacing relaxed as a last resort
def _held(tmp_path, extra=None):
    """A list whose only place is held by pacing (2 India videos this week)."""
    h = History(tmp_path / "history.db")
    for i in range(2):
        h.add_video(status="uploaded", title=str(i), resolved_place=f"Other{i}, India", country="India")
    s = Settings(topic_list_file=str(_list(tmp_path, [_p("Kangra Fort", "India")])), place_country_week_max=2,
                 **(extra or {}))
    return s, h


def test_a_held_list_place_waits_by_default(tmp_path):
    s, h = _held(tmp_path)
    assert T.from_list(s, h) is None and T.list_status(s, h)["usable"] == 0


def test_relaxed_pacing_takes_the_held_place_and_says_so(tmp_path, caplog):
    s, h = _held(tmp_path, {"relax_pacing": True})
    with caplog.at_level(logging.INFO, logger="purffle"):
        t = T.from_list(s, h)
    assert t.place == "Kangra Fort" and "pacing relaxed" in caplog.text


def test_relaxed_pacing_does_not_relax_the_90_day_rule(tmp_path):
    s, h = _held(tmp_path, {"relax_pacing": True})
    h.add_video(status="uploaded", title="k", resolved_place="Kangra Fort, India", country="India", wiki_page="Kangra Fort")
    assert T.from_list(s, h) is None


def test_relaxed_pacing_lets_the_niche_fallback_use_a_held_country(tmp_path, monkeypatch):
    h = History(tmp_path / "history.db")
    for i in range(2):
        h.add_video(status="uploaded", title=str(i), resolved_place=f"Other{i}, India", country="India")
    _pages(monkeypatch, {"Pulga": PAGES["Pulga"]})
    s = Settings(place_country_week_max=2, relax_pacing=True)
    llm = _LLM([_cand("Pulga", "India")])
    assert T.niche_place(llm, s, h, "x").place == "Pulga"
    assert "enough videos this week" not in llm.prompts[0]


def test_relax_pacing_is_an_environment_setting(monkeypatch):
    from purffle_shorts.config import Settings as S
    monkeypatch.setenv("RELAX_PACING", "true")
    assert S.from_env().relax_pacing is True
    monkeypatch.delenv("RELAX_PACING")
    assert S.from_env().relax_pacing is False
