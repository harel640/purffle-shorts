"""Follow-ups to 5b5aaf4: the next claim-checked title before the hook; every filter rejection logged and counted."""

import logging

from purffle_shorts import pipeline as P
from purffle_shorts import topics as T
from purffle_shorts.cli import cmd_list_status  # noqa: F401
from purffle_shorts.history import History
from purffle_shorts.script import Script, Scene

PLACE = "Kokand Khanate Palace, Fergana Valley, Uzbekistan"
LONG = "Architect Mir Ubaydullo arranged 114 rooms around seven courtyards"          # 66 characters, the Dec 12 case
HOOK = "Mixed Russian-Uzbek interiors"


def test_dec_12_replay_tries_the_next_claim_checked_title_before_the_hook():
    out = P.place_title(LONG, PLACE, fallback=HOOK,
                        alternates=["Why did Kokand's khan build 114 rooms?", "Khudayar Khan's palace had seven courtyards"])
    assert out == "Why did Kokand's khan build 114 rooms? #shorts"
    assert HOOK not in out and len(out) <= P.TITLE_MAX


def test_an_alternate_that_names_nothing_gets_the_place_put_beside_it():
    out = P.place_title(LONG, PLACE, fallback=HOOK, alternates=["Why did the khan's mother refuse it?"])
    assert out == "Why did the khan's mother refuse it? | Kokand Khanate Palace #shorts"


def test_the_hook_is_the_last_resort_and_still_gets_the_place():
    out = P.place_title(LONG, PLACE, fallback=HOOK, alternates=[LONG + " again, in full detail"])
    assert out == "Mixed Russian-Uzbek interiors | Kokand Khanate Palace #shorts"


def test_no_alternates_behaves_as_before():
    assert P.place_title("Why did Kokand fall?", PLACE, fallback=HOOK) == "Why did Kokand fall? #shorts"


def test_final_title_hands_the_script_its_alternates():
    sc = Script(topic="t", title=LONG, hook_text=HOOK, scenes=[Scene(narration="x", search_query="q")], description="d",
                title_alternates=["Why did Kokand's khan build 114 rooms?"])
    assert P.final_title(sc, None, place=PLACE) == "Why did Kokand's khan build 114 rooms? #shorts"
    assert Script.from_dict(sc.to_dict()).title_alternates == sc.title_alternates
    assert Script.from_dict({"topic": "t", "title": "T", "hook_text": "h", "scenes": [], "description": "d"}).title_alternates == []


# ---- the rejection log
def test_rejections_are_counted_per_kind_for_a_week(tmp_path):
    h = History(tmp_path / "h.db")
    h.note_rejection("Puning", "economic statistics", "GDP", "niche")
    h.note_rejection("Shantou", "economic statistics", "GDP", "scout")
    h.note_rejection("Tiny Hut", "thin article", "2,000 chars", "niche")
    h._exec("INSERT INTO place_rejections (at, place, kind, reason, source) VALUES ('2020-01-01T00:00:00+00:00','Old','thin article','','')")
    assert h.rejection_counts(7) == {"economic statistics": 2, "thin article": 1}


def test_log_rejection_logs_place_and_reason_and_never_raises(tmp_path, caplog):
    h = History(tmp_path / "h.db")
    with caplog.at_level(logging.INFO):
        T.log_rejection(h, "Puning, China", "economic statistics", "GDP and billions", "niche")
        T.log_rejection(object(), "X", "thin article", "short", "niche")            # no note_rejection: still fine
    assert "FILTER REJECT [economic statistics] Puning, China: GDP and billions" in caplog.text
    assert h.rejection_counts(7) == {"economic statistics": 1}


def test_story_place_check_names_the_kind():
    assert T.story_place_check("X, Laos", "Old fort. " * 10)[0] == "thin article"
    assert T.story_place_check("X, Laos", "A market and a river. " * 300)[0] == "no real history"
    assert T.story_place_check("X, Laos", ("The fort was besieged in 1565 by a dynasty. " * 100))[0] == ""


def test_niche_place_counts_its_rejections(tmp_path, monkeypatch):
    h = History(tmp_path / "h.db")
    monkeypatch.setattr(T, "article_page", lambda title, lang="en", max_chars=5000, strict=False:
                        {"title": title, "lat": 1.0, "lon": 2.0, "text": "A pleasant market town. " * 50, "url": ""})

    class LLM:
        def complete_json(self, *a, **k):
            return {"places": [{"place": "Dull Town", "region": "R", "country": "Laos", "wikipedia_title": "Dull Town"}]}

    class St:
        language, relax_pacing, place_country_gap_days, place_country_week_max = "en", True, 3, 2

    try:
        T.niche_place(LLM(), St(), h, "towns", rounds=1)
    except Exception:
        pass
    assert h.rejection_counts(7) == {"thin article": 1}


def test_list_status_shows_the_weekly_rejection_counts(tmp_path, monkeypatch, capsys):
    from purffle_shorts import cli
    from purffle_shorts.config import Settings
    s = Settings(data_dir=str(tmp_path))
    (tmp_path / "data").mkdir(exist_ok=True)
    monkeypatch.setattr(T, "list_status", lambda *a, **k: {"usable": 3, "waiting": 1, "used": 0, "recent": 0, "total": 4,
                                                           "why": "", "generated": "2026-12-14T06:11:14+00:00"})
    h = History(s.data_path / "history.db")
    h.note_rejection("Puning", "economic statistics", "GDP", "niche")
    h.note_rejection("Dull", "thin article", "short", "niche")
    h.note_rejection("Dull2", "thin article", "short", "scout")
    cli.cmd_list_status(None, s)
    out = capsys.readouterr().out
    assert "LIST usable=3" in out and "rejected7d=thin_article:2,economic_statistics:1" in out
    h2 = History(tmp_path / "other.db")
    monkeypatch.setattr(cli, "History", lambda *a, **k: h2, raising=False)
