"""Dec 10 14:00, attempt 3: Bidar Fort was skipped - "topic centred on recent violence or deaths: 'Died' in 'Bidar Fort:
How a Ruler Died Inside His Own Palace' - the article dates it: 'The song "Ishq Sufiyaana" from the hit Bollywood film
of 2011, The Dirty Picture was shot ...'". The dating sentence is about a film (and "shot" is a violence word); it
neither tells the ruler's death nor dates it. Only article sentences that describe the event date it."""

import pytest

from purffle_shorts.script import Scene, Script, _tells_an_event, recent_violence_reason

FILM = ('The song "Ishq Sufiyaana" from the hit Bollywood film of 2011, The Dirty Picture was shot at the fort, '
        'which draws film crews and tourists.')
HISTORY = (
    "Bidar Fort is a fort in the city of Bidar in Karnataka, India. It was built by the Bahmani Sultanate in the "
    "15th century, when Ahmad Shah Wali moved his capital here from Gulbarga.\n\n"
    "The fort has a palace complex, the Rangin Mahal, and a lake. A Persian-style madrasa stood nearby.\n\n"
    + FILM)


def _bidar(*lines, title="Bidar Fort: How a Ruler Died Inside His Own Palace"):
    return Script(topic="Bidar Fort", title=title, hook_text="A sultan's last night", description="d", style="history",
                  scenes=[Scene(x, "q") for x in lines])


OLD_SCENES = ("In the 15th century the Bahmani sultans built a vast fort at Bidar.",
              "Its palaces held a court that spoke Persian.")


def test_the_exact_dec10_case_is_not_dated_2011_by_the_film_sentence():
    s = _bidar(*OLD_SCENES)
    assert recent_violence_reason(s, HISTORY) == ""


def test_without_the_film_sentence_the_old_history_around_it_also_passes():
    s = _bidar(*OLD_SCENES)
    assert recent_violence_reason(s, HISTORY.replace(FILM, "")) == ""


def test_the_same_title_in_a_script_with_no_date_at_all_is_still_blocked_as_undated():
    """The film no longer dates the death, but nothing else does either: the rule still fails closed."""
    s = _bidar("A ruler lived inside this palace.", "He left a great hall behind.")
    why = recent_violence_reason(s, HISTORY)
    assert why.startswith("violence or deaths not shown to be old history") and "2011" not in why


def test_a_real_death_sentence_in_the_article_still_dates_the_death():
    old = HISTORY + "\nIn 1487 Sultan Muhammad Shah III was murdered in the palace by his own courtiers."
    s = _bidar("The ruler died inside the palace.", "A courtier struck in 1487.")
    assert recent_violence_reason(s, old) == ""                         # the 1487 murder dates it: old
    recent = HISTORY + "\nIn 1962 a guard was killed inside the palace during a riot."
    s2 = _bidar("The ruler died inside the palace.", "A guard was killed there.")
    why = recent_violence_reason(s2, recent)
    assert why.startswith("recent violence or deaths") and "1962" in why


@pytest.mark.parametrize("sentence", [
    'The song "Ishq Sufiyaana" from the hit Bollywood film of 2011, The Dirty Picture was shot at the fort.',
    "A 2018 documentary on the palace shows how the ruler died.",
    "In the novel the sultan is killed in his palace in 1950.",
    "Tourists visit the palace where, guides say, the ruler died.",
    "The palace was restored in 2005 after the deaths of two workers were investigated.",
    "The museum shows a painting of the sultan's death.",
    "The televised series shot on location depicts the war.",
])
def test_sentences_about_films_books_tourism_restoration_are_not_events(sentence):
    assert not _tells_an_event(sentence)


@pytest.mark.parametrize("sentence", [
    "In 1487 Sultan Muhammad Shah III was murdered in the palace.",
    "The ruler died inside the palace in 1436 and his son took the throne.",
    "Soldiers opened fire on the crowd in 1960, killing dozens.",
])
def test_event_sentences_are_kept(sentence):
    assert _tells_an_event(sentence)


def test_a_modern_shooting_the_article_really_tells_still_blocks_the_script():
    article = HISTORY + "\nIn 1960 soldiers opened fire on protesters at the fort, killing several people."
    s = _bidar("Soldiers opened fire on the crowd at the fort.", title="The fort where soldiers opened fire")
    assert recent_violence_reason(s, article).startswith("recent violence or deaths")
