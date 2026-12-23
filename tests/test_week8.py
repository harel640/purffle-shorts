"""Week 8 (Dec 22): the grounded article must be about the listed place (Fort San Diego -> San Diego, California)."""

import logging

import pytest

from purffle_shorts import geo
from purffle_shorts import pipeline as P
from purffle_shorts.topics import Topic


def test_the_san_diego_case_is_outside_the_philippines():
    why = geo.wrong_article_reason("Fort San Diego", "Philippines", "San Diego", 32.715, -117.1625)
    assert "outside Philippines" in why and "San Diego" in why


@pytest.mark.parametrize("place,country,title,lat,lon", [
    ("Chittorgarh Fort", "India", "Chittor Fort", 24.8863, 74.647),
    ("Fort San Diego", "Philippines", "Fort San Diego", 10.29, 123.91),
    ("Dien Bien Phu", "Vietnam", "Điện Biên Phủ (ward)", 21.41, 103.045),
    ("Shuri Castle", "Japan", "Shuri Castle", 26.217, 127.719),
    ("Somewhere", "Atlantis", "Somewhere", 30.0, 90.0)])        # an unknown country: anywhere in Asia will do
def test_an_article_inside_the_country_passes(place, country, title, lat, lon):
    assert geo.wrong_article_reason(place, country, title, lat, lon) == ""


def test_an_unknown_country_still_has_to_be_in_asia():
    assert geo.wrong_article_reason("Somewhere", "Atlantis", "Somewhere", 32.7, -117.2)
    assert geo.wrong_article_reason("", "", "Somewhere", 30.0, 90.0) == ""


def test_the_country_aliases_resolve():
    assert geo.country_geometry("Burma").equals(geo.country_geometry("Myanmar"))
    assert geo.country_geometry("Viet Nam").equals(geo.country_geometry("Vietnam"))
    assert geo.country_geometry("Korea").equals(geo.country_geometry("South Korea"))
    assert not geo.country_geometry("India").equals(geo.country_geometry("Atlantis"))   # unknown -> all of Asia


# ---- real borders (Natural Earth 1:50m), 25 km tolerance
@pytest.mark.parametrize("place,country,title,lat,lon", [
    ("Koh Ker", "Vietnam", "Koh Ker", 13.775, 104.547),                     # Cambodia
    ("Karakol Fortress", "China", "Karakol", 42.49, 78.39),                 # Kyrgyzstan
    ("Geghard Monastery", "India", "Geghard", 40.1404, 44.8185),            # Armenia
    ("Fort San Diego", "Philippines", "San Diego", 32.715, -117.1625)])
def test_an_article_in_a_neighbouring_country_is_rejected(place, country, title, lat, lon):
    why = geo.wrong_article_reason(place, country, title, lat, lon)
    assert "km outside" in why


@pytest.mark.parametrize("place,country,title,lat,lon", [
    ("Fort Cornwallis", "Malaysia", "Fort Cornwallis", 5.4205, 100.3439),    # Penang, on the coast
    ("Koh Ker", "Cambodia", "Koh Ker", 13.775, 104.547),
    ("Shey Gompa", "India", "Shey Palace", 34.07, 77.65),                    # Ladakh
    ("Alishan Sacred Tree", "Taiwan", "Alishan", 23.51, 120.80),
    ("Singapore Old Fort", "Singapore", "Fort Canning", 1.2944, 103.8466),
    ("Hampi", "India", "Hampi", 15.335, 76.462),
    ("Male Friday Mosque", "Maldives", "Hukuru Miskiy", 4.175, 73.509),
    ("Fuvahmulah", "Maldives", "Fuvahmulah", -0.2932, 73.4236),             # a southern atoll (1:10m outline)
    ("Shuri Castle", "Japan", "Shuri Castle", 26.2169, 127.7194),
    ("Kashgar Old City", "China", "Kashgar", 39.47, 75.99),
    ("Ho Chi Minh Temple", "Burma", "x", 21.9, 96.1)])
def test_real_places_inside_their_country_pass(place, country, title, lat, lon):
    assert geo.wrong_article_reason(place, country, title, lat, lon) == ""


def test_the_25_km_tolerance_covers_a_coastal_site_but_not_a_neighbouring_country():
    assert geo.in_country(5.30, 100.28, "Malaysia")             # George Town's waterfront, inside
    assert geo.km_outside(5.0, 99.0, "Malaysia") > 25           # out at sea off Sumatra
    assert 0 < geo.km_outside(1.10, 103.90, "Singapore") <= 25  # just off Singapore's coast
    assert geo.km_outside(13.775, 104.547, "Vietnam") > 100     # Koh Ker is far from Vietnam


def test_without_coordinates_the_title_must_carry_the_distinctive_name():
    assert geo.wrong_article_reason("Kalinjar Fort", "India", "Kalinjar Fort", None, None) == ""
    assert geo.wrong_article_reason("Kalinjar Fort", "India", "Kalinjar", None, None) == ""
    assert geo.wrong_article_reason("Đại Nội Palace", "Vietnam", "Dai Noi", None, None) == ""    # accents folded
    why = geo.wrong_article_reason("Fort San Diego", "Philippines", "San Diego County", None, None)
    assert why == ""                                    # 'diego' is in the title: names match
    assert "does not contain" in geo.wrong_article_reason("Kalinjar Fort", "India", "Mehrangarh", None, None)


def test_a_place_with_only_generic_words_is_not_title_checked():
    assert geo.wrong_article_reason("The Old Fort", "India", "Anything", None, None) == ""


def _pick():
    return Topic(subject="Fort San Diego, Cebu, Philippines", source="list", wiki_title="San Diego",
                 place="Fort San Diego", country="Philippines")


def test_grounding_rejects_the_wrong_article_before_anything_is_written(monkeypatch):
    monkeypatch.setattr(P.topics, "article_page", lambda *a, **k: {
        "title": "San Diego", "url": "u", "text": "San Diego is a city in California. " * 50,
        "lat": 32.715, "lon": -117.1625})
    pick = _pick()
    with pytest.raises(P.WrongArticle) as e:
        P.grounding_article(pick)
    assert "wrong article" in str(e.value) and pick.source_full == ""
    assert P.failure_kind(e.value) == "rule"                      # a rule skip: the next place is tried


def test_grounding_accepts_the_right_article(monkeypatch):
    monkeypatch.setattr(P.topics, "article_page", lambda *a, **k: {
        "title": "Fort San Diego", "url": "u", "text": "Fort San Diego is a fort in Cebu. " * 50,
        "lat": 10.29, "lon": 123.91})
    text, url = P.grounding_article(_pick())
    assert url == "u" and text


def test_the_rejection_is_counted_as_wrong_article(tmp_path):
    from purffle_shorts import topics
    from purffle_shorts.history import History
    h = History(tmp_path / "h.db")
    topics.log_rejection(h, "Fort San Diego", "wrong article", "x", "list")
    assert h.rejection_counts(7) == {"wrong article": 1}


def test_the_skip_log_names_the_stage_it_stopped_in_not_visuals():
    import inspect
    src = inspect.getsource(P.Studio.make)
    assert "Skipped (visuals)" not in src and 'Skipped (%s)' in src
