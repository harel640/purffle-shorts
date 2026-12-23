"""The ambient beds are stored in the repo and match their SHA-256 pins (no build-time download)."""

import hashlib
from pathlib import Path

from purffle_shorts import ambience

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "ambience"


def _sums() -> dict[str, str]:
    return {line.split()[1]: line.split()[0] for line in (ASSETS / "SHA256SUMS").read_text().splitlines() if line.strip()}


def test_every_bed_has_a_stored_file_with_a_pinned_hash():
    sums = _sums()
    for name, (fname, _lufs) in ambience.FILES.items():
        assert fname in sums, f"{name}: {fname} is not pinned"
        data = (ASSETS / fname).read_bytes()
        assert not data.startswith(b"version https://git-lfs"), f"{fname} is an LFS pointer, not the recording"
        assert hashlib.sha256(data).hexdigest() == sums[fname], f"{fname} does not match its pin"


def test_the_four_place_beds_are_all_present():
    assert set(ambience.FILES) == {"temple", "stream", "sea", "forest"}


def test_every_file_is_documented_with_its_commons_page_and_licence():
    text = (ASSETS / "SOURCES.md").read_text(encoding="utf-8")
    for fname in _sums():
        assert f"`{fname}`" in text
    assert "File:Waves.ogg" in text and "PD-self" in text


def test_beach_places_use_the_sea_bed_when_its_file_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("AMBIENCE_DIR", str(ASSETS))
    b = ambience.for_place(30.0, "Hashima Island", "an island off the coast")
    assert b.name == "sea" and b.lufs == -24.7 and str(ASSETS.resolve()) in " ".join(b.inputs) or "sea.ogg" in " ".join(b.inputs)


def test_a_missing_file_still_falls_back_to_wind(tmp_path, monkeypatch):
    monkeypatch.setenv("AMBIENCE_DIR", str(tmp_path))
    assert ambience.for_place(30.0, "an island on the coast").name == "wind"
