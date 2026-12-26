import pytest

from clipper.boundaries import BoundaryConfig, choose_boundaries
from clipper.transcript import Sentence

SENTENCES = [
    Sentence(0.0, 4.0, "So this is the setup."),
    Sentence(4.0, 9.0, "And then everything went wrong."),
    Sentence(9.0, 13.5, "The whole thing exploded. [laughter]"),
    Sentence(13.5, 18.0, "I could not believe it."),
    Sentence(18.0, 24.0, "Anyway here is what happened next."),
]

CFG = BoundaryConfig(min_seconds=8.0, max_seconds=20.0)


def test_start_snaps_back_to_sentence_start():
    start, end, notes = choose_boundaries(5.2, 12.0, SENTENCES, [], [], CFG, source_duration=24.0)
    assert start == 4.0
    assert "start aligned to sentence" in notes
    assert end >= 13.5


def test_end_snaps_forward_to_sentence_end():
    start, end, _notes = choose_boundaries(2.0, 10.5, SENTENCES, [], [], CFG, source_duration=24.0)
    assert start == 0.0
    assert end >= 13.5  # 10.5 sits inside the 9.0-13.5 sentence


def test_laughter_gets_a_tail():
    sentences = [
        Sentence(0.0, 12.0, "The whole thing exploded. [laughter]"),
        Sentence(14.0, 19.0, "I could not believe it."),
    ]
    start, end, notes = choose_boundaries(2.0, 12.0, sentences, [], [], CFG, source_duration=24.0)
    assert "laughter tail added" in notes
    assert end >= 12.9  # the full 1.2s tail fits before the next sentence at 14.0
    assert end <= 14.0


def test_laughter_tail_stops_at_the_next_sentence_start():
    sentences = [
        Sentence(0.0, 10.0, "And then the pot exploded. [laughter]"),
        Sentence(10.6, 14.0, "I could not believe it."),
    ]
    start, end, notes = choose_boundaries(0.0, 10.0, sentences, [], [], CFG, source_duration=24.0)
    assert "laughter tail added" in notes
    # The next sentence starts 0.6s after the payoff, inside the 1.2s tail.
    # The clip may only reach that start (plus the 0.15s pad), not run into it.
    assert end >= 10.5
    assert end <= 10.6 + CFG.pad + 0.01


def test_long_clip_is_trimmed_from_the_front_only():
    sentences = [
        Sentence(0.0, 10.0, "Setup."),
        Sentence(10.0, 20.0, "Middle."),
        Sentence(20.0, 30.0, "Payoff!"),
        Sentence(30.0, 40.0, "Coda."),
    ]
    start, end, notes = choose_boundaries(0.0, 40.0, sentences, [], [], CFG, source_duration=40.0)
    assert "front trimmed" in " ".join(notes)
    assert end >= 39.0  # the payoff at the end survives
    assert end - start <= CFG.max_seconds + 0.01
    assert start >= 19.5


def test_short_clip_is_extended_to_the_minimum():
    sentences = [Sentence(0.0, 2.0, "Wait."), Sentence(2.0, 30.0, "And then the long story continued.")]
    start, end, notes = choose_boundaries(0.0, 2.0, sentences, [], [], CFG, source_duration=30.0)
    assert "extended to reach minimum length" in notes
    assert end - start >= CFG.min_seconds
    assert end - start <= CFG.max_seconds + 0.01


def test_boundaries_never_land_inside_a_sentence_when_an_edge_is_near():
    for start, end in [(0.4, 8.8), (4.6, 12.9), (9.4, 17.5), (14.2, 17.6)]:
        new_start, new_end, _notes = choose_boundaries(
            start, end, SENTENCES, [], [], CFG, source_duration=24.0
        )
        starts = [s.start for s in SENTENCES]
        ends = [s.end for s in SENTENCES]
        assert any(abs(new_start - s) <= 0.2 for s in starts), new_start
        assert any(abs(new_end - e) <= 1.5 for e in ends), new_end


def test_duration_invariants_hold_over_many_windows():
    for start in (0.0, 2.5, 5.0, 9.0, 13.0, 17.0):
        for end in (start + 3, start + 12, start + 30, 24.0):
            new_start, new_end, _ = choose_boundaries(
                start, min(end, 24.0), SENTENCES, [], [], CFG, source_duration=24.0
            )
            duration = new_end - new_start
            assert CFG.min_seconds - 0.05 <= duration <= CFG.max_seconds + 0.05
            assert new_start >= 0.0
            assert new_end <= 24.05


def test_silences_are_used_when_there_are_no_sentences():
    start, end, notes = choose_boundaries(
        3.2, 12.4, [], [], [(2.8, 3.4), (12.0, 13.0)], CFG, source_duration=30.0
    )
    assert 2.5 <= start <= 3.5 or start == pytest.approx(3.2)
    assert end >= 12.4
    assert end - start >= CFG.min_seconds - 0.05


def test_word_timings_are_used_without_sentences():
    words = [(i * 0.5, i * 0.5 + 0.4, "tok") for i in range(60)]
    start, end, _notes = choose_boundaries(10.2, 24.0, [], words, [], CFG, source_duration=30.0)
    # start should land on a word start rather than mid-word
    assert abs((start / 0.5) - round(start / 0.5)) < 0.2
    assert end - start <= CFG.max_seconds + 0.05


def test_source_duration_caps_the_end():
    _start, end, _notes = choose_boundaries(0.0, 100.0, SENTENCES, [], [], CFG, source_duration=24.0)
    assert end <= 24.05
