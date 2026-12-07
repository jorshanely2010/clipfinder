from clipper.transcript import Segment, parse_srt, parse_vtt, sentence_spans

VTT = """WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:03.000 align:start position:0%
So I tried the <c>pasta</c> hack.

00:00:03.000 --> 00:00:05.000
So I tried the pasta hack.
It did not go well.

00:00:05.000 --> 00:00:07.000
<v Narrator>Then the pot exploded! [laughter]

NOTE this block is ignored
and so is this line

00:00:09.500 --> 00:00:12.250
Hahaha, look at the ceiling!
"""

SRT = """1
00:00:01,000 --> 00:00:04,000
The water was boiling.

2
00:00:04,000 --> 00:00:08,500
Then the pot exploded!
"""


def test_parse_vtt_strips_markup_and_cue_settings():
    cues = parse_vtt(VTT)
    assert cues[0].start == 1.0
    assert "So I tried the pasta hack." in cues[0].text
    assert "<c>" not in cues[0].text
    assert cues[0].end >= 3.0


def test_parse_vtt_merges_rolling_auto_caption_duplicates():
    cues = parse_vtt(VTT)
    texts = [c.text for c in cues]
    # the second cue grew out of the first one, it must not appear twice
    assert len([t for t in texts if t.startswith("So I tried")]) == 1
    assert "Then the pot exploded! [laughter]" in texts
    assert cues[-1].start == 9.5
    assert cues[-1].text == "Hahaha, look at the ceiling!"


def test_parse_vtt_ignores_notes():
    cues = parse_vtt(VTT)
    assert all("this block is ignored" not in c.text for c in cues)


def test_parse_srt_comma_timestamps():
    cues = parse_srt(SRT)
    assert len(cues) == 2
    assert cues[1].start == 4.0
    assert cues[1].end == 8.5
    assert cues[1].text == "Then the pot exploded!"


def test_sentence_spans_end_on_terminal_punctuation():
    cues = [
        Segment(0.0, 2.0, "So I tried the hack."),
        Segment(2.0, 4.0, "It did not go well."),
        Segment(4.0, 7.0, "Then the pot exploded!"),
        Segment(7.0, 9.0, "Hahaha, look at the ceiling!"),
    ]
    spans = sentence_spans(cues)
    assert [(s.start, s.end) for s in spans] == [(0.0, 2.0), (2.0, 4.0), (4.0, 7.0), (7.0, 9.0)]
    assert spans[2].text == "Then the pot exploded!"


def test_sentence_spans_merge_unpunctuated_cues_and_always_end_on_cue_edges():
    cues = [
        Segment(0.0, 2.0, "and then he said"),
        Segment(2.0, 5.0, "something really strange happened"),
        Segment(5.0, 7.0, "right there."),
    ]
    spans = sentence_spans(cues)
    assert len(spans) == 1
    assert (spans[0].start, spans[0].end) == (0.0, 7.0)
