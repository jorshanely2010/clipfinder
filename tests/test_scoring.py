import pytest

from clipper.detect import (
    Candidate,
    blend,
    combine,
    dedupe,
    heatmap_candidates,
    heuristic_score,
    mean_heat,
    parse_heatmap,
    parse_llm_candidates,
    select,
)
from clipper.errors import LLMError

WEIGHTS = {"heatmap": 0.35, "transcript_llm": 0.45, "heuristics": 0.20}

RAW_HEATMAP = [
    {"start_time": 0, "end_time": 10, "value": 0.1},
    {"start_time": 10, "end_time": 20, "value": 0.9},
    {"start_time": 20, "end_time": 30, "value": 0.3},
]


def test_blend_renormalises_missing_signals():
    assert blend({"heatmap": 1.0, "transcript_llm": None, "heuristics": None}, WEIGHTS) == 1.0
    assert blend({"heatmap": 0.5, "transcript_llm": 0.5, "heuristics": None}, WEIGHTS) == pytest.approx(0.5)
    assert blend({"heatmap": None, "transcript_llm": None, "heuristics": None}, WEIGHTS) == 0.0


def test_blend_respects_configured_weights():
    assert blend({"heatmap": 1.0, "transcript_llm": 0.0, "heuristics": 0.0}, WEIGHTS) == pytest.approx(0.35)


def test_blend_is_bounded():
    assert blend({"heatmap": 5.0, "transcript_llm": -2.0, "heuristics": 0.5}, WEIGHTS) <= 1.0
    assert blend({"heatmap": -5.0, "transcript_llm": None, "heuristics": None}, WEIGHTS) == 0.0


def test_parse_heatmap_normalises_percentage_values():
    points = parse_heatmap(
        [{"start_time": 0, "end_time": 10, "value": 50}, {"start_time": 10, "end_time": 20, "value": 100}]
    )
    assert max(value for *_rest, value in points) == pytest.approx(1.0)
    assert mean_heat(points, 0, 20) == pytest.approx(0.75, abs=0.01)


def test_parse_heatmap_tolerates_garbage():
    assert parse_heatmap(None) == []
    assert parse_heatmap([{"start_time": "x", "end_time": 2, "value": 1}]) == []


def test_mean_heat_is_duration_weighted():
    points = parse_heatmap(RAW_HEATMAP)
    assert mean_heat(points, 0, 20) == pytest.approx(0.5, abs=0.01)
    assert mean_heat(points, 100, 110) is None


def test_heatmap_candidates_sit_on_the_peak(cfg):
    cands = heatmap_candidates(parse_heatmap(RAW_HEATMAP), duration=30, cfg=cfg, window=12)
    assert cands
    top = cands[0]
    assert top.signals["heatmap"] == pytest.approx(0.9)
    assert top.start <= 15 <= top.end


def test_heuristic_prefers_laughter_and_exclamations():
    calm = "We went to the store and bought some bread and then we came home."
    funny = "The pot exploded! [laughter] Hahaha, look at the ceiling! That was insane!"
    assert heuristic_score(funny, 8.0) > heuristic_score(calm, 8.0)
    assert 0.0 <= heuristic_score(funny, 8.0) <= 1.0


def test_heuristic_ignores_empty_text():
    assert heuristic_score("   ", 10.0) == 0.0


def test_parse_llm_candidates_from_fenced_json(cfg):
    raw = (
        "```json\n"
        '{"moments": [{"start": 10.0, "end": 25.0, "score": 0.9, "rationale": "the punchline lands"}]}\n'
        "```"
    )
    cands = parse_llm_candidates(raw, cfg)
    assert len(cands) == 1
    assert cands[0].start == 10.0
    assert cands[0].score == 0.9
    assert cands[0].rationale == "the punchline lands"


def test_parse_llm_candidates_accepts_bare_list_and_clamps(cfg):
    raw = '[{"start": 5, "end": 500, "score": 2}]'
    cand = parse_llm_candidates(raw, cfg)[0]
    assert cand.end - cand.start <= cfg.effective_max_seconds + 1e-6
    assert cand.score == 1.0


def test_parse_llm_candidates_skips_invalid_entries(cfg):
    raw = '{"moments": [{"start": "x", "end": 10}, {"start": 10, "end": 20, "score": 0.5}, {"start": 30, "end": 25}]}'
    cands = parse_llm_candidates(raw, cfg)
    assert len(cands) == 1
    assert cands[0].start == 10.0


def test_parse_llm_candidates_rejects_non_json(cfg):
    with pytest.raises(LLMError):
        parse_llm_candidates("I think the best moment is around 30 seconds.", cfg)


def test_dedupe_keeps_the_higher_scored_overlap():
    low = Candidate(0, 20, 0.5)
    high = Candidate(2, 22, 0.9)
    kept = dedupe([low, high], overlap_threshold=0.4)
    assert kept == [high]


def test_select_caps_and_spaces_clips(cfg):
    cands = [
        Candidate(0, 20, 0.9),
        Candidate(65, 85, 0.8),
        Candidate(130, 150, 0.7),
        Candidate(200, 220, 0.6),
    ]
    chosen = select(cands, cfg)
    assert len(chosen) == 3
    assert [c.start for c in chosen] == [0, 65, 130]


def test_select_relaxes_spacing_for_short_videos(cfg):
    cands = [Candidate(0, 20, 0.9), Candidate(25, 45, 0.85), Candidate(50, 70, 0.8)]
    chosen = select(cands, cfg)
    assert len(chosen) == 3


def test_combine_attaches_all_three_signals(cfg, sample_transcript):
    llm = [Candidate(15, 22, 0.9, "laughing chaos", signals={"transcript_llm": 0.9}, origin="llm")]
    heat = parse_heatmap([{"start_time": 14, "end_time": 23, "value": 0.8}])
    combined = combine([Candidate(14, 23)], heat, sample_transcript, cfg, llm)
    assert len(combined) == 1
    clip = combined[0]
    assert clip.signals["heatmap"] == pytest.approx(0.8)
    assert clip.signals["transcript_llm"] == pytest.approx(0.9)
    assert clip.signals["heuristics"] > 0.5
    assert 0 < clip.score <= 1


def test_combine_works_with_only_heuristics(cfg, sample_transcript):
    combined = combine([Candidate(14, 23)], [], sample_transcript, cfg, [])
    clip = combined[0]
    assert clip.signals["heatmap"] is None
    assert clip.signals["transcript_llm"] is None
    assert clip.score == pytest.approx(clip.signals["heuristics"])
    assert clip.rationale
