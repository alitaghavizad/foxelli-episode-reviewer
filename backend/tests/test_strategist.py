import copy
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import config as cfgmod
from app import evaluation as ev
from app.judge import GeminiJudge, token_judge
from app.pipeline.review import run_review
from app.schemas import Issue
from app.strategist import notes as N
from app.strategist import prompts, run as srun
from app.strategist.series import bible_text, from_parts
from app.strategist.windows import make_clip, plan_windows
from app.vision.mock import MockVisionClient

QUIET = frozenset({"visual", "audio", "story"})


@pytest.fixture
def small_windows(monkeypatch):
    """The shipped windows are 90 s; shrink them so the 88 s test video is split into several windows."""
    cfg = copy.deepcopy(cfgmod.load_models_cfg())
    cfg["strategist"]["window_s"], cfg["strategist"]["overlap_s"] = 40, 8
    monkeypatch.setattr(srun, "load_models_cfg", lambda: cfg)
    return cfg


# ---------------------------------------------------------------- windows
def test_plan_windows_short_and_long():
    assert plan_windows(30, 40, 8) == [(0.0, 30.0)]
    w = plan_windows(170, 40, 8)
    assert w[0] == (0.0, 40.0) and w[-1][1] == 170.0
    assert all(b - a <= 52 for a, b in w)
    assert all(w[i + 1][0] < w[i][1] for i in range(len(w) - 1))         # consecutive windows overlap
    tail = plan_windows(130, 40, 8, min_tail_s=12)
    assert tail[-1][1] == 130.0 and tail[-1][1] - tail[-1][0] >= 12      # a tiny tail is folded in


def test_make_clip_is_small_and_valid(sample_video, tmp_path):
    data = make_clip(sample_video, 2.0, 12.0, tmp_path / "c.mp4")
    assert 5_000 < len(data) < 2_000_000
    (tmp_path / "check.mp4").write_bytes(data)
    cap = cv2.VideoCapture(str(tmp_path / "check.mp4"))
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) - 10) < 1
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 360


# ---------------------------------------------------------------- parsing and merging
def test_parse_response_times_categories_and_clamping():
    text = json.dumps([
        {"t": "0:05.5", "category": "Shot Choice", "note": "wide shots back to back", "severity": "minor", "confidence": 0.8},
        {"t": 12, "category": "delivery", "note": "wrong intonation on this line", "severity": "critical"},
        {"t": "1:30", "category": "clarity", "note": "far outside the window"},
        {"t": "0:09.0", "category": "pacing", "note": "x"},                     # too short to be a note
        {"t": "bad", "category": "clarity", "note": "unparseable time here"},
    ])
    out = N.parse_response("Here you go:\n" + text, 40.0, 80.0)
    assert [(round(n.t, 1), n.category) for n in out] == [(45.5, "shot_choice"), (52.0, "performance")]
    assert out[1].severity == "critical" and out[1].confidence == 0.6
    assert N.parse_response("no json here", 0, 10) == [] and N.parse_response("[not json]", 0, 10) == []


def test_merge_dedupes_overlap_and_counts_passes():
    a = N.Note(10.0, "clarity", "not clear whose camera this is", "minor", 0.7, {0})
    b = N.Note(10.8, "clarity", "whose camera is this? nothing set it up", "minor", 0.9, {1})
    c = N.Note(30.0, "pacing", "this shot is too long and boring", "minor", 0.6, {0})
    merged = N.merge_notes([a, b, c], 2.0, 0.45)
    assert len(merged) == 2 and merged[0].passes == {0, 1} and merged[0].confidence == 0.9
    kept = N.apply_consensus(merged, 2, 2)
    assert len(kept) == 1 and kept[0].t < 12                      # only the note both passes made survives
    assert kept[0].confidence <= 0.9


def test_density_cap_keeps_strongest_in_time_order():
    notes = [N.Note(float(i), "clarity", f"note number {i} text", "minor", 0.1 + i / 100, {0}) for i in range(40)]
    out = N.limit_density(notes, 60.0, max_per_min=8, min_total=8)
    assert len(out) == 8 and [n.t for n in out] == sorted(n.t for n in out) and out[-1].t == 39.0


# ---------------------------------------------------------------- series and prompt
def test_series_context_from_bible_and_images():
    bible = {"series": "Test Show", "bible": {"logline": "A crew hunts ghosts", "tone": "polished reality-show look",
                                               "visual_style": "warm daylight"},
             "characters": [{"name": "Jonas", "description": "lean, olive field clothing"}]}
    img = cv2.imencode(".jpg", np.full((600, 400, 3), 120, np.uint8))[1].tobytes()
    ctx = from_parts(json.dumps(bible).encode(), {"Jonas": img, "broken": b"not an image"}, 3500, 8)
    assert "A crew hunts ghosts" in ctx.text and "Jonas" in ctx.text and ctx.name == "Test Show"
    assert [n for n, _ in ctx.cast] == ["Jonas"]                   # the unreadable image is dropped
    assert from_parts(b"{not json", {}, 3500, 8).empty
    assert len(bible_text(bible, 40)) <= 40


def test_prompt_contains_evidence_series_and_excludes_own_series(monkeypatch, tmp_path):
    bank = tmp_path / "style_examples.json"
    bank.write_text(json.dumps([{"series": "Show A", "text": "note from show a about framing"},
                                {"series": "Show B", "text": "note from show b about pacing"}]))
    monkeypatch.setattr(prompts, "CONFIG_DIR", tmp_path)
    ex = prompts.load_style_examples("Show A")
    assert [e["series"] for e in ex] == ["Show B"]                  # no leakage from the series being reviewed
    ctx = from_parts(json.dumps({"series": "Show A", "bible": {"tone": "moody"}}).encode(), {}, 3500, 8)
    parts = prompts.build_parts(b"VIDEO", "Shot timeline (measured):\n- shot 0", 40.0, 80.0, 170.0, ctx, ex, 0)
    text = "\n".join(d for k, d in parts if k == "text")
    assert "Shot timeline (measured)" in text and "moody" in text and "show b about pacing" in text
    assert "show a about framing" not in text and ("video", b"VIDEO") in parts
    assert "seconds 40.0 to 80.0" in text and "clarity" in text


# ---------------------------------------------------------------- end to end with a scripted model
def _responder(parts, i):
    # Every window: one note at 0:03.0 of the clip, so absolute time = window start + 3 s.
    return json.dumps([{"t": "0:03.0", "category": "clarity", "note": "unclear what this frame shows",
                        "severity": "minor", "confidence": 0.8}])


def test_strategist_runs_over_windows_and_maps_times(long_video, small_windows):
    client = MockVisionClient(responder=_responder)
    with tempfile.TemporaryDirectory() as td:
        res = run_review(long_video, client, Path(td) / "job", disabled=QUIET)
    notes = [i for i in res.issues if "strategist" in i.evidence["detectors"]]
    assert len(notes) >= 3
    starts = [round(i.timecode) for i in notes]
    assert 3 in starts and 35 in starts                              # windows start at 0 and 32 (stride = 40 - 8)
    assert res.usage.calls >= 3                                      # 3 windows x 1 lens (the default is the cheap single call)
    assert "strategist" in res.usage.per_stage


def test_cost_cap_reduces_passes(long_video, small_windows):
    small_windows["limits"]["cost_cap_usd"] = 0.0001
    client = MockVisionClient(responder=_responder)
    with tempfile.TemporaryDirectory() as td:
        res = run_review(long_video, client, Path(td) / "job", disabled=QUIET)
    assert res.usage.degraded and "cost cap" in res.usage.degraded_reason


def test_a_failing_window_does_not_fail_the_review(long_video, small_windows):
    def flaky(parts, i):
        if i == 0:
            raise RuntimeError("model unavailable")
        return _responder(parts, i)
    with tempfile.TemporaryDirectory() as td:
        res = run_review(long_video, MockVisionClient(responder=flaky), Path(td) / "job", disabled=QUIET)
    assert res.usage.degraded and any("strategist" in i.evidence["detectors"] for i in res.issues)


# ---------------------------------------------------------------- judge and scoring
def test_judge_filters_matches():
    mk = lambda t, d: Issue(id="x", timecode=t, category="clarity", description=d, severity="minor")
    gold = [ev.Gold(10.0, "note", "not clear whose camera this is"), ev.Gold(30.0, "note", "ending too weak")]
    pred = [mk(10.5, "unclear whose camera is filming here"), mk(30.2, "the sound level jumps")]
    assert ev.score("t", pred, gold, 3.0, False).matched == 2                       # time window only
    sem = ev.score("t", pred, gold, 3.0, False, judge=token_judge)
    assert sem.matched == 1 and sem.matched_time_only == 2 and abs(sem.recall - 0.5) < 1e-9


def test_gemini_judge_parses_batches_and_survives_errors():
    class C:
        def complete(self, parts, usage, temperature=0.0, model=None):
            return json.dumps([{"i": 0, "same": True}, {"i": 1, "same": False}])

    class Broken:
        def complete(self, *a, **k):
            raise RuntimeError("down")

    mk = lambda d: Issue(id="x", timecode=1, category="clarity", description=d, severity="minor")
    pairs = [(mk("a b c"), ev.Gold(1, "note", "a b c")), (mk("x y z"), ev.Gold(1, "note", "q"))]
    assert GeminiJudge(C())(pairs) == [True, False]
    assert GeminiJudge(Broken())(pairs) == [False, False]


def test_default_windows_are_long_so_a_short_episode_is_one_window(long_video):
    client = MockVisionClient(responder=_responder)
    with tempfile.TemporaryDirectory() as td:
        res = run_review(long_video, client, Path(td) / "job", disabled=QUIET)
    assert res.usage.calls == 1                                      # default: one 88 s window, one lens, no extra passes


@pytest.fixture
def full_pipeline(monkeypatch):
    """The thorough setup: two video lenses plus the frame and audio passes (not the shipped default)."""
    cfg = copy.deepcopy(cfgmod.load_models_cfg())
    cfg["strategist"].update({"lenses": [0, 2], "passes": 2, "frames_pass": True, "audio_pass": True})
    monkeypatch.setattr(srun, "load_models_cfg", lambda: cfg)
    return cfg


def test_frames_and_audio_passes_are_blind_and_audio_only(long_video, full_pipeline):
    client = MockVisionClient(responder=lambda parts, i: "[]")
    with tempfile.TemporaryDirectory() as td:
        run_review(long_video, client, Path(td) / "job", disabled=QUIET,
                   series=from_parts(json.dumps({"series": "S", "bible": {"tone": "SECRET-TONE"}}).encode(), {}, 3500, 6))
    by_kind = {}
    for parts in client.calls:
        text = "\n".join(d for k, d in parts if k == "text")
        kinds = {k for k, _ in parts}
        key = "frames" if "FRAME REVIEW." in text else "audio" if "AUDIO REVIEW." in text else "video"
        by_kind.setdefault(key, []).append((text, kinds))
    assert len(by_kind["video"]) == 2 and len(by_kind["frames"]) == 1 and len(by_kind["audio"]) == 1
    frames_text, frames_kinds = by_kind["frames"][0]
    assert "SECRET-TONE" not in frames_text and frames_kinds == {"text", "image"}      # blind viewer: no series context
    audio_text, audio_kinds = by_kind["audio"][0]
    assert "SECRET-TONE" in audio_text and "audio" in audio_kinds and "video" not in audio_kinds


def test_each_pass_gets_its_own_lens_and_scores_filter_notes():
    texts = []
    for p in range(3):
        parts = prompts.build_parts(b"V", "timeline", 0.0, 40.0, 40.0, None, [], p)
        texts.append("\n".join(d for k, d in parts if k == "text"))
    assert "viewer clarity" in texts[0] and "shots and pacing" in texts[1] and "performance and sound" in texts[2]
    reply = json.dumps([
        {"shot": 0, "t": "0:01.0", "sees": "x", "problem_score": 2, "note": "this one is below the bar", "category": "clarity"},
        {"shot": 1, "t": "0:03.0", "sees": "x", "problem_score": 7, "note": "nothing is clear in this frame", "category": "clarity"},
        {"shot": 2, "t": "0:05.0", "sees": "x", "problem_score": 8, "note": None, "category": "clarity"},
    ])
    out = N.parse_response(reply, 0.0, 40.0)
    assert [(n.t, n.confidence) for n in out] == [(3.0, 0.7)]       # score 2 and null notes are dropped


def test_detectors_are_evidence_only_by_default(sample_video, monkeypatch):
    monkeypatch.delenv("EPISODE_DETECTOR_ISSUES", raising=False)
    with tempfile.TemporaryDirectory() as td:
        res = run_review(sample_video, MockVisionClient(), Path(td) / "job")
    detectors = {d for i in res.issues for d in i.evidence["detectors"]}
    assert detectors <= {"strategist", "flash_frame", "no_audio", "silent_track"}
    assert any(i.timecode == 17.5 or abs(i.timecode - 17.5) < 0.2 for i in res.issues)   # the corrupted frame stays
