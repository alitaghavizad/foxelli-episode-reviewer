import json
import tempfile
from pathlib import Path

import numpy as np

from app import evaluation as ev
from app.config import load_thresholds
from app.detectors import audio as aud
from app.media import ingest, shots as shotmod
from app.pipeline.merge import merge, one_sentence
from app.pipeline.review import run_review
from app.schemas import Candidate, Issue, Verdict
from app.vision.mock import MockVisionClient


def test_shots_found(sample_video):
    th = load_thresholds()
    scan = ingest.scan_frames(sample_video, th.shots.analysis_width)
    shots = shotmod.detect_shots(scan, th.shots)
    starts = [round(s.start) for s in shots]
    assert starts == [0, 6, 12, 16, 19]          # the glitch frame must NOT create extra shots


def test_flash_frame_is_a_glitch_not_a_cut(sample_video):
    th = load_thresholds()
    scan = ingest.scan_frames(sample_video, th.shots.analysis_width)
    flashes = shotmod.find_flashes(scan, th.shots)
    assert len(flashes) == 1 and abs(flashes[0] / scan.fps - 17.5) < 0.1


def test_full_review_finds_every_synthetic_defect(sample_video):
    gold = ev.load_gold(sample_video.with_suffix(".notes.json"))
    with tempfile.TemporaryDirectory() as td:
        res = run_review(sample_video, MockVisionClient(), Path(td) / "job")
    s = ev.score("synthetic", res.issues, gold)
    assert s.recall == 1.0, [(g.timecode, g.category) for g in s.missed]
    assert s.false_positive_rate == 0.0, [(p.timecode, p.description) for p in s.unmatched]
    assert max(s.timecode_errors) < 0.2
    assert set(res.usage.per_stage) >= {"ingest", "shots", "bible", "verify", "merge"}
    assert res.usage.peak_rss_mb > 0


def test_ablation_switches_stage_off(sample_video):
    with tempfile.TemporaryDirectory() as td:
        res = run_review(sample_video, MockVisionClient(), Path(td) / "job", disabled=frozenset({"audio"}))
    assert not any(i.category == "audio" for i in res.issues)


def test_audio_levels_and_cut(sample_video, tmp_path):
    wav = tmp_path / "a.wav"
    assert ingest.extract_audio(sample_video, wav)
    a = aud.load_audio(wav)
    assert a is not None and abs(a.duration - 22.0) < 0.2
    assert a.level(16.5, 18.5) - a.level(12.5, 15.5) > 15


def test_voice_embedding_separates_speakers():
    sr = 16000
    t = np.arange(sr) / sr
    low = 0.3 * np.sin(2 * np.pi * 110 * t) + 0.1 * np.sin(2 * np.pi * 220 * t)
    high = 0.3 * np.sin(2 * np.pi * 260 * t) + 0.1 * np.sin(2 * np.pi * 1300 * t)
    a, b = aud.voice_embedding(low, sr), aud.voice_embedding(low * 0.5, sr)
    c = aud.voice_embedding(high, sr)
    assert np.linalg.norm(a - b) < np.linalg.norm(a - c)


def test_merge_dedupes_and_orders():
    th = load_thresholds()
    mk = lambda t, cat, conf, sev="minor", d="x": (Candidate(t=t, category=cat, detector="d", score=conf, hint=d),
                                                    Verdict(confirmed=True, confidence=conf, description=d, severity=sev))
    pairs = [mk(10.0, "audio", 0.6), mk(10.5, "audio", 0.9, "critical", "Loud. Second sentence."),
             mk(3.0, "story", 0.7), mk(10.2, "continuity", 0.6)]
    issues = merge(pairs, th)
    assert [i.timecode for i in issues] == sorted(i.timecode for i in issues)
    audio = [i for i in issues if i.category == "audio"]
    assert len(audio) == 1 and audio[0].severity == "critical" and audio[0].description == "Loud."
    assert len(issues) == 3


def test_one_sentence():
    assert one_sentence("the hair changes. also the shirt", "") == "The hair changes."


def test_timecode_parsing_and_gold_formats(tmp_path):
    assert ev.parse_timecode("1:05") == 65.0 and ev.parse_timecode("0:01:05.5") == 65.5
    assert ev.parse_timecode("12.5s") == 12.5
    p = tmp_path / "n.json"
    p.write_text(json.dumps({"notes": [{"time": "0:07", "category": "Visual defects", "note": "hand"}]}))
    g = ev.load_gold(p)
    assert g[0].timecode == 7.0 and g[0].category == "visual_defect" and g[0].description == "hand"


def test_matching_is_one_to_one_and_respects_window():
    gold = [ev.Gold(10.0, "audio"), ev.Gold(30.0, "story")]
    mk = lambda t, c: Issue(id="x", timecode=t, category=c, description="d", severity="minor")
    pred = [mk(10.5, "audio"), mk(10.9, "audio"), mk(35.0, "story")]
    s = ev.score("t", pred, gold)
    assert s.matched == 1 and s.recall == 0.5 and abs(s.false_positive_rate - 2 / 3) < 1e-9
    lenient = ev.score("t", [mk(30.5, "audio")], gold, strict_category=False)
    assert lenient.matched == 1
