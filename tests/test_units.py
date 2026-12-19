"""Unit tests: scoring reconciliation, audio, URL handling, visemes,
AV sync, linguistic counts, no-caps intake, swarm concurrency sizing."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biometric_suite import (audio_engine, downloader, linguistic,
                             lip_engine, scoring, swarm)


def _seg(i, raw, quality=0.9, text=""):
    return {"index": i, "start": i * 4.0, "end": i * 4.0 + 4.0,
            "quality": quality, "raw": raw, "text": text,
            "avsync": {"sync_offset_ms": None, "sync_corr": None,
                       "sync_match": None, "confidence": 0.0}}


BASE_RAW = {"blink_rate": 15.0, "pitch_std": 20.0, "pitch_mean_voice": 120.0,
            "pause_s": 0.5, "head_movement": 2.0, "lip_press": 0.4,
            "brow_activity": 0.01, "gaze_aversion": 0.2, "iris_ratio": 0.3}


def test_scoring_reconciles():
    segs = [_seg(i, dict(BASE_RAW)) for i in range(5)]
    segs[4]["raw"]["pitch_std"] = 60.0
    segs[4]["raw"]["pause_s"] = 2.5
    w = scoring.load_weights()
    # >=2 baseline segments so each is scored leave-one-out (audit #18:
    # a lone baseline segment is never scored against itself).
    base = scoring.build_baseline(segs, 0.4)
    scored = scoring.score_segments(segs, base, w, {})
    ov = scoring.overall(scored)
    assert ov["scored_segments"] == 5
    expect = round(float(np.mean([s["consistency"] for s in scored
                                  if s["consistency"] is not None])), 1)
    assert ov["consistency"] == expect, (ov, expect)
    assert ov["consistency_ci95"] is not None
    # gaze and pupil must never enter the composite
    assert all(v[0] not in ("gaze_aversion", "pupil_change")
               for v in scoring.SIGNAL_MAP.values())


def test_low_confidence_excluded_not_scored():
    segs = [_seg(i, dict(BASE_RAW)) for i in range(4)]
    segs[3]["quality"] = 0.1
    w = scoring.load_weights()
    # 2 baseline segments (leave-one-out keeps both scorable, audit #18)
    base = scoring.build_baseline(segs, 0.5)
    scored = scoring.score_segments(segs, base, w, {})
    assert scored[3]["low_confidence"] is True
    assert scored[3]["consistency"] is None
    ov = scoring.overall(scored)
    assert ov["scored_segments"] == 3


def test_not_measurable_stays_none():
    segs = [_seg(i, dict(BASE_RAW)) for i in range(3)]
    segs[2]["raw"]["pitch_std"] = None
    w = scoring.load_weights()
    base = scoring.build_baseline(segs, 0.34)
    scored = scoring.score_segments(segs, base, w, {})
    assert scored[2]["signals"]["pitch_variability"] is None


def test_url_handling():
    assert downloader.is_url("https://example.com/v.mp4")
    assert not downloader.is_url("/home/user/v.mp4")
    assert downloader.classify_url("https://x.com/a/b.mkv?dl=1") == "direct-file"
    assert downloader.classify_url("https://video-site.example/watch?v=1") == "site"


def test_visemes():
    assert lip_engine.classify_viseme(0.001, 0.35) == "closed"
    assert lip_engine.classify_viseme(0.2, 0.35) == "open"
    assert lip_engine.classify_viseme(None, 0.3) is None


def test_av_sync_detects_shift():
    rng = np.random.default_rng(7)
    t = np.arange(0, 8, 0.04)
    env = np.abs(np.sin(t * 2.1)) * (0.6 + 0.4 * rng.random(len(t)))
    audio = [(float(tt), float(v)) for tt, v in zip(t, env)]
    # mouth lags audio by 240 ms -> offset should come back near -240/+240
    mouth = [(float(tt + 0.24), float(v)) for tt, v in zip(t, env)]
    out = lip_engine.av_sync_for_window(mouth, audio, 0.5, 7.5)
    assert out["sync_offset_ms"] is not None
    assert abs(abs(out["sync_offset_ms"]) - 240) <= 90, out
    assert out["sync_match"] is False


def test_linguistic_counts():
    r = linguistic.analyze_text("I think maybe I did not go. Um, I saw 3 people in Berlin.")
    assert r["words"] > 8
    assert r["hedge_rate"] > 0
    assert r["disfluency_count"] == 1
    assert r["verifiable_details"] >= 2  # "3" + "Berlin"
    empty = linguistic.analyze_text("")
    assert empty["hedge_rate"] is None


def test_audio_synth(tmp_path=None):
    import subprocess
    import tempfile
    d = tempfile.mkdtemp()
    wav = os.path.join(d, "tone.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "sine=frequency=140:duration=3", wav], check=True)
    res = audio_engine.analyze_wav(wav)
    assert res.available
    assert res.pitch_mean is not None and 120 < res.pitch_mean < 160
    assert not hasattr(res, "voice_stress") or getattr(res, "voice_stress", None) is None


def test_no_format_whitelist():
    # probe is content-based: an .mkv and an .avi must both be accepted
    import subprocess
    import tempfile
    from biometric_suite import video_engine
    d = tempfile.mkdtemp()
    for name, fmt_args in (("a.mkv", []), ("b.avi", []), ("c.webm", [])):
        p = os.path.join(d, name)
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                            "-i", "testsrc=duration=2:size=320x240:rate=15",
                            p], capture_output=True)
        if r.returncode == 0:
            assert video_engine.is_video(p), name


def test_swarm_concurrency_is_measured_not_fixed():
    assert swarm.dynamic_concurrency(cpu_count=4, free_gb=8.0) >= 2
    assert swarm.dynamic_concurrency(cpu_count=2, free_gb=0.5) == 1
    assert swarm.dynamic_concurrency(cpu_count=16, free_gb=16.0) == 16


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"{passed}/{len(fns)} unit tests passed")
    sys.exit(0 if passed == len(fns) else 1)
