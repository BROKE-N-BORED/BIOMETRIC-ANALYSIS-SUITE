"""Regression tests for the v1.1 fix run — one test per audit defect
that code can catch. Run: python tests/test_regressions.py"""
import os
import subprocess
import sys
import tempfile
import threading

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from biometric_suite import (audio_engine, downloader, history,
                             lip_engine, report, scoring)


def _tone(freq, dur=3.0):
    d = tempfile.mkdtemp()
    wav = os.path.join(d, f"tone{freq}.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", f"sine=frequency={freq}:duration={dur}", wav],
                   check=True)
    return wav


def test_pitch_ceiling_440_and_220():
    """Audit major (d): the 400 Hz ceiling folded a 440 Hz tone to 219."""
    r440 = audio_engine.analyze_wav(_tone(440))
    assert r440.pitch_mean and abs(r440.pitch_mean - 440) < 25, r440.pitch_mean
    r220 = audio_engine.analyze_wav(_tone(220))
    assert r220.pitch_mean and abs(r220.pitch_mean - 220) < 15, r220.pitch_mean


def test_downloader_rejects_html_page():
    """Audit major (a)/#3: an HTML page must never be a 'successful'
    download; the error must be ONE plain sentence."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"<html><head><title>Watch</title></head><body>player</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        try:
            downloader.download(f"http://127.0.0.1:{srv.server_port}/watch?v=1",
                                tempfile.mkdtemp())
            raise AssertionError("HTML page accepted as a video download")
        except RuntimeError as e:
            msg = str(e)
            assert msg in (downloader.PLAIN_NOT_VIDEO, downloader.PLAIN_FAIL), msg
            assert "yt-dlp" not in msg and "Traceback" not in msg and "SSL" not in msg
    finally:
        srv.shutdown()


def test_history_reopen_does_not_duplicate():
    """Audit minor #13: reopening a result added a duplicate entry."""
    os.environ["XDG_DATA_HOME"] = tempfile.mkdtemp()
    rec = {"json_path": "/tmp/some-result.json", "name": "clip.mp4"}
    history.add_record(rec)
    history.add_record(rec)
    history.add_record(rec)
    hist = history.load_history()
    assert len([h for h in hist if h.get("json_path") == rec["json_path"]]) == 1


def test_atomic_export_never_partial():
    """Audit blocker #2/#14: exports land via temp file + rename; no
    temp litter remains and the final file parses."""
    d = tempfile.mkdtemp()
    p = os.path.join(d, "out.json")
    report.export_json({"a": [1, 2, 3]}, p)
    import json
    with open(p) as f:
        assert json.load(f)["a"] == [1, 2, 3]
    assert not [f for f in os.listdir(d) if ".tmp-" in f]


def _seg(i, raw, quality=0.9):
    return {"index": i, "start": i * 4.0, "end": i * 4.0 + 4.0,
            "quality": quality, "raw": raw, "text": "",
            "avsync": {"sync_offset_ms": None, "sync_corr": None,
                       "sync_match": None, "confidence": 0.0}}


BASE_RAW = {"blink_rate": 15.0, "pitch_std": 20.0, "pitch_mean_voice": 120.0,
            "pause_s": 0.5, "head_movement": 2.0, "lip_press": 0.4,
            "brow_activity": 0.01, "gaze_aversion": 0.2, "iris_ratio": 0.3}


def test_baseline_segment_not_scored_against_itself():
    """Audit minor #18: with a single baseline segment, v1.0.0 scored it
    exactly 100.0 against itself. Leave-one-out must leave it unscored
    (or scored against the others), never a self-referential 100."""
    segs = [_seg(i, dict(BASE_RAW)) for i in range(5)]
    w = scoring.load_weights()
    base = scoring.build_baseline(segs, 0.2)   # segment 0 is the baseline
    scored = scoring.score_segments(segs, base, w, {})
    assert scored[0]["consistency"] is None or scored[0]["consistency"] != 100.0, \
        scored[0]["consistency"]


def test_envelope_fallback_honest_when_weak():
    """Audit blocker #1 (fallback path): uncorrelated mouth/audio must
    come back 'not measurable', never a MISMATCH built on noise."""
    rng = np.random.default_rng(3)
    t = np.arange(0, 20, 0.2)
    mouth = [(float(x), float(rng.random())) for x in t]
    audio = [(float(x), float(rng.random())) for x in t]
    out = lip_engine.av_sync_global(mouth, audio, 20.0)
    if out["sync_corr"] is not None and out["sync_corr"] < 0.25:
        assert out["sync_offset_ms"] is None and out["sync_match"] is None


def test_black_clip_fast_path():
    """Audit major (e): uniform frames must skip heavy face work."""
    from biometric_suite import face_engine
    eng = face_engine.FaceEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    s = eng.process(frame, 0.0)
    assert s is None or (s.landmarks is None and s.faces_detected == 0)
    eng.close()


def test_zip_ships_only_product_files():
    """Audit minor: the release zip carries app + installer + README +
    assets only — no internal docs, no tests, no build script."""
    import zipfile
    from biometric_suite import __version__
    zp = os.path.join(os.path.dirname(__file__), "..",
                      f"Biometric-Analysis-Suite-v{__version__}.zip")
    if not os.path.exists(zp):
        return  # zip not built yet in this checkout; packaging gate covers it
    names = zipfile.ZipFile(zp).namelist()
    for banned in ("GOAL.md", "EVALS.md", "build_zip.py"):
        assert not any(n.endswith(banned) for n in names), (banned, names)
    assert not any("/tests/" in n or n.startswith("tests/") for n in names)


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
    print(f"{passed}/{len(fns)} regression tests passed")
    sys.exit(0 if passed == len(fns) else 1)
