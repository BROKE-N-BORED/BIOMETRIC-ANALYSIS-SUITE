"""Analysis pipeline: staged, sequential-by-stage, one heavy model in
memory at a time (research §9 stack order):
ffmpeg -> face capture -> vitals windows -> audio -> transcript ->
segments -> baseline -> scoring. Features are cached per segment on disk
so long videos resume instead of restarting.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile

import numpy as np

from . import (audio_engine, face_engine, scoring, segments as segmod,
               transcript_engine, video_engine, vitals)
from .settings_auto import auto_settings


def video_key(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def extract_samples(path, t0, t1, sample_fps, engine=None, on_frame=None):
    """Stream frames in [t0, t1] through a face engine. Returns samples
    with landmarks stripped (kept only in the live preview callback)."""
    eng = engine or face_engine.FaceEngine()
    own = engine is None
    if not own:
        # Reused engine (swarm worker): start each segment with the
        # exact state a fresh engine would have — parity guarantee.
        eng.reset_sequence()
    out = []
    try:
        for t, frame in video_engine.iter_sampled_frames(path, sample_fps, t0, t1):
            s = eng.process(frame, t)
            if on_frame is not None:
                on_frame(t, face_engine.draw_mesh(frame, s), s)
            s.landmarks = None
            out.append(s)
    finally:
        if own:
            eng.close()
    return out


def _sample_to_dict(s):
    d = {k: v for k, v in vars(s).items() if k != "landmarks"}
    return d


def _sample_from_dict(d):
    s = face_engine.FrameSample(t=d["t"])
    for k, v in d.items():
        if k in vars(s):
            setattr(s, k, v)
    return s


def vitals_windows(samples, sample_fps, audio_res, duration):
    """rPPG + respiration over >=20 s windows (research §5: 10 s minimum,
    20-30 s preferred). Respiration only for non-speaking windows."""
    wins = []
    rgb = [(s.t, s.skin_rgb) for s in samples]
    head = [(s.t, s.head_y) for s in samples]
    torso = any(s.torso_visible or s.body_motion is not None for s in samples)
    t = 0.0
    while t < duration:
        e = min(duration, t + 24.0)
        hr = vitals.rppg_bpm(rgb, sample_fps, t, e)
        speaking = False
        if audio_res and audio_res.available:
            seg_env = [v for (tt, v) in audio_res.envelope if t <= tt < e]
            speaking = bool(seg_env and float(np.mean(seg_env)) > 0.02)
        rr = (vitals.respiration_rate(head, sample_fps, t, e)
              if (torso and not speaking) else
              {"breaths_per_min": None, "quality": 0.0})
        wins.append({"start": t, "end": e, "heart_rate": hr, "respiration": rr,
                     "speaking": speaking})
        t = e
    return wins


def _vitals_for_segment(wins, t0, t1):
    mid = (t0 + t1) / 2
    for w in wins:
        if w["start"] <= mid < w["end"]:
            return {"heart_rate": w["heart_rate"], "respiration": w["respiration"]}
    return {"heart_rate": {"bpm": None, "quality": 0.0},
            "respiration": {"breaths_per_min": None, "quality": 0.0}}


def _text_for_segment(tr, t0, t1):
    if not tr or not tr.available:
        return ""
    return " ".join(s.text for s in tr.segments if s.end > t0 and s.start < t1)


def build_result(path, info, settings, samples, audio_res, transcript,
                 baseline_marked=None, records=None, precomputed_segs=None,
                 avsync=None):
    """Aggregate samples into scored segments + overall. Deterministic:
    same samples in -> same result out (swarm/sequential parity)."""
    segs_idx = video_engine.make_segments(info.duration, settings.segment_seconds)
    ear_thr = segmod.adaptive_ear_threshold(samples)
    vwins = vitals_windows(samples, settings.sample_fps, audio_res, info.duration)
    if precomputed_segs is not None:
        segs = sorted(precomputed_segs, key=lambda s: s["index"])
    else:
        segs = []
        for (i, t0, t1) in segs_idx:
            segs.append(segmod.aggregate(
                i, t0, t1, samples, audio_res,
                _text_for_segment(transcript, t0, t1), settings.sample_fps,
                ear_threshold=ear_thr,
                vitals_override=_vitals_for_segment(vwins, t0, t1)))
    if avsync is not None:
        # One global, deterministic sync measurement (SyncNet when
        # available, else global envelope correlation) applied to every
        # segment — replaces the per-segment envelope guesswork that
        # flagged unshifted footage in the v1.0.0 audit (#1).
        for s_ in segs:
            per = (avsync.get("per_segment") or {}).get(s_["index"])
            s_["avsync"] = per if per is not None else avsync["global"]
    weights = scoring.load_weights()
    baseline = scoring.build_baseline(segs, settings.baseline_fraction,
                                      marked=baseline_marked)
    baseline["seconds"] = round(sum(s["end"] - s["start"] for s in segs[:max(1, int(len(segs) * settings.baseline_fraction))]), 1) \
        if not baseline_marked else round(baseline_marked[1] - baseline_marked[0], 1)
    baseline["adequate"] = baseline["seconds"] >= 60
    av_map = {s["index"]: s["avsync"] for s in segs}
    segs = scoring.score_segments(segs, baseline, weights, av_map)
    ov = scoring.overall(segs)
    # Word count from the transcript itself (per-segment text overlaps
    # whisper segment boundaries, so summing segment text double-counts).
    if transcript and transcript.available:
        words = sum(len(s.text.split()) for s in transcript.segments)
    else:
        words = sum(len(s["text"].split()) for s in segs)
    if audio_res and audio_res.available and transcript and transcript.available:
        audio_res.speech_rate_wpm = audio_res.speech_rate_wpm or None
    chart = {
        "t": [round(s.t, 2) for s in samples],
        "ear": [s.ear for s in samples],
        "gaze_x": [s.gaze[0] if s.gaze else None for s in samples],
        "gaze_y": [s.gaze[1] if s.gaze else None for s in samples],
        "mouth_open": [s.mouth_open for s in samples],
        "yaw": [s.yaw for s in samples],
        "pitch_head": [s.pitch for s in samples],
        "iris_ratio": [s.iris_ratio for s in samples],
        "quality": [s.quality for s in samples],
    }
    result = {
        "version": 1,
        "video": info.describe(),
        "settings": settings.describe(),
        "engine_mode": samples[0].engine if samples else "none",
        "faces_detected_max": max((s.faces_detected for s in samples), default=0),
        "ear_threshold": ear_thr,
        "audio": {k: getattr(audio_res, k) for k in
                  ("available", "duration", "pitch_mean", "pitch_std",
                   "pitch_std_semitones", "jitter", "shimmer", "hnr_proxy",
                   "pause_count", "pause_ratio", "quality")} if audio_res else
                 {"available": False},
        "transcript": {"available": bool(transcript and transcript.available),
                       "engine": transcript.engine if transcript else "none",
                       "note": transcript.note if transcript else "",
                       "segments": [{"start": s.start, "end": s.end, "text": s.text}
                                    for s in (transcript.segments if transcript else [])],
                       "coverage_end": getattr(transcript, "coverage_end", None)},
        "vitals_windows": vwins,
        "baseline": baseline,
        "segments": segs,
        "overall": ov,
        "chart": chart,
        "records": records or [],
        "word_count": words,
    }
    return result


def analyze_sequential(path, on_frame=None, on_progress=None):
    """Full sequential run (also the eval reference for swarm parity)."""
    info = video_engine.probe(path)
    if info is None:
        raise RuntimeError("No video stream found in that file.")
    settings = auto_settings(info.duration)
    # Temp audio lives in the app's cache dir, never the (possibly tiny)
    # system temp — a truncated WAV silently corrupts voice measurements.
    from .history import data_dir
    tmp = tempfile.mkdtemp(prefix="bas-", dir=os.path.join(data_dir(), "cache"))
    audio_res = audio_engine.AudioResult(available=False)
    transcript = transcript_engine.TranscriptResult(available=False, segments=[])
    wav = os.path.join(tmp, "audio.wav")
    if info.has_audio and audio_engine.extract_wav(path, wav):
        audio_res = audio_engine.analyze_wav(wav)
        transcript = transcript_engine.transcribe(wav, settings.whisper_model,
                                                  info.duration)
        if transcript.available:
            words = sum(len(s.text.split()) for s in transcript.segments)
            audio_res = audio_engine.analyze_wav(wav, words=words)
    # Sample per segment, exactly like the swarm does, so a sequential run
    # and a swarm run of the same video produce identical measurements.
    samples = []
    for (_i, t0, t1) in video_engine.make_segments(info.duration,
                                                  settings.segment_seconds):
        samples.extend(extract_samples(path, t0, t1, settings.sample_fps,
                                       on_frame=on_frame))
    samples.sort(key=lambda s: s.t)
    if on_progress:
        on_progress(1.0, "Scoring against baseline…")
    avsync = None
    try:
        from . import avsync_engine
        avsync = avsync_engine.measure(path, wav if info.has_audio else None,
                                       samples, audio_res, info.duration)
    except Exception:
        avsync = None
    return build_result(path, info, settings, samples, audio_res, transcript,
                        avsync=avsync)


def cache_paths(cache_dir, key):
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{key}.samples.pkl")


def save_samples(cache_dir, key, samples):
    with open(cache_paths(cache_dir, key), "wb") as f:
        pickle.dump([_sample_to_dict(s) for s in samples], f)


def load_samples(cache_dir, key):
    p = cache_paths(cache_dir, key)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return [_sample_from_dict(d) for d in pickle.load(f)]
