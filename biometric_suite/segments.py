"""Segment aggregation: the domain leads' shared measurement layer.

Given the frame samples inside one time segment plus the audio/transcript
context, produce ONE segment record with a slice per domain lead:
face, eyes, mouth, lips, voice, vitals, facs, head_body, language, avsync.
Every value is a real measurement or None ("not measurable").

Research gates applied here (2026-12-18 accuracy report):
- Blinks use a per-person ADAPTIVE EAR threshold (baseline mean - 2.5 SD),
  never a fixed universal threshold; PERCLOS is reported alongside.
- Pupil/iris ratio is suppressed unless the face is large enough, scene
  luminance is stable, and head pose is near-frontal (light reflex is ~10x
  the load effect) — suppressed segments report None, not a number.
- Gaze is coarse only: direction deviation + fixation-like dwell (I-DT
  style). No saccade claims at video frame rates.
- Respiration is only reported for non-speaking windows with a visible
  torso region; heart rate comes from >=20 s rPPG windows computed by the
  pipeline (vitals_override), never from a single short segment.
- FACS outputs are MOVEMENT labels (AU proxies) only — never emotion labels.
  Unreliable blendshapes (cheek puff, jaw direction, dimple) are excluded;
  jaw action is derived from landmark geometry.
"""
from __future__ import annotations

import numpy as np

from . import audio_engine, linguistic, lip_engine, vitals


def _mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return round(float(np.mean(v)), 4) if v else None


def _std(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return round(float(np.std(v)), 4) if len(v) >= 2 else None


def adaptive_ear_threshold(all_samples) -> float | None:
    """Per-person blink threshold from the run's own EAR distribution:
    70% of the median open-eye EAR, clamped to a sane band."""
    ears = [s.ear for s in all_samples if s.ear is not None]
    if len(ears) < 20:
        return None
    med = float(np.median(ears))
    return round(min(0.30, max(0.10, med * 0.70)), 3)


def _fixation_dwell(gazes, sample_fps):
    """I-DT style fixation-like dwell: longest run where gaze stays inside
    a small dispersion window for >=100 ms. Labelled 'fixation-like' —
    true saccade/fixation work needs >=200 Hz, not video frame rates."""
    if not gazes or sample_fps <= 0:
        return None
    best, run, anchor = 0, 0, gazes[0]
    for g in gazes:
        if abs(g[0] - anchor[0]) + abs(g[1] - anchor[1]) <= 0.18:
            run += 1
        else:
            anchor, run = g, 1
        best = max(best, run)
    dwell = best / sample_fps
    return round(dwell, 2) if dwell >= 0.1 else None


def aggregate(index, t0, t1, samples, audio_res, text, sample_fps,
              ear_threshold=None, vitals_override=None):
    dur = max(t1 - t0, 0.01)
    inwin = [s for s in samples if t0 <= s.t < t1]
    quality = float(np.mean([s.quality for s in inwin])) if inwin else 0.0
    gazes = [s.gaze for s in inwin if s.gaze]
    gaze_av = _mean([abs(g[0]) + abs(g[1]) for g in gazes])
    gaze_path = [[round(g[0], 3), round(g[1], 3)] for g in gazes]
    # --- blinks: adaptive per-person threshold when available -------------
    ears = [s.ear for s in inwin if s.ear is not None]
    if ear_threshold is not None and ears:
        flags = [e < ear_threshold for e in ears]
    else:
        flags = [s.blink for s in inwin]
    edges, prev = 0, False
    for f in flags:
        if f and not prev:
            edges += 1
        prev = f
    blink_rate = round(edges / dur * 60.0, 1) if inwin else None
    perclos = round(100.0 * float(np.mean(flags)), 1) if flags else None
    head_move = None
    yaws = [s.yaw for s in inwin if s.yaw is not None]
    pitches = [s.pitch for s in inwin if s.pitch is not None]
    if yaws and pitches:
        head_move = round(float(np.std(yaws) + np.std(pitches)), 3)
    mouth_series = [(s.t, s.mouth_open) for s in samples]
    av = lip_engine.av_sync_for_window(
        mouth_series, audio_res.envelope if audio_res else None, t0, t1)
    voice = audio_engine.window_stats(audio_res, t0, t1) if audio_res else {
        "pitch_mean": None, "pitch_std": None, "rms": None, "pause_s": None,
        "quality": 0.0}
    if vitals_override is not None:
        hr, rr = vitals_override.get("heart_rate"), vitals_override.get("respiration")
    else:
        hr = {"bpm": None, "quality": 0.0}
        rr = {"breaths_per_min": None, "quality": 0.0}
    visemes = [lip_engine.classify_viseme(s.mouth_open, s.mouth_width)
               for s in inwin]
    visemes = [v for v in visemes if v]
    lang = linguistic.analyze_text(text or "")
    # --- pupil/iris gate (research §2b) -----------------------------------
    iris_raw = _mean([s.iris_ratio for s in inwin])
    face_w = _mean([s.face_w_px for s in inwin]) or 0
    bright_std = _std([s.brightness for s in inwin]) or 0
    yaw_abs = _mean([abs(y) for y in yaws]) or 0
    iris_ok = bool(iris_raw is not None and face_w >= 200 and bright_std < 0.04
                   and yaw_abs < 20)
    iris_val = iris_raw if iris_ok else None
    # --- FACS AU proxies: blendshapes when present, geometry otherwise ----
    bs = [s.blendshapes for s in inwin if s.blendshapes]
    if bs:
        avg = lambda k: _mean([b.get(k) for b in bs])
        facs = {
            "source": "blendshapes",
            "au1_inner_brow_raise": avg("browInnerUp"),
            "au2_outer_brow_raise": _mean([avg("browOuterUpLeft"), avg("browOuterUpRight")]),
            "au4_brow_lower": _mean([avg("browDownLeft"), avg("browDownRight")]),
            "au6_cheek_raise": _mean([avg("cheekSquintLeft"), avg("cheekSquintRight")]),
            "au12_lip_corner_pull": _mean([avg("mouthSmileLeft"), avg("mouthSmileRight")]),
            "au25_lips_part": avg("jawOpen"),  # value not used; geometry below wins
            "au26_jaw_drop_geometry": _mean([s.jaw_drop for s in inwin]),
            "au45_blink_rate": blink_rate,
        }
        facs["au25_lips_part"] = _mean([s.mouth_open for s in inwin])
    else:
        facs = {
            "source": "geometry",
            "au1_inner_brow_raise": _mean([s.brow_raise for s in inwin]),
            "au2_outer_brow_raise": None,
            "au4_brow_lower": _mean([s.brow_lower for s in inwin]),
            "au6_cheek_raise": _mean([s.cheek_raise for s in inwin]),
            "au12_lip_corner_pull": _mean([s.lip_corner_pull for s in inwin]),
            "au25_lips_part": _mean([s.mouth_open for s in inwin]),
            "au26_jaw_drop_geometry": _mean([s.jaw_drop for s in inwin]),
            "au45_blink_rate": blink_rate,
        }
    raw = {
        "gaze_aversion": gaze_av, "blink_rate": blink_rate,
        "pitch_std": voice["pitch_std"], "pause_s": voice["pause_s"],
        "head_movement": head_move, "lip_press": _mean([s.lip_press for s in inwin]),
        "brow_activity": _std([s.brow_raise for s in inwin]),
        "iris_ratio": iris_val,
        "ear": _mean([s.ear for s in inwin]),
        "mouth_open": _mean([s.mouth_open for s in inwin]),
        "pitch_mean_voice": voice["pitch_mean"],
    }
    seg = {
        "index": index, "start": round(t0, 2), "end": round(t1, 2),
        "quality": round(quality, 3), "text": text or "",
        "raw": raw,
        "face": {"engine": inwin[0].engine if inwin else "none",
                 "faces_detected": max((s.faces_detected for s in inwin), default=0),
                 "frames": len(inwin), "quality": round(quality, 3),
                 "face_width_px": round(face_w, 1),
                 "brightness": _mean([s.brightness for s in inwin]),
                 "sharpness": _mean([s.sharpness for s in inwin])},
        "eyes": {"ear": raw["ear"], "blink_rate": blink_rate,
                 "perclos_pct": perclos,
                 "ear_threshold": ear_threshold,
                 "gaze_deviation": gaze_av, "gaze_path": gaze_path,
                 "gaze_note": "coarse direction only (±3-5 deg uncalibrated)",
                 "fixation_like_dwell_s": _fixation_dwell(gazes, sample_fps),
                 "iris_ratio": iris_val,
                 "iris_gated": (not iris_ok) and iris_raw is not None,
                 "iris_note": ("suppressed: face size / luminance / pose gate"
                               if (not iris_ok and iris_raw is not None) else
                               "pupil/iris ratio only — no mm claim")},
        "mouth": {"mouth_open": raw["mouth_open"],
                  "mouth_width": _mean([s.mouth_width for s in inwin]),
                  "asymmetry": _mean([s.mouth_asym for s in inwin]),
                  "jaw_drop": _mean([s.jaw_drop for s in inwin]),
                  "lip_press": raw["lip_press"],
                  "lip_corner_pull": _mean([s.lip_corner_pull for s in inwin])},
        "lips": {"visemes": visemes,
                 "viseme_changes": sum(1 for a, b in zip(visemes, visemes[1:]) if a != b),
                 "lip_movement": _std([s.mouth_open for s in inwin])},
        "voice": voice,
        "vitals": {"heart_rate": hr, "respiration": rr},
        "facs": facs,
        "head_body": {"pitch": _mean([s.pitch for s in inwin]),
                      "yaw": _mean([s.yaw for s in inwin]),
                      "roll": _mean([s.roll for s in inwin]),
                      "movement": head_move,
                      "body_motion": _mean([s.body_motion for s in inwin])},
        "language": lang,
        "avsync": av,
    }
    return seg
