"""Baseline & Scoring lead.

Accuracy rules enforced here:
- Every deviation is measured against THIS PERSON's baseline (first
  calm/neutral portion of the run, or a user-marked known-truth range) —
  z-scores vs that baseline, never fixed universal thresholds.
- Every segment score carries a confidence from tracking/audio quality.
  Segments under the quality gate are marked low-confidence and excluded
  from the overall averages instead of being scored as deception.
- A signal with no measurable data in a segment is None -> "not measurable".
- Weights are pluggable (weights.json) so research findings apply without
  a rewrite.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_weights(path: str | None = None) -> dict:
    p = path or os.path.join(_HERE, "weights.json")
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {"signals": {}, "z_to_signal": 22.0, "low_confidence_quality": 0.45}


def _series_stats(values):
    v = [x for x in values if x is not None and np.isfinite(x)]
    if len(v) < 3:
        return None, None
    return float(np.mean(v)), float(np.std(v) + 1e-9)


def build_baseline(segments: list[dict], fraction: float = 0.2,
                   marked: tuple | None = None) -> dict:
    """Baseline = stats over the first `fraction` of segments (or the
    user-marked known-truth time range)."""
    if marked:
        base = [s for s in segments if s["start"] >= marked[0] and s["end"] <= marked[1]]
    else:
        n = max(1, int(math.ceil(len(segments) * fraction)))
        base = segments[:n]
    keys = set()
    for s in segments:
        keys.update(k for k, v in s.get("raw", {}).items() if isinstance(v, (int, float)))
    stats = {}
    for k in keys:
        m, sd = _series_stats([s["raw"].get(k) for s in base])
        if m is None:
            vals = [s["raw"].get(k) for s in base if s["raw"].get(k) is not None]
            if vals:
                m = float(np.mean(vals))
        if m is None:
            continue
        if sd is None:
            # short baselines have no variance of their own: fall back to
            # this person's whole-session variability (same person, same
            # session — still baseline-relative, mean stays the baseline's)
            _gm, gsd = _series_stats([s["raw"].get(k) for s in segments])
            sd = gsd if gsd else max(abs(m) * 0.1, 1e-6)
        stats[k] = {"mean": m, "std": sd}
    return {"segment_count": len(base), "stats": stats,
            "indices": [s["index"] for s in base],
            "source": "user-marked" if marked else "first-portion"}


# raw key -> (signal name, direction) direction +1: higher = more signal
# Research (DePaulo 2003 / Luke 2019): gaze aversion (d~0.03) and pupil
# dilation (4 estimates, light-confounded) are NOT deception cues — they are
# measured and reported, but excluded from this composite. AV-sync mismatch
# is an edit/dub indicator, reported separately, also excluded here.
SIGNAL_MAP = {
    "blink_rate": ("blink_deviation", +1),
    "pitch_std": ("pitch_variability", +1),
    "pitch_mean_voice": ("pitch_level", +1),
    "pause_s": ("pause_anomaly", +1),
    "head_movement": ("head_movement", +1),
    "lip_press": ("mouth_tension", +1),
    "brow_activity": ("brow_activity", +1),
}
# Signals measured per segment but never entered into the composite:
UNSCALED_SIGNALS = ("gaze_aversion", "iris_ratio")


def score_segments(segments: list[dict], baseline: dict, weights: dict,
                   av_by_segment: dict | None = None) -> list[dict]:
    """Attach per-signal 0..100 deception-signal scores, consistency and
    confidence to each segment (in place, also returned)."""
    w = weights.get("signals", {})
    zscale = float(weights.get("z_to_signal", 22.0))
    qgate = float(weights.get("low_confidence_quality", 0.45))
    stats = baseline.get("stats", {})
    base_idx = set(baseline.get("indices") or [])
    by_index = {s["index"]: s for s in segments}
    for s in segments:
        raw = s.get("raw", {})
        if s["index"] in base_idx:
            # Leave-one-out: a baseline segment is scored against the
            # OTHER baseline segments, never against itself. With a
            # single baseline segment there is nothing honest to score
            # it against — it stays unscored (audit #18: it previously
            # read exactly 100.0 by construction).
            others = [by_index[i] for i in base_idx if i != s["index"]]
            if not others:
                s["signals"] = {sig: None for _, (sig, _d) in SIGNAL_MAP.items()}
                s["signals"]["av_mismatch"] = None
                s["deception_signal"] = None
                s["consistency"] = None
                s["confidence"] = round(float(s.get("quality", 0.0)), 3)
                s["low_confidence"] = bool(float(s.get("quality", 0.0)) < qgate)
                s["baseline_segment"] = True
                continue
            loo = {}
            for k in stats:
                m, sd = _series_stats([o["raw"].get(k) for o in others])
                if m is None:
                    vals = [o["raw"].get(k) for o in others if o["raw"].get(k) is not None]
                    if vals:
                        m = float(np.mean(vals))
                if m is None:
                    continue
                if sd is None:
                    sd = stats[k]["std"]
                loo[k] = {"mean": m, "std": sd}
            seg_stats = loo
        else:
            seg_stats = stats
        quality = float(s.get("quality", 0.0))
        sig_scores = {}
        for raw_key, (sig, _dir) in SIGNAL_MAP.items():
            val, base = raw.get(raw_key), seg_stats.get(raw_key)
            if val is None or base is None:
                sig_scores[sig] = None          # not measurable
                continue
            z = abs((val - base["mean"]) / base["std"])
            sig_scores[sig] = round(min(100.0, z * zscale), 1)
        av = (av_by_segment or {}).get(s["index"])
        if av and av.get("sync_match") is False:
            sig_scores["av_mismatch"] = round(
                min(100.0, 55.0 + abs(av.get("sync_offset_ms") or 0) / 12.0), 1)
        elif av and av.get("sync_match") is True:
            sig_scores["av_mismatch"] = 5.0
        else:
            sig_scores["av_mismatch"] = None
        low_conf = quality < qgate
        # av_mismatch is displayed per segment but excluded from the
        # deviation composite (it indicates edit/dub, not a body signal).
        measured = [(k, v) for k, v in sig_scores.items()
                    if v is not None and k != "av_mismatch"]
        if measured and not low_conf:
            tw = sum(w.get(k, 0.08) for k, _ in measured) or 1.0
            deception = sum(v * w.get(k, 0.08) for k, v in measured) / tw
            s["deception_signal"] = round(float(deception), 1)
            s["consistency"] = round(100.0 - float(deception), 1)
        else:
            s["deception_signal"] = None
            s["consistency"] = None
        s["signals"] = sig_scores
        s["confidence"] = round(quality, 3)
        s["low_confidence"] = bool(low_conf)
    return segments


def overall(segments: list[dict]) -> dict:
    """Overall numbers reconcile exactly with the scored (non-low-confidence)
    segment values: overall consistency = mean of segment consistencies."""
    scored = [s for s in segments
              if s.get("consistency") is not None and not s.get("low_confidence")]
    if not scored:
        return {"consistency": None, "deception_signal": None,
                "calm_baseline": None, "scored_segments": 0,
                "total_segments": len(segments)}
    cons = float(np.mean([s["consistency"] for s in scored]))
    dec = float(np.mean([s["deception_signal"] for s in scored]))
    # calm/baseline %: share of scored segments whose deviation is low
    calm = 100.0 * float(np.mean([1.0 if s["deception_signal"] < 35 else 0.0
                                  for s in scored]))
    # 95% CI on the consistency mean (research §8: always report uncertainty)
    n = len(scored)
    sd = float(np.std([s["consistency"] for s in scored])) if n > 1 else 0.0
    ci = round(1.96 * sd / math.sqrt(n), 1) if n > 1 else None
    grade = ("high" if n >= 8 and sd < 18 else
             "medium" if n >= 4 else "low")
    return {"consistency": round(cons, 1), "deception_signal": round(dec, 1),
            "calm_baseline": round(calm, 1), "scored_segments": n,
            "total_segments": len(segments), "consistency_ci95": ci,
            "confidence_grade": grade}
