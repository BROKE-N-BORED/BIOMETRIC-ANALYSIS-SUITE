"""Lip Reading / AV Sync lead.

Real, light, honest:
- Viseme classification from lip geometry per frame: mouth aperture and
  width ratios are bucketed into viseme classes (closed, narrow, open,
  wide, round proxy). This is a landmark/viseme layer — NOT a word
  transcript. Word-level lip reading needs a heavy AV model, exposed here
  as an optional download hook (`lip_model_available`); without it, no lip
  transcript is produced and none is faked.
- Audio-visual sync: the mouth-opening envelope is correlated against the
  audio energy envelope at multiple lags (SyncNet-style envelope
  correlation). Per segment: best lag in ms, correlation, and a match /
  mismatch flag with confidence.
"""
from __future__ import annotations

import numpy as np


def classify_viseme(mouth_open: float | None, mouth_width: float | None) -> str | None:
    if mouth_open is None or mouth_width is None:
        return None
    if mouth_open < 0.012:
        return "closed"          # M/B/P class
    if mouth_open < 0.045:
        return "narrow"          # F/V + short vowels class
    if mouth_width > 0.42 and mouth_open < 0.09:
        return "wide"            # EE class
    if mouth_width < 0.30 and mouth_open >= 0.045:
        return "round"           # OO/W class proxy
    return "open"                # AH/AE class


def viseme_sequence(samples) -> list:
    return [(s.t, classify_viseme(s.mouth_open, s.mouth_width)) for s in samples]


def lip_model_available() -> bool:
    """Heavy word-level lip-reading model (optional download) presence check."""
    try:
        import importlib.util
        return importlib.util.find_spec("auto_avsr") is not None
    except Exception:
        return False


def _resample(series, t0, t1, hz=25.0):
    """series: [(t, v)] -> fixed-rate array over [t0, t1], gaps interpolated."""
    n = max(2, int((t1 - t0) * hz))
    ts = np.linspace(t0, t1, n)
    if not series:
        return ts, np.zeros(n)
    xs = np.array([p[0] for p in series]); ys = np.array([p[1] for p in series])
    return ts, np.interp(ts, xs, ys)


def av_sync_for_window(mouth_series, audio_envelope, t0, t1,
                       max_lag_ms=600.0) -> dict:
    """Correlate mouth-opening vs audio envelope in one window.
    Positive offset = audio lags lips by that many ms."""
    _, m = _resample([(t, v) for (t, v) in mouth_series if v is not None], t0, t1)
    _, a = _resample([(t, v) for (t, v) in (audio_envelope or [])], t0, t1)
    out = {"sync_offset_ms": None, "sync_corr": None, "sync_match": None,
           "confidence": 0.0}
    if m.std() < 1e-6 or a.std() < 1e-6 or len(m) < 10:
        return out  # silence or still lips: not measurable, not a mismatch
    m = (m - m.mean()) / m.std(); a = (a - a.mean()) / a.std()
    hz = 25.0
    max_lag = int(max_lag_ms / 1000.0 * hz)
    best_lag, best_corr = 0, -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            c = np.corrcoef(m[:lag], a[-lag:])[0, 1]
        elif lag > 0:
            c = np.corrcoef(m[lag:], a[:-lag])[0, 1]
        else:
            c = np.corrcoef(m, a)[0, 1]
        if np.isfinite(c) and c > best_corr:
            best_corr, best_lag = float(c), lag
    offset_ms = round(best_lag / hz * 1000.0, 1)
    conf = round(max(0.0, min(1.0, (best_corr + 0.2) / 1.0)), 3)
    out.update({"sync_offset_ms": offset_ms, "sync_corr": round(best_corr, 3),
                "sync_match": bool(abs(offset_ms) <= 120 and best_corr >= 0.25),
                "confidence": conf})
    return out
