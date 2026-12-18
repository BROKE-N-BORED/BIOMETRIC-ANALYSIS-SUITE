"""Vitals lead: rPPG heart rate (POS method) + respiration estimate.

Both are quality-gated: when the signal is too noisy the result is
"not measurable" (None) — a number is never invented.
"""
from __future__ import annotations

import numpy as np


def _bandpass(x, fs, lo, hi):
    n = len(x)
    if n < 16:
        return x
    X = np.fft.rfft(x * np.hanning(n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    X[(freqs < lo) | (freqs > hi)] = 0
    return np.fft.irfft(X, n)


def rppg_bpm(rgb_series, fs: float, t0: float, t1: float) -> dict:
    """POS rPPG over one window. rgb_series: [(t, (r,g,b))]."""
    out = {"bpm": None, "quality": 0.0}
    pts = [(t, rgb) for (t, rgb) in rgb_series if t0 <= t < t1 and rgb]
    if len(pts) < fs * 6:            # need >= ~6 s of skin colour samples
        return out
    sig = np.array([p[1] for p in pts], dtype=np.float64)
    sig = sig / (sig.mean(axis=0) + 1e-9)
    # POS projection
    xs = sig[:, 0] - sig[:, 1]
    ys = sig[:, 0] + sig[:, 1] - 2 * sig[:, 2]
    alpha = xs.std() / (ys.std() + 1e-9)
    h = xs + alpha * ys
    h = _bandpass(h - h.mean(), fs, 0.7, 3.0)      # 42..180 bpm band
    spec = np.abs(np.fft.rfft(h * np.hanning(len(h))))
    freqs = np.fft.rfftfreq(len(h), 1 / fs)
    band = (freqs >= 0.7) & (freqs <= 3.0)
    if not band.any() or spec[band].max() <= 0:
        return out
    peak = freqs[band][int(np.argmax(spec[band]))]
    # quality = spectral concentration around the peak
    total = spec[band].sum() + 1e-12
    near = spec[band & (np.abs(freqs - peak) < 0.12)].sum()
    q = float(near / total)
    out["quality"] = round(q, 3)
    if q >= 0.28:                    # gate: only report when concentrated
        out["bpm"] = round(float(peak * 60.0), 1)
    return out


def respiration_rate(head_y_series, fs: float, t0: float, t1: float) -> dict:
    """Breathing estimate from subtle vertical head/face movement."""
    out = {"breaths_per_min": None, "quality": 0.0}
    pts = [(t, v) for (t, v) in head_y_series if t0 <= t < t1 and v is not None]
    if len(pts) < fs * 8:
        return out
    y = np.array([p[1] for p in pts], dtype=np.float64)
    y = y - np.convolve(y, np.ones(15) / 15, mode="same")  # remove drift
    y = _bandpass(y, fs, 0.1, 0.6)                          # 6..36 /min band
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1 / fs)
    band = (freqs >= 0.1) & (freqs <= 0.6)
    if not band.any() or spec[band].max() <= 0:
        return out
    peak = freqs[band][int(np.argmax(spec[band]))]
    total = spec[band].sum() + 1e-12
    q = float(spec[band & (np.abs(freqs - peak) < 0.05)].sum() / total)
    out["quality"] = round(q, 3)
    if q >= 0.30:
        out["breaths_per_min"] = round(float(peak * 60.0), 1)
    return out
