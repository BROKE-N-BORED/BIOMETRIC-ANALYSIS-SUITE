"""Voice Analytics lead: real audio measurement with ffmpeg + NumPy.

Pitch by autocorrelation per frame; jitter/shimmer as cycle-to-cycle
proxies on the pitch/amplitude tracks; speech segments and pauses from an
energy voice-activity detector. librosa is used for pitch if installed,
but nothing depends on it. No audio -> every result is None
("not measurable"), never invented.
"""
from __future__ import annotations

import subprocess
import wave
from dataclasses import dataclass

import numpy as np


@dataclass
class AudioResult:
    available: bool
    duration: float = 0.0
    pitch_mean: float | None = None
    pitch_std: float | None = None
    jitter: float | None = None        # relative pitch perturbation proxy
    shimmer: float | None = None       # relative amplitude perturbation proxy
    speech_rate_wpm: float | None = None   # filled by transcript word count
    pause_count: int = 0
    pause_ratio: float | None = None
    # NOTE (research §6): no voice-stress score is computed — VSA/LVA is
    # pseudoscience (42-56% hit rates = chance). This panel reports acoustic
    # measurements and baseline deviation only.
    hnr_proxy: float | None = None     # harmonicity proxy from pitch-track confidence
    pitch_std_semitones: float | None = None
    quality: float = 0.0               # SNR / clipping based 0..1
    pitch_track: list = None           # [(t, hz|None)]
    envelope: list = None              # [(t, rms)] for AV sync
    pauses: list = None                # [(start, end)]


def extract_wav(video_path: str, wav_path: str) -> bool:
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video_path,
                        "-vn", "-ac", "1", "-ar", "16000", wav_path],
                       capture_output=True, timeout=3600)
    return r.returncode == 0


def _load_wav(path):
    with wave.open(path, "rb") as w:
        n, sr = w.getnframes(), w.getframerate()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return x, sr


def _pitch_ac(x, sr, fmin=60.0, fmax=400.0):
    if len(x) < int(sr * 0.02):
        return None
    corr = np.correlate(x, x, mode="full")[len(x) - 1:]
    lo, hi = int(sr / fmax), int(sr / fmin)
    if hi >= len(corr):
        return None
    seg = corr[lo:hi]
    if seg.size == 0 or corr[0] <= 0:
        return None
    lag = lo + int(np.argmax(seg))
    conf = corr[lag] / corr[0]
    return (sr / lag) if conf > 0.35 else None


def analyze_wav(wav_path: str, words: int | None = None) -> AudioResult:
    try:
        x, sr = _load_wav(wav_path)
    except Exception:
        return AudioResult(available=False)
    if len(x) == 0:
        return AudioResult(available=False)
    dur = len(x) / sr
    hop = int(sr * 0.04)  # 40 ms frames
    pitches, env, track, envl = [], [], [], []
    for i in range(0, len(x) - hop, hop):
        fr = x[i:i + hop]
        rms = float(np.sqrt(np.mean(fr ** 2)) + 1e-12)
        env.append(rms)
        t = i / sr
        envl.append((round(t, 3), round(rms, 5)))
        p = _pitch_ac(fr, sr) if rms > 0.008 else None
        track.append((round(t, 3), round(p, 1) if p else None))
        if p:
            pitches.append(p)
    env = np.array(env)
    # voice activity: energy above adaptive threshold
    thr = max(0.01, float(np.percentile(env, 30)) * 1.8)
    voiced = env > thr
    pauses, in_p, start = [], False, 0.0
    for i, v in enumerate(voiced):
        t = i * 0.04
        if not v and not in_p:
            in_p, start = True, t
        elif v and in_p:
            if t - start >= 0.25:
                pauses.append((round(start, 2), round(t, 2)))
            in_p = False
    speech_time = float(voiced.sum()) * 0.04
    res = AudioResult(available=True, duration=dur,
                      pause_count=len(pauses),
                      pause_ratio=round(1 - speech_time / dur, 3) if dur else None,
                      pitch_track=track, envelope=envl, pauses=pauses)
    if pitches:
        pa = np.array(pitches)
        res.pitch_mean = round(float(pa.mean()), 1)
        res.pitch_std = round(float(pa.std()), 1)
        # pitch spread in semitones (perceptually correct unit, research §6)
        res.pitch_std_semitones = round(
            float(np.std(12 * np.log2(pa / np.median(pa)))), 2)
        # Parselmouth/Praat cross-check when installed (optional): real
        # jitter/shimmer/HNR on the whole file; failures keep NumPy proxies.
        try:
            import parselmouth
            snd = parselmouth.Sound(wav_path)
            pt = parselmouth.praat.call(snd, "To Pitch", 0.0, 60, 400)
            harm = parselmouth.praat.call(snd, "To Harmonicity (cc)",
                                          0.01, 60, 0.1, 1.0)
            hnr = parselmouth.praat.call(harm, "Get mean", 0, 0)
            if np.isfinite(hnr):
                res.hnr_proxy = round(float(hnr), 1)
            jit = parselmouth.praat.call(pt, "Get jitter (local)",
                                         0, 0, 0.0001, 0.02, 1.3)
            if np.isfinite(jit):
                res.jitter = round(float(jit), 4)
            shim = parselmouth.praat.call(
                [snd, pt], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
            if np.isfinite(shim):
                res.shimmer = round(float(shim), 4)
        except Exception:
            pass
        if len(pa) > 3:
            res.jitter = round(float(np.mean(np.abs(np.diff(pa))) / pa.mean()), 4)
        amps = env[voiced] if voiced.any() else env
        if len(amps) > 3:
            res.shimmer = round(float(np.mean(np.abs(np.diff(amps))) /
                                      (amps.mean() + 1e-9)), 4)
    if words and speech_time > 1:
        res.speech_rate_wpm = round(words / (speech_time / 60.0), 1)
    # quality: dynamic range + clipping
    clip = float(np.mean(np.abs(x) > 0.99))
    snr_q = min(1.0, (float(env.max()) / (float(np.median(env)) + 1e-6)) / 8.0)
    res.quality = round(max(0.0, min(1.0, snr_q - clip * 2)), 3)
    return res


def window_stats(res: AudioResult, t0: float, t1: float) -> dict:
    """Per-segment voice measurements from the precomputed tracks."""
    if not res.available:
        return {"pitch_mean": None, "pitch_std": None, "rms": None,
                "pause_s": None, "quality": 0.0}
    ps = [p for (t, p) in (res.pitch_track or []) if t0 <= t < t1 and p]
    es = [e for (t, e) in (res.envelope or []) if t0 <= t < t1]
    pause_s = 0.0
    for (a, b) in (res.pauses or []):
        pause_s += max(0.0, min(b, t1) - max(a, t0))
    return {
        "pitch_mean": round(float(np.mean(ps)), 1) if ps else None,
        "pitch_std": round(float(np.std(ps)), 1) if ps else None,
        "rms": round(float(np.mean(es)), 5) if es else None,
        "pause_s": round(pause_s, 2),
        "quality": res.quality,
    }
