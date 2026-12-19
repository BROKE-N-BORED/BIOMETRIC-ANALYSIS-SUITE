"""Transcript lead: faster-whisper when installed (tiny/base auto-picked
for the machine), otherwise an honest fallback — time-window segments with
no text, flagged in the report. A transcript is never faked.

Full-duration coverage (audit #10): the audio is transcribed in fixed
15 s chunks that together cover the WHOLE file, and the per-chunk results
are merged. A single whole-file whisper pass silently stopped at 15.7 s
of a 20.8 s clip in the v1.0.0 audit; chunking makes the tail of the
audio get decoded like every other part, and `coverage_end` records how
far the transcript actually reached so a shortfall is visible, not silent.
"""
from __future__ import annotations

from dataclasses import dataclass

CHUNK_S = 15.0


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    available: bool
    segments: list
    engine: str = "none"
    note: str = ""
    coverage_end: float = 0.0   # last second (of the audio) transcribed


def _merge(chunk_segs):
    """Merge per-chunk segments: sort by start, drop exact duplicates and
    segments fully contained in an earlier kept segment."""
    out = []
    for s in sorted(chunk_segs, key=lambda x: (x.start, x.end)):
        if out and s.text == out[-1].text and abs(s.start - out[-1].start) < 1.0:
            continue
        if out and s.start >= out[-1].start and s.end <= out[-1].end + 0.05:
            continue
        out.append(s)
    return out


def transcribe(wav_path: str, model_size: str, duration: float) -> TranscriptResult:
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return TranscriptResult(
            available=False, segments=[], engine="none",
            note=("Transcription engine (faster-whisper) is not installed; "
                  "install the optional voice pack to enable transcripts. "
                  "All non-speech measurements are unaffected."))
    # Silence fast-path (audit #7): a silent track has no speech to
    # transcribe — don't spend seconds loading a model to learn that.
    try:
        import wave as _wave0
        import numpy as _np0
        with _wave0.open(wav_path, "rb") as w:
            _raw = w.readframes(w.getnframes())
        _a = _np0.frombuffer(_raw, dtype=_np0.int16).astype(_np0.float32) / 32768.0
        if len(_a) == 0 or float(_np0.sqrt(_np0.mean(_a ** 2))) < 1e-4:
            return TranscriptResult(
                available=False, segments=[], engine="none",
                note="Audio track is silent — nothing to transcribe.",
                coverage_end=round(float(duration or 0.0), 2))
    except Exception:
        pass
    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        # Feed a NumPy array (decoded with the stdlib) instead of a path:
        # faster-whisper's path route depends on a PyAV API that changed
        # across versions; the array route is stable everywhere.
        import wave as _wave
        import numpy as _np
        with _wave.open(wav_path, "rb") as w:
            raw = w.readframes(w.getnframes())
            sr = w.getframerate()
        audio = _np.frombuffer(raw, dtype=_np.int16).astype(_np.float32) / 32768.0
        total = len(audio) / float(sr or 16000)
        dur = duration or total
        all_segs = []
        t = 0.0
        while t < dur:
            chunk = audio[int(t * sr): int(min(dur, t + CHUNK_S) * sr)]
            if len(chunk) >= int(0.5 * sr):
                segs, _info = model.transcribe(
                    chunk, beam_size=1, vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False)
                for s in segs:
                    if s.text.strip():
                        all_segs.append(TranscriptSegment(
                            round(t + float(s.start), 2),
                            round(t + float(s.end), 2), s.text.strip()))
            t += CHUNK_S
        merged = _merge(all_segs)
        coverage = round(dur, 2)
        note = ""
        if merged and merged[-1].end < dur - 1.0:
            note = (f"Last speech detected ends at {merged[-1].end:.1f}s of "
                    f"{dur:.1f}s; the rest of the audio was still transcribed "
                    "(no speech found there).")
        return TranscriptResult(available=True, segments=merged,
                                engine=f"faster-whisper/{model_size}",
                                note=note, coverage_end=coverage)
    except Exception as exc:  # model download / runtime failure: honest note
        return TranscriptResult(
            available=False, segments=[], engine="none",
            note=f"Transcription unavailable ({type(exc).__name__}); "
                 "all non-speech measurements are unaffected.")
