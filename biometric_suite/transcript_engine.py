"""Transcript lead: faster-whisper when installed (tiny/base auto-picked
for the machine), otherwise an honest fallback — time-window segments with
no text, flagged in the report. A transcript is never faked."""
from __future__ import annotations

from dataclasses import dataclass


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


def transcribe(wav_path: str, model_size: str, duration: float) -> TranscriptResult:
    try:
        from faster_whisper import WhisperModel
    except Exception:
        return TranscriptResult(
            available=False, segments=[], engine="none",
            note=("Transcription engine (faster-whisper) is not installed; "
                  "install the optional voice pack to enable transcripts. "
                  "All non-speech measurements are unaffected."))
    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        # Feed a NumPy array (decoded with the stdlib) instead of a path:
        # faster-whisper's path route depends on a PyAV API that changed
        # across versions; the array route is stable everywhere.
        import wave as _wave
        import numpy as _np
        with _wave.open(wav_path, "rb") as w:
            raw = w.readframes(w.getnframes())
        audio = _np.frombuffer(raw, dtype=_np.int16).astype(_np.float32) / 32768.0
        segs, _info = model.transcribe(audio, beam_size=1, vad_filter=False)
        out = [TranscriptSegment(float(s.start), float(s.end), s.text.strip())
               for s in segs if s.text.strip()]
        return TranscriptResult(available=True, segments=out,
                                engine=f"faster-whisper/{model_size}")
    except Exception as exc:  # model download / runtime failure: honest note
        return TranscriptResult(
            available=False, segments=[], engine="none",
            note=f"Transcription unavailable ({type(exc).__name__}); "
                 "all non-speech measurements are unaffected.")
