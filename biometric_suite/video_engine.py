"""Video intake + streaming frame access.

NO size cap, NO duration cap, NO extension whitelist. A file is a video if
ffprobe (content detection) finds a video stream in it — any format ffmpeg
can decode. Frames are streamed from disk one at a time; a whole video is
never loaded into RAM, so multi-hour / multi-GB files fit an 8 GB PC.
Analysis state is per-segment on disk-friendly structures and resumable.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool
    codec: str = ""

    def describe(self):
        return {"path": self.path, "duration_s": round(self.duration, 2),
                "fps": self.fps, "width": self.width, "height": self.height,
                "has_audio": self.has_audio, "codec": self.codec}


def probe(path: str) -> VideoInfo | None:
    """Content-based detection via ffprobe. Returns None if no video stream."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "stream=codec_type,codec_name,width,height,r_frame_rate",
             "-show_entries", "format=duration", "-of", "json", path],
            capture_output=True, text=True, timeout=120)
        data = json.loads(out.stdout or "{}")
    except Exception:
        return None
    streams = data.get("streams", [])
    vids = [s for s in streams if s.get("codec_type") == "video"]
    if not vids:
        return None
    v = vids[0]
    dur = float(data.get("format", {}).get("duration") or 0)
    num, _, den = (v.get("r_frame_rate") or "25/1").partition("/")
    try:
        fps = float(num) / float(den or 1)
    except Exception:
        fps = 25.0
    if dur <= 0:  # fall back to OpenCV metadata
        cap = cv2.VideoCapture(path)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        f = cap.get(cv2.CAP_PROP_FPS) or fps
        dur = (n / f) if n and f else 0.0
        cap.release()
    return VideoInfo(path=path, duration=dur, fps=fps or 25.0,
                     width=int(v.get("width") or 0),
                     height=int(v.get("height") or 0),
                     has_audio=any(s.get("codec_type") == "audio" for s in streams),
                     codec=v.get("codec_name") or "")


def is_video(path: str) -> bool:
    return probe(path) is not None


def iter_sampled_frames(path: str, sample_fps: float, start: float = 0.0,
                        end: float | None = None):
    """Yield (t_seconds, frame_bgr) at sample_fps, streaming from disk."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / max(sample_fps, 0.05))))
    idx = 0
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        idx = int(start * src_fps)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / src_fps
        if end is not None and t > end:
            break
        if (idx % step) == 0:
            yield t, frame
        idx += 1
    cap.release()


def frame_at(path: str, t: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def make_segments(duration: float, segment_seconds: float) -> list[tuple[int, float, float]]:
    """Split a timeline into (index, start, end) segments — any duration."""
    segs, i, t = [], 0, 0.0
    while t < duration:
        e = min(duration, t + segment_seconds)
        segs.append((i, t, e))
        i, t = i + 1, e
    return segs or [(0, 0.0, duration)]
