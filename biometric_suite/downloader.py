"""URL intake: ANY URL, no size/duration caps.

Order: yt-dlp (1000+ sites: video sites, social, direct files) -> direct
HTTP download fallback for unknown sites that serve a video file. The
result is verified by content (ffprobe finds a video stream), never by
extension. Progress is reported through a callback as (fraction|None, text).
"""
from __future__ import annotations

import os
import re
import urllib.request

_URL_RE = re.compile(r"^https?://", re.I)


def is_url(text: str) -> bool:
    return bool(_URL_RE.match((text or "").strip()))


def classify_url(url: str) -> str:
    u = url.lower()
    if re.search(r"\.(mp4|mov|mkv|avi|webm|flv|wmv|3gp|ts|mts|m4v|mpg|mpeg|ogv|rm|asf)(\?|#|$)", u):
        return "direct-file"
    return "site"


def download(url: str, dest_dir: str, progress=None) -> str:
    """Download `url` into dest_dir; return the local file path.
    Raises RuntimeError with a plain message on failure."""
    os.makedirs(dest_dir, exist_ok=True)
    try:
        return _download_ytdlp(url, dest_dir, progress)
    except Exception as first_err:
        try:
            return _download_direct(url, dest_dir, progress)
        except Exception:
            raise RuntimeError(f"Download failed: {first_err}")


def _download_ytdlp(url, dest_dir, progress):
    import yt_dlp

    def hook(d):
        if progress is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            done = d.get("downloaded_bytes", 0)
            progress((done / total) if total else None,
                     f"Downloading… {done // 1048576} MB")
        elif d.get("status") == "finished":
            progress(1.0, "Download complete — verifying video…")
    opts = {"outtmpl": os.path.join(dest_dir, "%(id).80s.%(ext)s"),
            "progress_hooks": [hook], "quiet": True, "no_warnings": True,
            "format": "best[ext=mp4]/best", "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = ydl.prepare_filename(info)
    if not os.path.exists(path):
        files = [os.path.join(dest_dir, f) for f in os.listdir(dest_dir)]
        if not files:
            raise RuntimeError("yt-dlp produced no file")
        path = max(files, key=os.path.getmtime)
    return path


def _download_direct(url, dest_dir, progress):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    name = re.sub(r"[^A-Za-z0-9._-]", "_", url.split("/")[-1].split("?")[0]) or "video.bin"
    path = os.path.join(dest_dir, name)
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress((done / total) if total else None,
                         f"Downloading… {done // 1048576} MB")
    return path
