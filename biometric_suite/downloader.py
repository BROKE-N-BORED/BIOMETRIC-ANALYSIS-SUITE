"""URL intake: ANY URL, no size/duration caps.

Order: yt-dlp (1000+ sites: video sites, social, direct files) -> direct
HTTP download fallback for unknown sites that serve a video file. The
result is verified by content (ffprobe finds a video stream), never by
extension or by a download that merely succeeded — a web page saved by
the fallback is a failure, not a video. Progress is reported through a
callback as (fraction|None, text). All failures raise RuntimeError with
ONE plain-language sentence a non-technical user can act on.
"""
from __future__ import annotations

import os
import re
import urllib.request

_URL_RE = re.compile(r"^https?://", re.I)

PLAIN_FAIL = ("Couldn't get a video from that link — check the link and "
              "your connection, then try again.")
PLAIN_NOT_VIDEO = ("That link didn't give a video file — it returned a "
                   "web page instead. Try the page's own download or "
                   "share link.")


def is_url(text: str) -> bool:
    return bool(_URL_RE.match((text or "").strip()))


def classify_url(url: str) -> str:
    u = url.lower()
    if re.search(r"\.(mp4|mov|mkv|avi|webm|flv|wmv|3gp|ts|mts|m4v|mpg|mpeg|ogv|rm|asf)(\?|#|$)", u):
        return "direct-file"
    return "site"


def _is_video_file(path: str) -> bool:
    """Content verification: ffprobe must find a video stream."""
    try:
        from . import video_engine
        return os.path.exists(path) and video_engine.probe(path) is not None
    except Exception:
        return False


def _looks_like_html(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(512).lstrip().lower()
        return head.startswith(b"<!doctype") or head.startswith(b"<html")
    except Exception:
        return False


def download(url: str, dest_dir: str, progress=None) -> str:
    """Download `url` into dest_dir; return the local file path of a
    VERIFIED video file. Raises RuntimeError with a plain message."""
    os.makedirs(dest_dir, exist_ok=True)
    saw_html = False
    # Route 1: yt-dlp
    try:
        path = _download_ytdlp(url, dest_dir, progress)
        if _is_video_file(path):
            return path
        saw_html = saw_html or _looks_like_html(path)
    except RuntimeError as e:
        saw_html = saw_html or str(e) == PLAIN_NOT_VIDEO
    except Exception:
        pass
    # Route 2: direct HTTP download
    try:
        path = _download_direct(url, dest_dir, progress)
        if _is_video_file(path):
            return path
        saw_html = saw_html or _looks_like_html(path)
    except RuntimeError as e:
        saw_html = saw_html or str(e) == PLAIN_NOT_VIDEO
    except Exception:
        pass
    raise RuntimeError(PLAIN_NOT_VIDEO if saw_html else PLAIN_FAIL)


def _download_ytdlp(url, dest_dir, progress):
    import yt_dlp

    class _Quiet(yt_dlp.postprocessor.common.PostProcessor):
        pass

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
            raise RuntimeError(PLAIN_FAIL)
        path = max(files, key=os.path.getmtime)
    return path


def _download_direct(url, dest_dir, progress):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    name = re.sub(r"[^A-Za-z0-9._-]", "_", url.split("/")[-1].split("?")[0]) or "video.bin"
    path = os.path.join(dest_dir, name)
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        ctype = (r.headers.get("Content-Type") or "").lower()
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        first = True
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            if first and b"<html" in chunk[:512].lower():
                f.close()
                try:
                    os.remove(path)
                except OSError:
                    pass
                raise RuntimeError(PLAIN_NOT_VIDEO)
            first = False
            f.write(chunk)
            done += len(chunk)
            if progress:
                progress((done / total) if total else None,
                         f"Downloading… {done // 1048576} MB")
    return path
