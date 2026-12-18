"""Swarm coordinator (SWARMIT pattern).

One Coordinator for the whole job. One Lead per analytics domain, each
with a core crew doing the real work:

  Face Capture (segment frame workers) · Eye Analytics · Mouth Analytics ·
  Lip Reading / AV Sync · Voice Analytics · Vitals · Expression / FACS ·
  Head & Body · Language / Statement · Baseline & Scoring

Face Capture is the parallel stage: the video is split into time segments
and duplicate workers (each with its own engine instance and its own
result record) process different segments at the same time. Concurrency
is sized from MEASURED cpu/RAM — no fixed worker count or cap. All other
leads run their real measurement code over the merged samples.

Merge is deterministic in timeline order: swarm output == sequential
output for the same input (proven in the eval suite).
Failure isolation per worker, retry once, Emergency Stop / cancel blocks
new segment work without corrupting finished work, resume reuses cached
per-segment sample files. The Records Keeper logs wins/failures/skips per
lead, dedupes, and flags gaps.
"""
from __future__ import annotations

import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import audio_engine, face_engine, pipeline, transcript_engine, video_engine
from .settings_auto import auto_settings

LEADS = ["Face Capture", "Eye Analytics", "Mouth Analytics",
         "Lip Reading / AV Sync", "Voice Analytics", "Vitals",
         "Expression / FACS", "Head & Body", "Language / Statement",
         "Baseline & Scoring"]


def dynamic_concurrency(cpu_count=None, free_gb=None) -> int:
    """Size the crew from measured resources: roughly one face worker per
    ~0.7 GB of free RAM, bounded by CPUs — measured, never a fixed cap."""
    cpus = cpu_count or (os.cpu_count() or 2)
    if free_gb is None:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable"):
                        free_gb = int(line.split()[1]) / 1e6
                        break
        except Exception:
            free_gb = 4.0
    by_ram = max(1, int(free_gb / 0.7))
    return max(1, min(cpus, by_ram))


class RecordsKeeper:
    def __init__(self):
        self.records, self._seen = [], set()
        self._lock = threading.Lock()

    def log(self, lead, segment, status, detail=""):
        key = (lead, segment, status, detail)
        with self._lock:
            if key in self._seen:
                return
            self._seen.add(key)
            self.records.append({"lead": lead, "segment": segment,
                                 "status": status, "detail": detail})

    def gaps(self, expected_segments):
        done = {r["segment"] for r in self.records
                if r["lead"] == "Face Capture" and r["status"] == "done"}
        return [i for i in range(expected_segments) if i not in done]


class SwarmCoordinator:
    def __init__(self, on_event=None, cache_dir=None):
        self.on_event = on_event or (lambda kind, **kw: None)
        self.cache_dir = cache_dir
        self.frame_callback = None    # GUI live preview: (t, annotated, sample)
        self.stop_event = threading.Event()
        self.keeper = RecordsKeeper()
        self.workers_active = {}   # worker_id -> (lead, segment_index)
        self._lock = threading.Lock()

    def emergency_stop(self):
        self.stop_event.set()

    def _event(self, kind, **kw):
        self.on_event(kind, **kw)

    # -- one worker's real job: face-capture one time segment --------------
    def _segment_job(self, path, seg, sample_fps, worker_id):
        idx, t0, t1 = seg
        with self._lock:
            self.workers_active[worker_id] = ("Face Capture", idx)
        self._event("worker", worker=worker_id, lead="Face Capture",
                    segment=idx, state="working")
        cache_file = None
        if self.cache_dir:
            cache_file = os.path.join(self.cache_dir, f"seg_{idx}.pkl")
            if os.path.exists(cache_file):
                with open(cache_file, "rb") as f:
                    dicts = pickle.load(f)
                self.keeper.log("Face Capture", idx, "done", "resumed from cache")
                with self._lock:
                    self.workers_active.pop(worker_id, None)
                return idx, [pipeline._sample_from_dict(d) for d in dicts]
        last_err = None
        for attempt in (1, 2):   # retry once
            if self.stop_event.is_set():
                self.keeper.log("Face Capture", idx, "skipped", "stopped")
                with self._lock:
                    self.workers_active.pop(worker_id, None)
                return idx, []
            try:
                samples = pipeline.extract_samples(
                    path, t0, t1, sample_fps, on_frame=self.frame_callback)
                if cache_file:
                    with open(cache_file, "wb") as f:
                        pickle.dump([pipeline._sample_to_dict(s) for s in samples], f)
                self.keeper.log("Face Capture", idx, "done",
                                f"{len(samples)} frames")
                with self._lock:
                    self.workers_active.pop(worker_id, None)
                self._event("segment_done", segment=idx)
                return idx, samples
            except Exception as exc:
                last_err = exc
                self.keeper.log("Face Capture", idx, "retry",
                                f"attempt {attempt}: {type(exc).__name__}")
        self.keeper.log("Face Capture", idx, "failed", str(last_err))
        with self._lock:
            self.workers_active.pop(worker_id, None)
        return idx, []

    # -- the whole job -------------------------------------------------------
    def run(self, path, priority_time=None, baseline_marked=None):
        info = video_engine.probe(path)
        if info is None:
            raise RuntimeError("No video stream found in that file.")
        settings = auto_settings(info.duration)
        segs = video_engine.make_segments(info.duration, settings.segment_seconds)
        # playhead segment first, then the rest in timeline order
        if priority_time is not None:
            segs = sorted(segs, key=lambda s: (abs((s[1] + s[2]) / 2 - priority_time), s[0]))
        n_workers = dynamic_concurrency()
        self._event("plan", leads=LEADS, workers=n_workers,
                    segments=len(segs), settings=settings.describe())
        by_index = {}
        done = 0
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {}
            for wid, seg in enumerate(segs):
                if self.stop_event.is_set():
                    self.keeper.log("Face Capture", seg[0], "skipped", "stopped")
                    continue
                futs[pool.submit(self._segment_job, path, seg,
                                 settings.sample_fps, wid % n_workers)] = seg[0]
            for fut in as_completed(futs):
                idx, samples = fut.result()
                by_index[idx] = samples
                done += 1
                self._event("progress", fraction=done / max(1, len(segs)),
                            done=done, total=len(segs))
        # deterministic merge in timeline order
        samples = []
        for idx in sorted(by_index):
            samples.extend(sorted(by_index[idx], key=lambda s: s.t))
        samples.sort(key=lambda s: s.t)
        gaps = self.keeper.gaps(len(video_engine.make_segments(info.duration, settings.segment_seconds)))
        if gaps:
            self.keeper.log("Records Keeper", -1, "gap",
                            f"segments without face data: {gaps}")
        # Voice + Language leads (single real jobs, sequential by design)
        import tempfile
        from .history import data_dir
        tmp = tempfile.mkdtemp(prefix="bas-swarm-",
                                dir=os.path.join(data_dir(), "cache"))
        audio_res = audio_engine.AudioResult(available=False)
        transcript = transcript_engine.TranscriptResult(available=False, segments=[])
        wav = os.path.join(tmp, "audio.wav")
        if info.has_audio and audio_engine.extract_wav(path, wav):
            self.keeper.log("Voice Analytics", -1, "done", "audio extracted")
            audio_res = audio_engine.analyze_wav(wav)
            transcript = transcript_engine.transcribe(wav, settings.whisper_model,
                                                      info.duration)
            if transcript.available:
                words = sum(len(s.text.split()) for s in transcript.segments)
                audio_res = audio_engine.analyze_wav(wav, words=words)
                self.keeper.log("Language / Statement", -1, "done",
                                f"{words} words transcribed")
            else:
                self.keeper.log("Language / Statement", -1, "skipped",
                                transcript.note or "no transcript engine")
        else:
            self.keeper.log("Voice Analytics", -1, "skipped", "no audio track")
        result = pipeline.build_result(path, info, settings, samples,
                                       audio_res, transcript,
                                       baseline_marked=baseline_marked,
                                       records=self.keeper.records)
        result["swarm"] = {"workers": n_workers, "leads": LEADS,
                           "stopped": bool(self.stop_event.is_set())}
        self._event("finished", result=result)
        return result
