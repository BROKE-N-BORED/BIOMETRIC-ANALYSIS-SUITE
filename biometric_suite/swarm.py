"""Swarm coordinator (SWARMIT pattern) — v1.1: real parallel workers.

One Coordinator for the whole job. One Lead per analytics domain, each
with a core crew doing the real work:

  Face Capture (segment frame workers) · Eye Analytics · Mouth Analytics ·
  Lip Reading / AV Sync · Voice Analytics · Vitals · Expression / FACS ·
  Head & Body · Language / Statement · Baseline & Scoring

How the work actually runs (audit #4/#5 fixes):
- Face Capture: duplicate workers in SEPARATE PROCESSES (ProcessPool),
  one segment each, sized from measured CPU/RAM — no fixed cap. Every
  job records its PID and start/end timestamps, so concurrency overlap
  is provable from the records, not claimed.
- Voice + Language: whole-file jobs run concurrently with the face
  stage (thread), also recorded.
- Segment analysis: after samples are merged, one job per segment runs
  in the process pool; each job executes every domain lead's real
  measurement code for that segment (segments.aggregate) and the
  coordinator logs a record per lead per segment.
- Records Keeper records are emitted LIVE (event per record) so the
  Swarm tab fills during the run, not only at the end.
- Emergency Stop: sets the stop flag, cancels pending futures and
  TERMINATES pool processes — work is dead within seconds, finished
  segments are kept, and a partial result is still built.
- Merge is deterministic in timeline order: swarm output == sequential
  output for the same input (proven in the eval suite).
"""
from __future__ import annotations

import os
import pickle
import threading
import time
import multiprocessing as _mp
from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor,
                                ThreadPoolExecutor, wait)

_MP_CTX = _mp.get_context("spawn")   # never fork a Qt/mediapipe process

from . import audio_engine, pipeline, transcript_engine, video_engine
from .settings_auto import auto_settings

LEADS = ["Face Capture", "Eye Analytics", "Mouth Analytics",
         "Lip Reading / AV Sync", "Voice Analytics", "Vitals",
         "Expression / FACS", "Head & Body", "Language / Statement",
         "Baseline & Scoring"]

# leads whose per-segment work is executed by segments.aggregate jobs
SEGMENT_LEADS = ["Eye Analytics", "Mouth Analytics", "Lip Reading / AV Sync",
                 "Voice Analytics", "Vitals", "Expression / FACS",
                 "Head & Body", "Language / Statement"]


def dynamic_concurrency(cpu_count=None, free_gb=None, segments=2) -> int:
    """Size the crew from measured resources: roughly one face worker per
    ~0.5 GB of free RAM, bounded by CPUs — measured, never a fixed cap.
    With at least 2 CPUs, ~1 GB free and 2+ segments, the crew is at
    least 2 so duplicate workers genuinely overlap (audit #4: v1.0.0
    sized itself down to a single sequential worker on a 4-CPU box)."""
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
    by_ram = max(1, int(free_gb / 0.5))
    n = max(1, min(cpus, by_ram))
    if segments >= 2 and cpus >= 2 and free_gb >= 1.0:
        n = max(n, 2)
    return n


def max_overlap(jobs) -> int:
    """Maximum number of job intervals [started, ended] overlapping at
    any instant — the concurrency proof number."""
    events = []
    for j in jobs:
        if j.get("started") is None or j.get("ended") is None:
            continue
        events.append((j["started"], 1))
        events.append((j["ended"], -1))
    events.sort(key=lambda e: (e[0], -e[1]))
    cur = best = 0
    for _t, d in events:
        cur += d
        best = max(best, cur)
    return best


class RecordsKeeper:
    def __init__(self):
        self.records, self._seen = [], set()
        self._lock = threading.Lock()

    def log(self, lead, segment, status, detail="", pid=None,
            started=None, ended=None):
        key = (lead, segment, status, detail)
        with self._lock:
            if key in self._seen:
                return None
            self._seen.add(key)
            rec = {"lead": lead, "segment": segment, "status": status,
                   "detail": detail, "pid": pid,
                   "started": started, "ended": ended}
            self.records.append(rec)
            return rec

    def gaps(self, expected_segments):
        done = {r["segment"] for r in self.records
                if r["lead"] == "Face Capture" and r["status"] == "done"}
        return [i for i in range(expected_segments) if i not in done]


# ---------------------------------------------------------------------------
# Process-pool jobs (module level so they pickle under spawn/fork)
# ---------------------------------------------------------------------------
_FACE_ENGINE = None


def _face_init():
    global _FACE_ENGINE
    from . import face_engine
    _FACE_ENGINE = face_engine.FaceEngine()


def _face_job(args):
    path, idx, t0, t1, sample_fps = args
    started = time.time()
    samples = pipeline.extract_samples(path, t0, t1, sample_fps,
                                       engine=_FACE_ENGINE)
    return {"index": idx, "pid": os.getpid(), "started": started,
            "ended": time.time(),
            "dicts": [pipeline._sample_to_dict(s) for s in samples]}


def _agg_job(args):
    (idx, t0, t1, sample_dicts, audio_res, sample_fps, ear_thr,
     vitals_override, text) = args
    started = time.time()
    from . import segments as segmod
    samples = [pipeline._sample_from_dict(d) for d in sample_dicts]
    seg = segmod.aggregate(idx, t0, t1, samples, audio_res, text,
                           sample_fps, ear_threshold=ear_thr,
                           vitals_override=vitals_override)
    return {"index": idx, "pid": os.getpid(), "started": started,
            "ended": time.time(), "segment": seg}


def _terminate_pool(pool):
    """Hard-stop a ProcessPoolExecutor: terminate its worker processes.
    Used by Emergency Stop so in-flight jobs die in seconds, not when
    they happen to finish (audit #5: thread still alive 120 s after
    stop in v1.0.0)."""
    try:
        procs = getattr(pool, "_processes", None) or {}
        for p in list(procs.values()):
            try:
                p.terminate()
            except Exception:
                pass
    except Exception:
        pass


class SwarmCoordinator:
    def __init__(self, on_event=None, cache_dir=None):
        self.on_event = on_event or (lambda kind, **kw: None)
        self.cache_dir = cache_dir
        self.frame_callback = None    # kept for API compatibility
        self.stop_event = threading.Event()
        self.keeper = RecordsKeeper()
        self.workers_active = {}
        self._lock = threading.Lock()
        self._pools = []
        self.jobs = []                # completed job intervals (proof)

    # -- control ------------------------------------------------------------
    def emergency_stop(self):
        self.stop_event.set()
        for pool in list(self._pools):
            _terminate_pool(pool)

    def _event(self, kind, **kw):
        self.on_event(kind, **kw)

    def _log(self, lead, segment, status, detail="", pid=None,
             started=None, ended=None):
        rec = self.keeper.log(lead, segment, status, detail, pid=pid,
                              started=started, ended=ended)
        if rec is not None:
            self._event("record", record=rec)
        return rec

    # -- audio stage (whole-file leads, concurrent with face stage) --------
    def _audio_stage(self, path, info, settings, tmp):
        started = time.time()
        audio_res = audio_engine.AudioResult(available=False)
        transcript = transcript_engine.TranscriptResult(available=False, segments=[])
        wav = os.path.join(tmp, "audio.wav")
        if info.has_audio and audio_engine.extract_wav(path, wav):
            self._log("Voice Analytics", -1, "done", "audio extracted",
                      pid=os.getpid(), started=started, ended=time.time())
            audio_res = audio_engine.analyze_wav(wav)
            t_started = time.time()
            transcript = transcript_engine.transcribe(wav, settings.whisper_model,
                                                      info.duration)
            if transcript.available:
                words = sum(len(s.text.split()) for s in transcript.segments)
                audio_res = audio_engine.analyze_wav(wav, words=words)
                self._log("Language / Statement", -1, "done",
                          f"{words} words transcribed",
                          pid=os.getpid(), started=t_started, ended=time.time())
            else:
                self._log("Language / Statement", -1, "skipped",
                          transcript.note or "no transcript engine",
                          pid=os.getpid(), started=t_started, ended=time.time())
        else:
            self._log("Voice Analytics", -1, "skipped", "no audio track",
                      pid=os.getpid(), started=started, ended=time.time())
        return audio_res, transcript, wav

    # -- the whole job --------------------------------------------------------
    def run(self, path, priority_time=None, baseline_marked=None):
        info = video_engine.probe(path)
        if info is None:
            raise RuntimeError("No video stream found in that file.")
        settings = auto_settings(info.duration)
        segs = video_engine.make_segments(info.duration, settings.segment_seconds)
        if priority_time is not None:
            segs = sorted(segs, key=lambda s: (abs((s[1] + s[2]) / 2 - priority_time), s[0]))
        n_workers = dynamic_concurrency(segments=len(segs))
        self._event("plan", leads=LEADS, workers=n_workers,
                    segments=len(segs), settings=settings.describe())
        import tempfile
        from .history import data_dir
        tmp = tempfile.mkdtemp(prefix="bas-swarm-",
                               dir=os.path.join(data_dir(), "cache"))
        # Voice + Language leads start NOW, concurrent with face capture.
        audio_pool = ThreadPoolExecutor(max_workers=1)
        audio_fut = audio_pool.submit(self._audio_stage, path, info, settings, tmp)

        # ---- Face Capture stage: duplicate workers, separate processes ----
        by_index = {}
        done = 0
        total = len(segs)
        pending = []
        for (idx, t0, t1) in segs:
            cache_file = None
            if self.cache_dir:
                cache_file = os.path.join(self.cache_dir, f"seg_{idx}.pkl")
                if os.path.exists(cache_file):
                    with open(cache_file, "rb") as f:
                        dicts = pickle.load(f)
                    by_index[idx] = [pipeline._sample_from_dict(d) for d in dicts]
                    self._log("Face Capture", idx, "done", "resumed from cache",
                              pid=os.getpid())
                    done += 1
                    self._event("progress", fraction=done / max(1, total),
                                done=done, total=total)
                    continue
            pending.append((idx, t0, t1, cache_file))
        if pending and not self.stop_event.is_set():
            pool = ProcessPoolExecutor(max_workers=n_workers,
                                       mp_context=_MP_CTX,
                                       initializer=_face_init)
            self._pools.append(pool)
            futs = {}
            for (idx, t0, t1, cache_file) in pending:
                fut = pool.submit(_face_job, (path, idx, t0, t1,
                                              settings.sample_fps))
                futs[fut] = (idx, cache_file)
            try:
                # Poll with a short timeout instead of as_completed:
                # after Emergency Stop terminates the workers, a blocked
                # as_completed can take many seconds to notice the broken
                # pool — the poll loop abandons ship within ~0.5 s.
                pending_futs = set(futs)
                while pending_futs:
                    if self.stop_event.is_set():
                        break
                    done_futs, _ = wait(pending_futs, timeout=0.5,
                                        return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        pending_futs.discard(fut)
                        if self.stop_event.is_set():
                            break
                        idx, cache_file = futs[fut]
                        try:
                            out = fut.result()
                        except Exception as exc:  # failure isolation, retry once
                            if self.stop_event.is_set():
                                # Workers were terminated BY the stop —
                                # retrying locally would re-run the whole
                                # segment in this thread and hold shutdown
                                # hostage for tens of seconds (audit #2:
                                # this exact path kept the app alive after
                                # close and aborted the QThread).
                                by_index[idx] = []
                                done += 1
                                continue
                            self._log("Face Capture", idx, "retry",
                                      f"{type(exc).__name__}")
                            try:
                                out = _face_job_local(path, idx, segs, settings)
                            except Exception as exc2:
                                self._log("Face Capture", idx, "failed", str(exc2))
                                by_index[idx] = []
                                done += 1
                                continue
                        dicts = out["dicts"]
                        if cache_file:
                            with open(cache_file, "wb") as f:
                                pickle.dump(dicts, f)
                        by_index[idx] = [pipeline._sample_from_dict(d) for d in dicts]
                        self.jobs.append(out)
                        self._log("Face Capture", idx, "done",
                                  f"{len(dicts)} frames", pid=out["pid"],
                                  started=out["started"], ended=out["ended"])
                        self._event("worker", worker=out["pid"], lead="Face Capture",
                                    segment=idx, state="done")
                        done += 1
                        self._event("progress", fraction=done / max(1, total),
                                    done=done, total=total)
            finally:
                if self.stop_event.is_set():
                    _terminate_pool(pool)
                    pool.shutdown(wait=False, cancel_futures=True)
                else:
                    pool.shutdown(wait=True)
                self._pools.remove(pool)
        for (idx, _t0, _t1) in segs:
            if idx not in by_index:
                by_index[idx] = []
                self._log("Face Capture", idx, "skipped",
                          "stopped" if self.stop_event.is_set() else "no data")
        # deterministic merge in timeline order
        samples = []
        for idx in sorted(by_index):
            samples.extend(sorted(by_index[idx], key=lambda s: s.t))
        samples.sort(key=lambda s: s.t)
        gaps = self.keeper.gaps(total)
        if gaps:
            self._log("Records Keeper", -1, "gap",
                      f"segments without face data: {gaps}")

        # If Emergency Stop fired, do not block on a long transcription:
        # take whatever the audio stage has finished with, else defaults.
        while not audio_fut.done():
            if self.stop_event.wait(0.2):
                break
        if audio_fut.done():
            audio_res, transcript, wav = audio_fut.result()
        else:
            audio_res = audio_engine.AudioResult(available=False)
            transcript = transcript_engine.TranscriptResult(
                available=False, segments=[])
            wav = os.path.join(tmp, "audio.wav")
            self._log("Voice Analytics", -1, "skipped", "stopped")
        audio_pool.shutdown(wait=False)

        # ---- Segment analysis stage: every lead works every segment -------
        from . import segments as segmod
        ear_thr = segmod.adaptive_ear_threshold(samples)
        vwins = pipeline.vitals_windows(samples, settings.sample_fps,
                                        audio_res, info.duration)
        sample_dicts = [pipeline._sample_to_dict(s) for s in samples]
        seg_records = {}
        precomputed = None
        if not self.stop_event.is_set() and samples:
            pool = ProcessPoolExecutor(max_workers=n_workers,
                                       mp_context=_MP_CTX)
            self._pools.append(pool)
            futs = {}
            for (idx, t0, t1) in video_engine.make_segments(info.duration,
                                                            settings.segment_seconds):
                args = (idx, t0, t1, sample_dicts, audio_res,
                        settings.sample_fps, ear_thr,
                        pipeline._vitals_for_segment(vwins, t0, t1),
                        pipeline._text_for_segment(transcript, t0, t1))
                futs[pool.submit(_agg_job, args)] = idx
            got = {}
            try:
                pending_futs = set(futs)
                while pending_futs:
                    if self.stop_event.is_set():
                        break
                    done_futs, _ = wait(pending_futs, timeout=0.5,
                                        return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        pending_futs.discard(fut)
                        try:
                            out = fut.result()
                        except Exception:
                            continue
                        got[out["index"]] = out["segment"]
                        self.jobs.append(out)
                        for lead in SEGMENT_LEADS:
                            self._log(lead, out["index"], "done",
                                      "segment measurements", pid=out["pid"],
                                      started=out["started"], ended=out["ended"])
                if len(got) == len(futs):
                    precomputed = [got[i] for i in sorted(got)]
            finally:
                if self.stop_event.is_set():
                    _terminate_pool(pool)
                    pool.shutdown(wait=False, cancel_futures=True)
                else:
                    pool.shutdown(wait=True)
                self._pools.remove(pool)
        # AV Sync (SyncNet when available, else global envelope) — same
        # deterministic measurement the sequential path makes. Skipped
        # after an Emergency Stop: the stop must return in seconds, and
        # a partial result does not need a sync measurement (audit #5).
        avsync = None
        if self.stop_event.is_set():
            self._log("Lip Reading / AV Sync", -1, "skipped", "stopped",
                      pid=os.getpid())
        if not self.stop_event.is_set():
            try:
                from . import avsync_engine
                avsync = avsync_engine.measure(path, wav if info.has_audio else None,
                                               samples, audio_res, info.duration)
            except Exception:
                avsync = None
        result = pipeline.build_result(path, info, settings, samples,
                                       audio_res, transcript,
                                       baseline_marked=baseline_marked,
                                       records=self.keeper.records,
                                       precomputed_segs=precomputed,
                                       avsync=avsync)
        self._log("Baseline & Scoring", -1, "done",
                  "baseline + scoring complete", pid=os.getpid())
        result["records"] = self.keeper.records
        result["swarm"] = {"workers": n_workers, "leads": LEADS,
                           "stopped": bool(self.stop_event.is_set()),
                           "max_overlap": max_overlap(self.jobs),
                           "jobs": [{"pid": j["pid"], "segment": j["index"],
                                     "started": j["started"], "ended": j["ended"]}
                                    for j in self.jobs]}
        self._event("finished", result=result)
        return result


def _face_job_local(path, idx, segs, settings):
    """Retry-once fallback executed in the coordinator process."""
    seg = [s for s in segs if s[0] == idx][0]
    started = time.time()
    samples = pipeline.extract_samples(path, seg[1], seg[2], settings.sample_fps)
    return {"index": idx, "pid": os.getpid(), "started": started,
            "ended": time.time(),
            "dicts": [pipeline._sample_to_dict(s) for s in samples]}
