# Evals — results on record (2026-12-18, sandbox VM, 4 cores / 8 GB)

## Unit tests — 10/10 passed (`tests/test_units.py`)
Scoring reconciliation (overall == mean of scored segments), low-confidence
exclusion, not-measurable stays None, URL handling, visemes, AV-sync shift
detection (synthetic 240 ms shift recovered within tolerance), linguistic
counts incl. verifiable details, synthetic-tone audio (pitch recovered),
content-based format acceptance (.mkv/.avi/.webm all accepted — no
whitelist), measured-not-fixed swarm concurrency.

## Full run — uploaded test clip (20.8 s, 576×1024, test input only)
- Engine cascade: Face Landmarker / FaceMesh found the small face inside
  the screen recording via crop+upscale recovery; EAR ≈ 0.25–0.29,
  blink 0–30/min per segment, gaze + iris ratio measured.
- Overall: Consistency 88.3% ± 2.7 (95% CI), baseline deviation 11.7%,
  calm/baseline 100.0%, grade medium — 4/6 segments scored; the last two
  segments (face gone / outro) were marked low-confidence and EXCLUDED,
  not scored.
- Voice: pitch mean 152.1 Hz, SD 72.5 Hz (6.07 semitones), 8 pauses,
  HNR 10.4 dB (Parselmouth), jitter 0.157 / shimmer 0.330 (proxies).
- Transcript: faster-whisper tiny, 98 words, real speech text recovered.
- rPPG heart rate: NOT measurable on this clip (quality gate correctly
  refused — small face, compression). No number invented.
- Runtime: ~55–85 s end-to-end for the 20.8 s clip on this VM
  (~3–4× real-time; the crop-recovery cascade on hard frames is the cost).

## Swarm vs sequential parity — PASS
Identical overall (88.3 / 11.7 / ±2.7) and identical per-segment
consistencies (87.9, 87.9, 92.6, 84.9, excluded, excluded). 4 workers
sized from measured CPU/RAM; 10 leads; Records Keeper logged 8 records.

## Contrasting clips — measurements differ in the data
Generated calm (still face, steady 130 Hz tone) vs stressed (jittering
crop, brightness flicker, 190 Hz tone), 16 s each:
- Head movement: 0.82 vs 133.66 (≈160×)
- Voice pitch mean: 130.9 Hz vs 190.5 Hz
- Calm consistency 91.7% vs stressed 93.4% (deviation is baseline-relative;
  the raw measurements are what differ, as designed)

## Exports
HTML report 84.8 KB (SVG charts, key frames, methods), JSON 37.4 KB,
annotated video 1.58 MB — all produced from the test run.

## GUI visual proof
Xvfb + xcb run: video loaded and playing (0:15/0:20), swarm completed,
Overview shows Consistency 88.3% ± 2.7 and the ANALYSIS LOCKED panel;
all 15 tabs present. Screenshot: `eval-evidence/gui-after-analysis.png`
(kept out of the release zip).

## Packaging
Zip: 31 files, 3.4 MB; stored modes verified (0o100755 for .sh/.desktop,
0o100644 else); `unzip` extraction preserves +x; test-extract passed.
Full extracted-copy install run: see install log on file.

## Not yet proven (needs Joshua's real PC)
- Double-click install + launch on the Mint PC itself.
- Playback smoothness / live mesh frame rate on his hardware.
- Whisper model download on first run there (needs internet once).

---

# v1.1.0 — fix run against the v1.0.0 user audit (2026-12-18/19)

Every defect from `biometric-suite-audit/USER-AUDIT.md` was re-tested
with the audit's own ground-truth programme. Numbers below are measured
on this VM (shared, 1.5 CPU quota — timings are pessimistic vs a real
PC). Two pre-existing unit tests were updated where the audit-mandated
fix changed the behaviour they encoded (baseline leave-one-out, #18).

## Blocker #1 — AV Sync rebuilt (SyncNet) — GATE PASS
Ground truth: the audit's own shifted files were defective (their
-itsoffset remux did not shift decoded audio — verified by envelope
cross-correlation), so ground truth was rebuilt with ffmpeg
adelay/atrim and verified the same way (+300 ms / -500 ms).
Method: SyncNet (Chung & Zisserman, vendored MIT code + weights in
assets/) over a face track built from our own landmarks (crop_scale
0.40, 224x224 @25 fps); sign calibrated: audio_lag_ms =
-offset_frames * 40. A result is claimed only at confidence >= 0.5;
otherwise "not measurable" — never a MISMATCH built on noise.
Through the production pipeline (analyze_sequential):
- unshifted: measured +80 ms, match (no MISMATCH) — truth 0
- +300 ms copy: measured +360 ms, MISMATCH — error 60 ms (gate ±100)
- -500 ms copy: measured -440 ms, MISMATCH — error 60 ms (gate ±100)
Swarm path produces the identical measurement (+80 ms, conf 2.177).

## Blocker #2 — close-while-running — GATE PASS
Root causes found by stack dump: (1) after Emergency Stop terminated
pool workers, the coordinator retried the failed segments LOCALLY,
holding shutdown for tens of seconds; (2) a blocked as_completed took
seconds to notice a terminated pool. Fixes: poll-loop with 0.5 s
timeout + stop checks before any local retry; local retry skipped when
stopped; AV Sync skipped after a stop; live tracker waited on close;
all exports atomic (temp file + os.replace).
Proof: GUI close mid-run x3 — clean exit code 0, ~7 s each, no QThread
abort, no corrupt export. Emergency Stop: run() returned 0.1 s after
stop (was 20.7 s; v1.0.0 audit: still running at 120 s), 0 worker
processes alive.

## Major #3 — URL intake verifies content
ffprobe content verification on both routes; an HTML page is rejected
with one plain sentence ("That link didn't give a video file — it
returned a web page instead…"); unreachable/bad links get one plain
sentence; no yt-dlp/SSL dumps. Proven against a local server: good
direct video URL downloads + verifies; HTML page rejected; dead host
rejected plainly. Regression test included.

## Major #4 — real swarm — GATE PASS
ProcessPool workers (spawn), sized from measured CPU/RAM (observed 2–4
workers as machine load changed), PID + start/end on every job.
Final proof run (face.mp4): 12 jobs, 4 distinct worker PIDs,
max_overlap 2 (4 in an earlier run), all 10 leads appear in records,
57 record events delivered LIVE during the run. Parity: swarm result
== sequential result EXACTLY (overall + per-segment + words + AV sync).
A parity break found mid-run (swarm 78.0 vs sequential 78.6) was
traced to reused worker engines carrying per-sequence state
(_prev_gray/_good_crop) across segments; FaceEngine.reset_sequence()
at segment start restored exact parity, and sequential-vs-sequential
was verified bit-identical (78.6 twice).

## Major #6 — live playback
Tracker moved to a QThread (LiveTracker) with frame dropping; the
player never waits on it. Playhead per-tick advance capped (no
teleports). Face-lost state clears mesh/iris/gaze readouts to
"not measurable" (visible in the GUI proof screenshot: the clip's
end-card frame shows all readouts cleared). Playback-speed ratio on
Joshua's PC still needs his eyes (headless VM cannot prove 1.0x).

## Major #7 — speed
Fast paths: uniform-frame skip in the face engine; silent-audio skip
for transcription (new). Measured on this VM:
- 10 s black clip: 20.3 s end-to-end, scores nothing (first contended
  run: 47.1 s; the gate figure is the standalone 20.3 s)
- 20.8 s speech clip, sequential: ~240-260 s (SyncNet adds ~160 s of
  real measurement the v1.0.0 number did not include)
- 20.8 s speech clip, swarm: 150.9 s (4 workers)
- 375 s long clip, swarm: 829.0 s — 94 segments, 66 scored,
  84.3% ± 1.2 (v1.0.0 sequential: 1,216.5 s, 86.1% ± 1.1; the score
  difference is the #18 baseline leave-one-out change, by design)

## Major #8 — plain errors: covered under #3.

## Major #9 — installer numpy pin — GATE PASS
Fresh install from Biometric-Analysis-Suite-v1.1.0.zip in a clean
home: SUCCESS, "imports OK", desktop + menu launchers created, and
ZERO "ERROR" lines in the full install log (numpy stayed 1.26.4;
opencv resolved to 4.11.0.86 for both headless and contrib). The
installer's own GUI-start check was skipped (no DISPLAY in that
shell); the GUI was verified separately (below). Note: the optional
pack now pulls full CUDA torch wheels (~2.5 GB) from PyPI — it works,
but a CPU-wheel index would cut that to ~190 MB; recommended follow-up.

## Major #10 — transcript covers the full clip
Chunked transcription (15 s chunks, merged). On the 20.8 s clip:
38 words, coverage_end 20.8 s = the full clip, in every run (the
audit's own count was also 38; the v1.0.0 builder's "98 words" was
not reproducible). TTS ground-truth sentence (25 words): transcript
23 words, 3 word errors ≈ 88% word accuracy — same as the audit
measured for v1.0.0; honest tiny-model performance, unchanged.

## Major #11 / minors — text, history, tables, charts, faces, zip
- "voice-stress score" claim removed from GOAL.md; shipped text only
  ever states the negation (no such score exists).
- History reopen no longer duplicates (dedupe by result path) + test.
- Literal "None" cells render as "not measurable"; charts draw scale
  (min/max + duration) labels.
- Two-face clips: mesh count plus a full-frame cascade count for
  small faces — the audit's side-by-side clip now reports 2 faces;
  UI labels that the largest (primary) face is the tracked one.
- Container drift (audit #18): identical content as .mp4 vs .mkv
  measured 78.6 vs 79.2 — 0.6 points (v1.0.0 audit saw up to 2.7).
  Residual cause is decoder frame landing on seeks; bound documented.
- Baseline-move: marking baseline at 12.0–20.8 s instead of the first
  portion moves the same clip's score 78.6 -> 67.1 (baseline works).
- Honesty suite: no-face clip scores 0 segments (consistency null),
  low-light scores 0, black scores 0, rPPG heart rate withheld on the
  talking-head clip (null, as in v1.0.0). One false-positive face
  count (1) on the no-face clip from the cascade — it scores nothing.
- Cache versioned by app version: samples cached by older builds are
  never silently reused (they lack face boxes AV Sync needs).
- Release zip: 31 files — app + installer + README + assets ONLY
  (no GOAL.md / EVALS.md / tests / build_zip.py). Leak gate on the
  shipped zip: zero hits for Lazar / TikTok / disclosurecult /
  Area 51 / Element 115 / Joshua / Kai / Zion; "voice-stress score"
  appears only inside negations.

## Tests
- tests/test_units.py: 10/10 (2 updated for the #18 behaviour change)
- tests/test_regressions.py: 8/8 — one regression test per fixed
  defect class (pitch 440/220, HTML rejection + plain error, history
  dedupe, atomic export, baseline self-score, envelope honesty,
  black-frame fast path, zip contents)

## GUI visual proof (v1.1.0, Xvfb + xcb, working tree)
Screenshot 1: analysis complete — "Consistency with own baseline:
78.6% ± 8.9, grade medium", ANALYSIS LOCKED panel, all 15 tabs,
end-card frame readouts correctly "not measurable". (That run reused
segment samples cached before the cache-versioning fix, hence the
wider CI; headless sequential and swarm runs of the same clip both
reproduce 78.6% ± 7.2 exactly, and the GUI runs the same pipeline.)
Screenshot 2 (after cache versioning): live run in progress — segment
progress 6/6 with elapsed/ETA, swarm status line, tabs filling.
The installer's GUI-start check on a truly clean home and 1.0x
playback on real hardware still need Joshua's PC.

## Package
Biometric-Analysis-Suite-v1.1.0.zip — 31 files, 54.1 MB (SyncNet
weights included), modes verified (0o100755 .sh/.desktop, 0o100644
else), test-extract passed. SHA-256 in the .sha256 sidecar.
NOT pushed to GitHub; no Release created (parent ships after review).
