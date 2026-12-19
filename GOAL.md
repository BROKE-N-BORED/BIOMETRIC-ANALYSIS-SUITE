# Biometric Analysis Suite — GOAL

## What it is
A native Linux (PySide6, NOT a web app) desktop suite that runs a full local
biometric analysis on any video the user supplies — by file upload
(mp4/mov/mkv/avi/webm, file picker + drag-and-drop) or by URL (direct video
links, and video-site links via yt-dlp, downloaded locally first with a
progress display). Dark glass / vision-blur UI: video preview with live
face-mesh overlay on the left, analysis panels on the right (Scanning %,
Consistency %, Face Mesh, Dual Iris Vector with gaze path, Biometric Signals),
transcript / claim timeline along the bottom, and a "VERDICT LOCKED" result
panel when a run completes.

## Analysis engines (all local, $0, offline after install, light enough for an 8 GB Linux Mint PC)
1. Face mesh — MediaPipe Face Mesh (468 points, iris refinement) when
   installed; OpenCV face/eye detection fallback when it is not.
2. Iris / pupil — iris diameter ratio over time, pupil-dilation change vs the
   run's own baseline, gaze vector + gaze-path plot.
3. Head pose — pitch / yaw / roll over time (solvePnP on mesh landmarks;
   geometric proxy on the fallback path).
4. Blink rate + eye-aspect ratio, brow and mouth movement (micro-movement proxies).
5. Voice — audio extracted with ffmpeg; pitch mean/variance, jitter/shimmer
   proxies (autocorrelation pitch track, pure NumPy; librosa used if present),
   speech rate, pause pattern. Acoustic measurements only — stress is
   NOT scored from voice (voice-stress analysis measured at chance in
   controlled studies; see the research rules below).
6. Transcript — faster-whisper (tiny/base auto-picked for 8 GB) when
   installed; a clear fallback message in the report when it is not.
   Per-segment (sentence / time-window) consistency + baseline-deviation
   scores (deviation from this person's own baseline — never a lie score).

## Scoring
Per-signal scores plus overall Consistency %, Deception-signal %, and
Calm/baseline %. The exported report labels these honestly, in one small line,
as biometric indicators — not legal proof of lying. No disclaimer walls in
the main UI.

## Outputs
- Full report export: HTML (charts, timeline, key-frame screenshots) + JSON.
- Annotated video export: face-mesh overlay burned in.
- History / library panel: past analyses listed, reopenable.

## Experience rules
- Live scanning: progress %, panels animate/update as frames process.
- Settings auto-set dynamically (CPU count, model size, sampling rate from
  video length). No configuration needed for the first run. Controls the work
  requires stay visible.
- Adaptive frame sampling so long videos do not exhaust 8 GB RAM.

## Packaging (standing rules, non-negotiable)
- Double-click installer: `Install.desktop` + `install.sh` (run with bash,
  never sh). Creates a venv, installs dependencies, creates desktop icon +
  menu entry, and verifies the import + GUI start before reporting success.
  The user never uses a terminal.
- GUI launcher `.desktop` resolves its own folder safely (python3 -c pattern
  with %k as a separate argv token; no nested escaped quotes in Exec).
- Release zip built with correct exec bits (0o100755 for .sh and .desktop,
  0o100644 for plain files, regular-file type bits included); stored modes
  verified (external_attr >> 16) and the zip test-extracted before delivery.
- No GitHub push / no Release in this build. Local zip only; shipping is the
  user's later decision.

## Expanded scope (follow-up orders, 2026-12-18)

### Accuracy is the hard requirement
- Accuracy = accurate MEASUREMENT, honestly reported. Every score is
  relative to a per-person BASELINE built from the first calm/neutral portion
  of the video (or a user-marked known-truth segment) — never fixed universal
  thresholds.
- Every score carries a confidence/quality indicator (face-tracking quality,
  lighting, resolution, audio quality). Segments with poor tracking quality
  are marked low-confidence, never scored as deception.
- No fake precision: a signal that cannot be measured in a segment is
  reported "not measurable" for that segment/signal — numbers are never invented.
- Scoring weights live in one pluggable module (`scoring.py` +
  `weights.json`-style config) so deep-research findings on accurate methods
  can be applied without a rewrite. First-pass weights are provisional until
  the research report lands; applying it is a second pass + eval re-run.
- Validation eval: pipeline run on at least two contrasting clips
  (calm/truthful-style vs stressed) must show the measurements actually
  differ in the recorded data, not just in the UI.

### Lip-reading engine (full engine)
- Lip landmark tracking: lip aperture, mouth-opening dynamics, lip movement
  per segment.
- Visual speech: viseme classification from lip-landmark sequences +
  audio-visual sync. A heavy AV-HuBERT / Auto-AVSR model is an OPTIONAL
  download only — a lip transcript is never faked; without the heavy model
  the engine reports visemes + sync, not words.
- Audio-visual sync check per segment: mouth-opening envelope correlated
  against the audio envelope; segments where lips and audio do not match
  are flagged with sync offset (ms) + confidence.
- Where a lip-read transcript and an audio transcript both exist, word-level
  mismatches are flagged in the timeline.

### Full-suite expansion engines
- MOUTH panel: jaw movement, lip press/tighten, mouth asymmetry, smile
  (AU-proxy) activity, mouth-open ratio over time.
- rPPG heart rate: POS/CHROM method on facial skin colour (NumPy), quality
  gated — bpm over time only when signal quality is adequate, else
  "not measurable".
- Respiration: estimate from face/head/shoulder subtle movement where
  measurable, same quality gating.
- FACS-style Action Unit proxies: MediaPipe 52 blendshapes mapped to AUs
  (brow raise/lower, cheek raise, lip-corner pull, …), charted per segment;
  landmark-geometric AU proxies on the fallback path.
- Linguistic / statement panel (from transcript): hedging words, pronoun
  shifts, negation, tense shifts, disfluencies (uh/um + audio pauses),
  per segment.
- BODY panel: head pose plus gesture / upper-body movement energy where a
  body is in frame (MediaPipe Pose if cheap, else frame-difference motion
  in the body region), quality-gated.

All engines modular, quality-gated, baseline-relative, and sized for 8 GB
(adaptive sampling; engines run sequentially, not all in memory at once).

## Swarm architecture + organized tabs (design update, 2026-12-18)
The video is "swarmed" live, the way the reference video shows, with
organized tabs for every analytics domain.

- One main Coordinator for the whole analysis job. One Lead per analytics
  domain: Face Capture, Eye Analytics, Mouth Analytics, Lip Reading / AV
  Sync, Voice Analytics, Vitals (rPPG + respiration), Expression / FACS,
  Head & Body, Language / Statement, Baseline & Scoring.
- Every lead has a core crew that does the REAL analysis work. Duplicates
  scale dynamically: the video is split into time segments and duplicate
  workers process different segments of the same domain in parallel.
  Concurrency is sized from measured CPU/RAM on the target 8 GB PC — no
  fixed worker count or cap.
- Each worker has its own queue, segment, and result record. Results merge
  deterministically in timeline order; the swarm result must match a
  sequential run (proven in evals on the test clip).
- Failure isolation per worker, retry once, cancel-all, resume. Emergency
  Stop blocks new segment work without corrupting finished work.
- Records Keeper: logs wins / failures / skips per lead, dedupes, flags
  gaps — shown in the Swarm tab. No fake activity, ever.
- LIVE: while analysis runs, the preview scans in real time, the face mesh
  updates live, scanning % advances from REAL completed segments, and each
  lead's tab populates as its real results land. The Swarm tab shows every
  active lead/worker, its role, and which segment it is on. The user can
  browse tabs while work runs.

### Tabs (main UI structure)
Overview / Verdict · Face Capture · Eyes · Mouth · Lip Reading · Voice ·
Vitals · Expression (FACS) · Head & Body · Language · AV Sync ·
Transcript / Timeline · Swarm (live) · Report / Export · History

- Every analytics tab has the same layout: live chart(s) for that signal
  over time, per-segment table, domain summary score, quality/confidence
  indicator, and the raw measurements behind the score. Clicking a segment
  in any tab seeks the video preview to that moment.
- Overview is the video + scanning/verdict screen (preview left, key panels
  right, overall %, verdict at the end). Overview never duplicates every chart.
- Swarm tab stays simple: coordinator → leads → workers, clear labels,
  no mystery icons.

## Research applied (2026-12-18 accuracy report — where each rule lives)
Source: `~/workspace/research_notes/biometric-video-analysis-accuracy-resear-20261218-1600/report.md`
- Measurement tool, not a lie detector: composite = "baseline deviation"
  (within-person z-scores) with CI + confidence grade (`scoring.py`,
  `report.py`); no lie/truth verdict anywhere.
- Face: MediaPipe Face Landmarker primary (478 landmarks, 52 blendshapes,
  pose matrix, model in `assets/`); unreliable blendshapes (cheekPuff, jaw
  direction, dimple, tongueOut) excluded — geometry instead
  (`face_engine.UNRELIABLE_BLENDSHAPES`). Legacy FaceMesh + OpenCV are
  cascade stages for faces the primary misses; crop/upscale recovery for
  small faces. No InsightFace models shipped (licence).
- Eyes: per-person adaptive EAR threshold (median open EAR × 0.70) +
  PERCLOS (`segments.adaptive_ear_threshold`); pupil = ratio only, gated
  by face ≥200 px, stable luminance, near-frontal pose, else suppressed;
  gaze coarse only (±3–5°), fixation-LIKE dwell via I-DT — no saccades.
- Mouth/Lip: movement metrics solid; viseme layer default (~14 visemes);
  heavy VSR = optional download hook only, never a faked transcript;
  AV sync = envelope correlation (SyncNet-style), flags need a sustained
  segment-level offset; LSE-style confidence from correlation.
- FACS: MOVEMENT labels only, AU F1 ~0.49–0.62 noted in report; no emotion
  labels; no micro-expression detector (impossible at 30 fps).
- Vitals: POS rPPG over 24 s windows, hard spectral quality gate, bpm only
  when the gate passes; NO HRV score; respiration only in non-speaking
  windows with torso visible; no skin-flushing score.
- Voice: pitch (autocorrelation + optional Praat/Parselmouth HNR/jitter/
  shimmer), pitch SD also in semitones, timing (rate/pauses) as the robust
  layer; clinical jitter/shimmer thresholds NOT used as pass/fail; NO
  voice-stress (VSA/LVA) score — pseudoscience, excluded by design.
- Language: LIWC-style counts only (hedges, pronouns, negation, tense,
  disfluency, detail density, verifiable details), never scored; NO SCAN.
- Scoring exclusions (DePaulo/Luke): gaze aversion (d≈0.03) and pupil are
  measured/charted but excluded from the composite; AV mismatch reported
  separately as an edit/dub indicator. Baseline adequacy: <60 s of
  comparable content is flagged in UI + report.
- Stack: staged pipeline, one heavy model at a time, features cached per
  segment on disk, adaptive sampling — sized for 8 GB.

## Proof required (evals)
- Unit tests: scoring, audio analysis, URL handling, report reconciliation.
- One full end-to-end analysis on a real test video producing an HTML + JSON
  report whose numbers reconcile (segment averages vs overall).
- GUI run under Xvfb + xcb (project Qt env), screenshot of the main window
  during/after analysis, inspected visually.
- Examples-are-not-content gate: the product tree is grepped for private /
  example terms from the request conversation; any hit is a defect.
  The test video is a test input only — never shipped in the product or zip.
- Performance note: runtime + peak memory on a short clip; adaptive sampling
  documented.

## Architecture (BNB Build Standard)
- One coordinator: `biometric_suite/app.py` (GUI + run orchestration).
- Leads, one per real process: `face_engine.py`, `audio_engine.py`,
  `transcript_engine.py`, `scoring.py`, `report.py`, `downloader.py`,
  `video_engine.py` (sampling + annotated export), `history.py`,
  `settings_auto.py`.
- Deterministic code first; every engine degrades gracefully and says so in
  the report when an optional engine is unavailable.
