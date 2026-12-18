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
