# Biometric Analysis Suite

Version 1.1.1

A native Linux desktop app that runs a full local biometric analysis on
any video — any size, any length, any format ffmpeg can decode. Open a
file (picker or drag-and-drop) or paste any URL (video sites and direct
file links, via yt-dlp with a direct-download fallback). No caps.

## Use it
1. Double-click **Install.desktop** once (installs everything, creates
   the desktop icon, verifies the app starts).
2. Double-click **Biometric Analysis Suite** on the desktop / menu.
3. Open a video — it starts playing immediately with live face-mesh and
   readouts. Press **Analyze (Swarm)** for the full scored run.

## What it measures
Face mesh (478 landmarks + blendshapes), eye analytics (adaptive blink /
EAR, PERCLOS, coarse gaze, gated pupil/iris ratio), mouth + viseme lip
layer, audio-visual sync (edit/dub check), voice acoustics (pitch,
jitter/shimmer proxies, timing — measurements only), rPPG heart rate and
respiration (quality-gated), FACS action-unit movement proxies, head/body
movement, and LIWC-style language counts.

All scores are deviations from the person's own baseline in the same
recording, with confidence grades — see the report's Methods & Accuracy
section. Everything runs locally and offline after install.

Tabs: Overview / Verdict · Face Capture · Eyes · Mouth · Lip Reading ·
Voice · Vitals · Expression (FACS) · Head & Body · Language · AV Sync ·
Transcript / Timeline · Swarm · Report / Export · History.

Exports: HTML report (charts, key frames, timeline), JSON, and an
annotated video with the mesh burned in.
