"""Report / Export lead: HTML + JSON reports and annotated video.

The HTML report carries the charts (inline SVG), the segment timeline,
key-frame screenshots, per-signal baseline-vs-measured tables with
uncertainty, and a Methods & Accuracy section implementing the research
report's reporting rules: effect sizes with confidence, quality grades,
movement labels only, and one honest scope line.
"""
from __future__ import annotations

import base64
import html
import json
import os

import cv2
import numpy as np

from . import face_engine, video_engine

SCOPE_LINE = ("These are biometric indicators measured against this person's "
              "own baseline in this recording — not legal proof of lying or "
              "truthfulness. In research, individual cues are small "
              "(median |d| ~0.10, DePaulo 2003) and human accuracy averages "
              "54% (Bond & DePaulo 2006); a deviation is at least as "
              "consistent with stress, load, fatigue, or topic difficulty "
              "as with deception.")


def _svg_line(series_list, w=760, h=150, colors=("#5eead4", "#f0abfc", "#fbbf24")):
    pts_all = [v for _, vals in series_list for v in vals if v is not None]
    if not pts_all:
        return "<p class='dim'>not measurable</p>"
    lo, hi = min(pts_all), max(pts_all)
    if hi - lo < 1e-9:
        hi = lo + 1
    out = [f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' "
           f"style='background:#0b1220;border-radius:8px'>"]
    for ci, (label, vals) in enumerate(series_list):
        col = colors[ci % len(colors)]
        n = len(vals)
        pts = []
        for i, v in enumerate(vals):
            if v is None:
                continue
            x = i / max(1, n - 1) * (w - 8) + 4
            y = h - 6 - (v - lo) / (hi - lo) * (h - 12)
            pts.append(f"{x:.1f},{y:.1f}")
        if pts:
            out.append(f"<polyline fill='none' stroke='{col}' stroke-width='1.4' "
                       f"points='{' '.join(pts)}'/>")
            out.append(f"<text x='8' y='{14 + ci * 14}' fill='{col}' "
                       f"font-size='11'>{html.escape(label)}</text>")
    out.append("</svg>")
    return "".join(out)


def _fmt(v, nd=2):
    if v is None:
        return "<span class='dim'>not measurable</span>"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return html.escape(str(v))


def _atomic_write(path: str, write_fn):
    """Write via a temp file in the same directory + rename, so a crash
    or a mid-write app close can never leave a corrupt file at `path`
    (audit #2/#14)."""
    tmp = f"{path}.tmp-{os.getpid()}"
    write_fn(tmp)
    os.replace(tmp, path)
    return path


def export_json(result: dict, path: str):
    def w(tmp):
        with open(tmp, "w") as f:
            json.dump(result, f, indent=1, default=str)
    return _atomic_write(path, w)


def keyframe_images(video_path: str, result: dict, max_frames=4):
    """JPEG screenshots (base64) at the highest-deviation segment centres."""
    segs = [s for s in result["segments"] if s.get("deception_signal") is not None]
    segs.sort(key=lambda s: -(s["deception_signal"] or 0))
    imgs = []
    for s in segs[:max_frames]:
        t = (s["start"] + s["end"]) / 2
        frame = video_engine.frame_at(video_path, t)
        if frame is None:
            continue
        small = cv2.resize(frame, (240, int(240 * frame.shape[0] / max(1, frame.shape[1]))))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            imgs.append((round(t, 1), base64.b64encode(buf).decode()))
    return imgs


def export_html(result: dict, path: str, video_path: str | None = None):
    ov, base = result["overall"], result["baseline"]
    v = result["video"]
    rows = []
    for s in result["segments"]:
        cls = "lowconf" if s.get("low_confidence") else ""
        rows.append(
            f"<tr class='{cls}'><td>{s['index']}</td>"
            f"<td>{s['start']:.1f}–{s['end']:.1f}s</td>"
            f"<td>{_fmt(s.get('consistency'), 1)}</td>"
            f"<td>{_fmt(s.get('deception_signal'), 1)}</td>"
            f"<td>{_fmt(s.get('confidence'), 2)}</td>"
            f"<td>{'low-confidence' if s.get('low_confidence') else 'ok'}</td>"
            f"<td>{html.escape(s.get('text', ''))}</td></tr>")
    sig_rows = []
    stats = base.get("stats", {})
    sig_names = ["blink_rate", "pitch_std", "pitch_mean_voice", "pause_s",
                 "head_movement", "lip_press", "brow_activity"]
    labels = {"blink_rate": "Blink rate (/min)", "pitch_std": "Voice pitch SD (Hz)",
              "pitch_mean_voice": "Voice pitch mean (Hz)", "pause_s": "Pause time (s)",
              "head_movement": "Head movement (SD deg)", "lip_press": "Lip press (0-1)",
              "brow_activity": "Brow activity (SD)"}
    for k in sig_names:
        b = stats.get(k)
        vals = [s["raw"].get(k) for s in result["segments"] if s["raw"].get(k) is not None]
        cur = float(np.mean(vals)) if vals else None
        sig_rows.append(
            f"<tr><td>{labels[k]}</td>"
            f"<td>{_fmt(b['mean']) if b else '—'} ± {_fmt(b['std']) if b else '—'}</td>"
            f"<td>{_fmt(cur)}</td>"
            f"<td>{_fmt(s['signals'].get({'blink_rate':'blink_deviation','pitch_std':'pitch_variability','pitch_mean_voice':'pitch_level','pause_s':'pause_anomaly','head_movement':'head_movement','lip_press':'mouth_tension','brow_activity':'brow_activity'}[k]), 1) if (s := result['segments'][-1] if result['segments'] else None) else '—'}</td></tr>")
    av_rows = []
    for s in result["segments"]:
        a = s["avsync"]
        if a.get("sync_offset_ms") is not None:
            av_rows.append(
                f"<tr><td>{s['index']}</td><td>{a['sync_offset_ms']} ms</td>"
                f"<td>{a['sync_corr']}</td>"
                f"<td>{'match' if a['sync_match'] else 'MISMATCH — check for edit/dub'}</td></tr>")
    vit_rows = []
    for w in result.get("vitals_windows", []):
        vit_rows.append(
            f"<tr><td>{w['start']:.0f}–{w['end']:.0f}s</td>"
            f"<td>{_fmt(w['heart_rate'].get('bpm'), 1)} (q {_fmt(w['heart_rate'].get('quality'), 2)})</td>"
            f"<td>{_fmt(w['respiration'].get('breaths_per_min'), 1)} (q {_fmt(w['respiration'].get('quality'), 2)})</td></tr>")
    frames_html = ""
    if video_path:
        for t, b64 in keyframe_images(video_path, result):
            frames_html += (f"<figure><img src='data:image/jpeg;base64,{b64}'/>"
                            f"<figcaption>{t}s</figcaption></figure>")
    ci = ov.get("consistency_ci95")
    doc = f"""<!DOCTYPE html><html><head><meta charset='utf-8'>
<title>Biometric Analysis Report</title><style>
body{{background:#0a0f1a;color:#e2e8f0;font-family:system-ui,sans-serif;margin:24px}}
table{{border-collapse:collapse;width:100%;margin:10px 0}}
td,th{{border:1px solid #1e293b;padding:5px 8px;font-size:13px;text-align:left}}
.dim{{color:#64748b}} .lowconf{{opacity:.55}} figure{{display:inline-block;margin:6px}}
figcaption{{text-align:center;color:#94a3b8;font-size:12px}}
.big{{font-size:30px;color:#5eead4}} .card{{background:#111a2e;border-radius:12px;padding:16px;margin:12px 0}}
</style></head><body>
<h1>Biometric Analysis Report</h1>
<p class='dim'>{html.escape(v['path'])} · {v['duration_s']}s · {v['width']}×{v['height']} · engine: {result['engine_mode']}</p>
<div class='card'><div>Consistency with own baseline</div>
<div class='big'>{_fmt(ov.get('consistency'), 1)}%{f" ± {ci}" if ci else ""}</div>
<div>Baseline deviation: {_fmt(ov.get('deception_signal'), 1)}% · Calm/baseline segments: {_fmt(ov.get('calm_baseline'), 1)}% ·
Confidence grade: {ov.get('confidence_grade', '—')} · Scored {ov.get('scored_segments')}/{ov.get('total_segments')} segments
(low-confidence segments are excluded, never scored as deviation)</div>
<div>Baseline: {base.get('source')} portion, {base.get('seconds')}s
{'' if base.get('adequate') else ' — shorter than the research-recommended 60–120 s of comparable content; treat deviations as lower confidence.'}</div></div>
<div class='card'><h3>Signal charts</h3>
{_svg_line([('EAR', result['chart']['ear']), ('Mouth open', result['chart']['mouth_open'])])}
{_svg_line([('Gaze X', result['chart']['gaze_x']), ('Gaze Y', result['chart']['gaze_y'])], colors=('#f0abfc', '#fbbf24'))}
{_svg_line([('Head yaw', result['chart']['yaw']), ('Head pitch', result['chart']['pitch_head'])], colors=('#93c5fd', '#fca5a5'))}
</div>
<div class='card'><h3>Key frames (highest-deviation segments)</h3>{frames_html or '<p class=dim>none</p>'}</div>
<div class='card'><h3>Signals: baseline vs whole video</h3>
<table><tr><th>Signal</th><th>Baseline mean ± SD</th><th>Video mean</th><th>Last segment deviation score</th></tr>{''.join(sig_rows)}</table>
<p class='dim'>Gaze deviation and pupil/iris ratio are measured and charted but are NOT part of the
deviation composite (research: gaze aversion d≈0.03; pupil response is dominated by light reflex).
Pupil is reported as a ratio only, gated by face size, luminance stability and pose.</p></div>
<div class='card'><h3>Audio-visual sync (edit / dub check)</h3>
<table><tr><th>Segment</th><th>Offset</th><th>Envelope correlation</th><th>Result</th></tr>{''.join(av_rows) or '<tr><td colspan=4 class=dim>not measurable</td></tr>'}</table>
<p class='dim'>Flags require a sustained offset (segment-level, ≥ ~2 frames). Correlation is an
LSE-style confidence proxy from envelope correlation (SyncNet-style method).</p></div>
<div class='card'><h3>Vitals (quality-gated, 24 s windows)</h3>
<table><tr><th>Window</th><th>Heart rate (rPPG POS)</th><th>Respiration</th></tr>{''.join(vit_rows) or '<tr><td colspan=3 class=dim>not measurable</td></tr>'}</table>
<p class='dim'>Heart rate is shown only when the rPPG spectral quality gate passes
(clean-video MAE ~1.2–3.9 bpm; talking/motion/compression can raise it to 5–14+ bpm).
No HRV score is reported (unreliable at video frame rates). Respiration is measured
only in non-speaking windows with a visible torso region.</p></div>
<div class='card'><h3>Segment timeline</h3>
<table><tr><th>#</th><th>Time</th><th>Consistency %</th><th>Deviation %</th><th>Confidence</th><th>Quality</th><th>Transcript</th></tr>{''.join(rows)}</table></div>
<div class='card'><h3>Methods &amp; accuracy</h3>
<p>Face: MediaPipe Face Landmarker (478 landmarks, 52 blendshapes, pose matrix) with
geometric AU proxies; unreliable blendshapes (cheek puff, jaw direction, dimple) are derived
from geometry instead. AU outputs are MOVEMENT labels only — automated AU F1 is ~0.49–0.62
(DISFA/BP4D cross-tool), well below certified human coders; no emotion labels are produced
(Barrett et al. 2019). Blink detection uses a per-person adaptive EAR threshold
(this run: {_fmt(result.get('ear_threshold'), 3)}). Voice: autocorrelation/Praat pitch,
jitter/shimmer as proxies on running speech (clinical thresholds apply to sustained
vowels only and are not used as pass/fail); timing measures (rate, pauses) are the most
robust voice layer. No voice-stress score exists in this tool — VSA/LVA measured at
chance in controlled studies. Language markers are LIWC-style counts reported as
counts/deviations only (effects are small and pronoun effects flip sign between studies).
Lip reading ships as a viseme layer (~14 visemes for ~44 phonemes; homophenes make
word-exact lip transcripts impossible); the heavy visual-speech model is an optional
on-demand download and its output would carry 15–50% word-error expectations.</p>
<p class='dim'>{SCOPE_LINE}</p></div>
</body></html>"""
    def w(tmp):
        with open(tmp, "w") as f:
            f.write(doc)
    return _atomic_write(path, w)


def export_annotated(video_path: str, out_path: str, sample_fps: float = 5.0,
                     on_progress=None):
    """Annotated video with the mesh overlay burned in, streamed frame by
    frame (never whole-video in RAM)."""
    info = video_engine.probe(video_path)
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    tmp_path = f"{out_path}.tmp-{os.getpid()}.mp4"
    writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             sample_fps, (w, h))
    eng = face_engine.FaceEngine()
    total = max(1, int((info.duration if info else 0) * sample_fps))
    n = 0
    try:
        for t, frame in video_engine.iter_sampled_frames(video_path, sample_fps):
            s = eng.process(frame, t)
            writer.write(face_engine.draw_mesh(frame, s))
            n += 1
            if on_progress and n % 20 == 0:
                on_progress(n / total)
    finally:
        eng.close()
        writer.release()
    os.replace(tmp_path, out_path)   # atomic: partial exports never land
    return out_path
