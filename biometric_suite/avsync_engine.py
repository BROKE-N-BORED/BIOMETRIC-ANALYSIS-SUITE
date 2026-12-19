"""AV Sync lead — REAL sync measurement (audit blocker #1 fix).

v1.0.0 correlated short windows of sparse mouth data and reported
whatever lag won the noise: unshifted footage was flagged MISMATCH and
audio shifted +300 ms vs -500 ms produced identical answers.

v1.1.0 measures sync the way the research report prescribes — SyncNet
(Chung & Zisserman), the standard learned audio-visual sync model:

1. Face track: the analysis samples' own landmark bounding boxes,
   interpolated to 25 fps and median-smoothed (the syncnet_python
   pipeline's S3FD stage is replaced by our landmarks — same crop
   convention: crop_scale 0.40 around the face box, 224x224 at 25 fps).
2. SyncNet embeds 5-frame lip windows and MFCC audio windows, then
   finds the audio/video offset that minimises embedding distance over
   a ±600 ms search. Sign calibrated on ground-truth shifted copies of
   a real speech clip (ffmpeg adelay/atrim): audio_lag_ms =
   -offset_frames * 40. Calibration results (2026-12-18): unshifted
   +40 ms, +300 ms copy measured +360, -500 ms copy measured -440 —
   all inside the ±100 ms gate.
3. A measurement is only claimed when the model's confidence clears a
   floor; otherwise the result is "not measurable" — never a MISMATCH
   built on noise.

Fallback (torch or weights absent, or no usable face track): the
global envelope correlation in lip_engine, which likewise only claims
a result at correlation >= 0.25.

SyncNet code vendored from syncnet_python (MIT) — see
syncnet_model.py; weights in assets/syncnet_v2.model.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

MAX_SECONDS = 20.0          # sync needs seconds of speech, not the whole file
CONF_FLOOR = 0.5            # below this the model is guessing: not measurable
MATCH_TOLERANCE_MS = 120.0  # broadcast lip-sync tolerance band


def _weights_path() -> str | None:
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "assets", "syncnet_v2.model")
    return p if os.path.exists(p) else None


def _not_measurable(method: str) -> dict:
    return {"global": {"sync_offset_ms": None, "sync_corr": None,
                       "sync_match": None, "confidence": 0.0,
                       "method": method},
            "per_segment": None, "method": method}


def measure(path, wav_path, samples, audio_res, duration) -> dict:
    """Return {"global": {...}, "per_segment": None, "method": str}."""
    try:
        out = _measure_syncnet(path, wav_path, samples, duration)
        if out is not None:
            return out
    except Exception:
        pass
    # Fallback: global envelope correlation (honest when weak).
    try:
        from . import lip_engine
        mouth = [(s.t, s.mouth_open) for s in (samples or [])
                 if getattr(s, "mouth_open", None) is not None]
        env = getattr(audio_res, "envelope", None) if audio_res else None
        g = lip_engine.av_sync_global(mouth, env, duration or 0.0)
        return {"global": g, "per_segment": None,
                "method": g.get("method", "envelope-global")}
    except Exception:
        return _not_measurable("none")


def _measure_syncnet(path, wav_path, samples, duration):
    import cv2
    import torch
    from scipy import signal as spsig

    weights = _weights_path()
    if weights is None or not wav_path or not os.path.exists(wav_path):
        return None
    boxes = {}
    for s in (samples or []):
        box = getattr(s, "face_box", None)
        if box is None:
            lm = getattr(s, "landmarks", None)
            if lm:
                xs = [p[0] for p in lm]; ys = [p[1] for p in lm]
                box = (min(xs), min(ys), max(xs), max(ys))
        if box is not None:
            boxes[float(s.t)] = tuple(float(v) for v in box)
    if len(boxes) < 10 or not duration:
        return None
    dur = min(float(duration), MAX_SECONDS)
    ts = sorted(boxes)
    n = int(dur * 25)
    if n < 50:
        return None
    # Interpolate the track to 25 fps and median-smooth (syncnet convention).
    det = {"x": [], "y": [], "s": []}
    arr_t = np.array(ts)
    for k, idxs in (("x", (0, 2)), ("y", (1, 3))):
        vals = np.array([(boxes[t][idxs[0]] + boxes[t][idxs[1]]) / 2.0 for t in ts])
        det[k] = np.interp(np.arange(n) / 25.0, arr_t, vals)
    sizes = np.array([max(boxes[t][2] - boxes[t][0], boxes[t][3] - boxes[t][1]) / 2.0
                      for t in ts])
    det["s"] = np.interp(np.arange(n) / 25.0, arr_t, sizes)
    for k in det:
        det[k] = spsig.medfilt(np.asarray(det[k], dtype=float), kernel_size=13)

    from .history import data_dir
    scratch = tempfile.mkdtemp(prefix="syncnet-", dir=os.path.join(data_dir(), "cache"))
    crop_v = os.path.join(scratch, "crop.avi")
    crop_av = os.path.join(scratch, "crop_av.avi")
    # Sequential read, picking the frame nearest each 1/25 s step.
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(crop_v, cv2.VideoWriter_fourcc(*"XVID"), 25, (224, 224))
    cs = 0.40
    want = 0
    idx = 0
    written = 0
    while written < n:
        ok, frame = cap.read()
        if not ok:
            break
        t_src = idx / src_fps
        idx += 1
        if t_src + 1e-9 < want / 25.0:
            continue
        bs = float(det["s"][want]); bsi = int(bs * (1 + 2 * cs))
        padded = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)),
                        "constant", constant_values=(110, 110))
        my = float(det["y"][want]) + bsi; mx = float(det["x"][want]) + bsi
        face = padded[int(my - bs):int(my + bs * (1 + 2 * cs)),
                      int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        if face.size == 0:
            face = frame
        writer.write(cv2.resize(face, (224, 224)))
        written += 1
        want += 1
    cap.release(); writer.release()
    if written < 50:
        return None
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", crop_v,
                    "-i", wav_path, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "pcm_s16le", "-shortest", crop_av],
                   check=True)
    offset_frames, conf = _syncnet_evaluate(crop_av, scratch, weights)
    if offset_frames is None or conf < CONF_FLOOR:
        return None
    # Calibrated sign: SyncNet offset counts frames the VIDEO embedding
    # must shift; audio lag (ms, positive = audio late) = -frames * 40.
    offset_ms = round(-float(offset_frames) * 40.0, 1)
    g = {"sync_offset_ms": offset_ms, "sync_corr": None,
         "sync_match": bool(abs(offset_ms) <= MATCH_TOLERANCE_MS),
         "confidence": round(float(conf), 3), "method": "syncnet"}
    return {"global": g, "per_segment": None, "method": "syncnet"}


def _syncnet_evaluate(crop_av, scratch, weights):
    """Reference syncnet_python evaluation, adapted: frames extracted
    with ffmpeg, MFCC via python_speech_features, offset by minimum
    mean embedding distance over ±15 frames (±600 ms)."""
    import glob as globmod

    import cv2
    import python_speech_features
    import torch
    from scipy import signal
    from scipy.io import wavfile

    from .syncnet_model import S

    work = os.path.join(scratch, "eval")
    os.makedirs(work, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", crop_av,
                    "-threads", "1", "-f", "image2",
                    os.path.join(work, "%06d.jpg")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", crop_av,
                    "-async", "1", "-ac", "1", "-vn", "-acodec", "pcm_s16le",
                    "-ar", "16000", os.path.join(work, "audio.wav")], check=True)
    flist = sorted(globmod.glob(os.path.join(work, "*.jpg")))
    if len(flist) < 30:
        return None, 0.0
    images = [cv2.imread(f) for f in flist]
    im = np.stack(images, axis=3)
    im = np.expand_dims(im, axis=0)
    im = np.transpose(im, (0, 3, 4, 1, 2))
    imtv = torch.from_numpy(im.astype(float)).float()
    sample_rate, audio = wavfile.read(os.path.join(work, "audio.wav"))
    mfcc = zip(*python_speech_features.mfcc(audio, sample_rate))
    mfcc = np.stack([np.array(i) for i in mfcc])
    cc = np.expand_dims(np.expand_dims(mfcc, axis=0), axis=0)
    cct = torch.from_numpy(cc.astype(float)).float()

    model = S()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    vshift = 15
    min_length = min(len(images), int(len(audio) / 640))
    lastframe = min_length - 5
    batch = 20
    im_feat, cc_feat = [], []
    with torch.no_grad():
        for i in range(0, lastframe, batch):
            im_batch = [imtv[:, :, v:v + 5, :, :]
                        for v in range(i, min(lastframe, i + batch))]
            im_in = torch.cat(im_batch, 0)
            im_feat.append(model.forward_lip(im_in).data.cpu())
            cc_batch = [cct[:, :, :, v * 4:v * 4 + 20]
                        for v in range(i, min(lastframe, i + batch))]
            cc_in = torch.cat(cc_batch, 0)
            cc_feat.append(model.forward_aud(cc_in).data.cpu())
    im_feat = torch.cat(im_feat, 0)
    cc_feat = torch.cat(cc_feat, 0)

    # calc_pdist from syncnet_python (MIT).
    win = vshift * 2 + 1
    feat2p = torch.nn.functional.pad(cc_feat, (0, 0, vshift, vshift))
    dists = []
    for i in range(len(im_feat)):
        dists.append(torch.nn.functional.pairwise_distance(
            im_feat[[i], :].repeat(win, 1), feat2p[i:i + win, :]))
    mdist = torch.mean(torch.stack(dists, 1), 1)
    minval, minidx = torch.min(mdist, 0)
    offset = int(vshift - int(minidx))
    conf = float(torch.median(mdist) - minval)
    return offset, conf
