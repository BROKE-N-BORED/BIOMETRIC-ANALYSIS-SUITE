"""Face Capture lead's core measurement engine.

Per sampled frame it measures, from real pixels:
- face landmarks (MediaPipe Face Mesh, 468 pts + iris, when installed;
  OpenCV Haar face/eye detection as a working fallback)
- eye aspect ratio, blink state, gaze vector, iris/pupil proxy
- head pose (solvePnP on mesh; geometric proxy on fallback)
- mouth geometry (aperture, width, asymmetry, jaw drop)
- brow / cheek / lip-corner geometry (FACS AU proxies)
- forehead + cheek skin colour means (rPPG input series)
- body-region motion energy (frame difference below the face)
- per-frame tracking quality (detection success, sharpness, brightness)

Nothing is invented: a frame with no detectable face yields quality 0 and
None measurements, which downstream scoring reports as "not measurable".
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

# MediaPipe landmark indices (468 mesh, 468-477 = iris with refinement)
L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]
L_IRIS, R_IRIS = 468, 473
LIP_UP, LIP_LO, LIP_L, LIP_R = 13, 14, 61, 291
CHIN, NOSE, FOREHEAD = 152, 1, 10
L_BROW, R_BROW = 70, 300
L_CHEEK, R_CHEEK = 118, 347
JAW_L, JAW_R = 172, 397

_MODEL_3D = np.array([
    (0.0, 0.0, 0.0), (-225.0, 170.0, -135.0), (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0), (0.0, -330.0, -65.0),
], dtype=np.float64)
_POSE_IDX = [1, 33, 263, 61, 291, 199]  # nose, eye corners, mouth corners, chin


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _ear(pts, idx):
    p = [pts[i] for i in idx]
    v1, v2 = _dist(p[1], p[5]), _dist(p[2], p[4])
    h = _dist(p[0], p[3])
    return (v1 + v2) / (2.0 * h) if h > 1e-6 else None


@dataclass
class FrameSample:
    t: float
    quality: float = 0.0            # 0..1 tracking quality
    engine: str = "none"
    landmarks: list | None = None   # [(x,y) px] or None
    ear: float | None = None
    blink: bool = False
    gaze: tuple | None = None       # (gx, gy) -1..1 relative
    iris_ratio: float | None = None  # iris diameter / eye width
    pitch: float | None = None
    yaw: float | None = None
    roll: float | None = None
    mouth_open: float | None = None      # aperture / face width
    mouth_width: float | None = None     # width / face width
    mouth_asym: float | None = None
    jaw_drop: float | None = None
    lip_press: float | None = None       # thin lips proxy: 1 - aperture/width scaled
    brow_raise: float | None = None
    brow_lower: float | None = None
    cheek_raise: float | None = None
    lip_corner_pull: float | None = None
    skin_rgb: tuple | None = None        # forehead+cheek mean RGB (rPPG)
    head_y: float | None = None          # normalized nose y (respiration proxy)
    body_motion: float | None = None     # motion energy below face
    brightness: float = 0.0
    sharpness: float = 0.0
    face_w_px: float = 0.0               # face width in px (size gates)
    blendshapes: dict | None = None      # MediaPipe 52 blendshapes (Tasks API)
    torso_visible: bool = False
    faces_detected: int = 0   # faces present in frame (primary is tracked)
    face_box: tuple | None = None  # (x0, y0, x1, y1) px of the tracked face;
    # kept when landmarks are stripped — AV Sync crops from these boxes


class FaceEngine:
    """One instance per worker (MediaPipe graphs are not thread-safe)."""

    # Blendshapes the research flags as unreliable on this platform —
    # never read them; those actions are derived from geometry instead.
    UNRELIABLE_BLENDSHAPES = {"cheekPuff", "tongueOut", "jawForward",
                              "jawLeft", "jawRight", "mouthDimpleLeft",
                              "mouthDimpleRight"}

    def __init__(self, model_path: str | None = None):
        self.mode = "opencv"
        self._mp = None
        self._landmarker = None
        # Primary (research §1): MediaPipe Face Landmarker Tasks API —
        # 478 landmarks + 52 blendshapes + transformation matrix, ~4 MB.
        if model_path is None:
            here = os.path.dirname(os.path.abspath(__file__))
            for cand in (os.path.join(here, "..", "assets", "face_landmarker.task"),
                         os.path.join(here, "assets", "face_landmarker.task")):
                if os.path.exists(cand):
                    model_path = os.path.normpath(cand)
                    break
        if model_path and os.path.exists(model_path):
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_tasks
                from mediapipe.tasks.python import vision
                opts = vision.FaceLandmarkerOptions(
                    base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
                    running_mode=vision.RunningMode.IMAGE, num_faces=2,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True)
                self._landmarker = vision.FaceLandmarker.create_from_options(opts)
                self._mp_module = mp
                self.mode = "landmarker"
            except Exception:
                self._landmarker = None
        # Secondary: legacy FaceMesh solutions graph. It detects some faces
        # the Tasks detector misses (and vice versa), so both are kept and
        # tried in order — a real cascade, each stage on real pixels.
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                # static_image_mode=True: per-frame detection is
                # deterministic (swarm == sequential, frame for frame) and
                # detects faces that tracking mode misses on hard frames.
                self._mp = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True, max_num_faces=2,
                    refine_landmarks=True, min_detection_confidence=0.5)
                if self._landmarker is None:
                    self.mode = "mediapipe"
        except Exception:
            self._mp = None
        # OpenCV cascades always available as the final cascade stage.
        self._face = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self._eyes = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml")
        self._prev_gray = None
        self._good_crop = None   # (crop_index, variant_index) that last found a face

    def reset_sequence(self):
        """Clear per-sequence state (previous frame, last good crop).

        A worker process reuses one engine across segments; the
        sequential path builds a fresh engine per segment. Without this
        reset, the first frame of a segment in a reused engine is
        compared against the previous segment's last frame (body
        motion) and crop retries start from a stale crop — swarm and
        sequential samples diverged by small amounts and segment scores
        differed by ~1 point (parity break found in the v1.1 re-audit).
        Resetting makes a reused engine behave exactly like a fresh
        one, so swarm == sequential, frame for frame."""
        self._prev_gray = None
        self._good_crop = None

    def close(self):
        for obj in (self._landmarker, self._mp):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass

    # -- main entry ------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, t: float) -> FrameSample:
        s = FrameSample(t=float(t))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        s.brightness = float(gray.mean()) / 255.0
        s.sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Fast path (audit #7): a (near-)uniform frame — black screen,
        # blank slide, fade — cannot contain a measurable face. Skip the
        # whole detector cascade instead of burning seconds per frame.
        if float(gray.std()) < 1.5:
            self._prev_gray = gray
            return s
        # Mesh engines first (full frame, then crops): a weak Haar box must
        # never block a real 478-point mesh found in a crop.
        mesh = [p for p in self._processors() if p is not None][:2] \
            if self._landmarker is not None or self._mp is not None else []
        procs = []
        if self._landmarker is not None:
            procs.append(lambda f, sm: self._process_tasks(f, sm))
        if self._mp is not None:
            procs.append(lambda f, sm: self._process_mp(f, sm))
        for proc in procs:
            proc(frame_bgr, s)
            if s.landmarks is not None:
                break
        if s.landmarks is None:
            self._retry_crops(frame_bgr, s, mesh_only=True)
        if s.landmarks is None:
            self._process_cv(frame_bgr, gray, s)
        if s.landmarks is None:
            self._retry_crops(frame_bgr, s, mesh_only=False)
        if s.landmarks:
            xs = [p[0] for p in s.landmarks]; ys = [p[1] for p in s.landmarks]
            s.face_box = (min(xs), min(ys), max(xs), max(ys))
            # Second-face check (audit minor): when the tracked face is
            # SMALL in frame (screen recordings, panels, picture-in-
            # picture), the mesh detectors can find one face and stop —
            # a second face elsewhere in frame went uncounted and the
            # UI implied there was only one. A full-frame cascade pass
            # counts what's actually there; the count is the max of
            # both. Large faces fill the frame, where the mesh count
            # already sees everything present.
            try:
                fw = s.face_box[2] - s.face_box[0]
                if fw < 0.30 * frame_bgr.shape[1] and not self._face.empty():
                    found = self._face.detectMultiScale(
                        gray, 1.05, 4, minSize=(30, 30))
                    if len(found) > s.faces_detected:
                        s.faces_detected = int(len(found))
            except Exception:
                pass
        s.body_motion = self._body_motion(gray, s)
        self._prev_gray = gray
        return s

    def _processors(self):
        procs = []
        if self._landmarker is not None:
            procs.append(lambda f, s: self._process_tasks(f, s))
        if self._mp is not None:
            procs.append(lambda f, s: self._process_mp(f, s))
        if not procs or True:
            procs.append(lambda f, s: self._process_cv(
                f, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), s))
        return procs

    def _retry_crops(self, frame, s: FrameSample, mesh_only=False):
        """Small-face recovery: when full-frame detection fails (e.g. a
        face inside a screen recording), retry on overlapping crops and
        map landmarks back to full-frame coordinates. Real detection on
        real pixels — a crop that finds nothing changes nothing."""
        h, w = frame.shape[:2]
        crops = []
        for fy in (0.0, 0.35):
            for fx in (0.0, 0.35):
                crops.append((int(w * fx), int(h * fy),
                              int(w * min(1.0, fx + 0.65)), int(h * min(1.0, fy + 0.65))))
        crops.append((int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)))
        order = list(range(len(crops)))
        if self._good_crop is not None and self._good_crop[0] in order:
            order.remove(self._good_crop[0]); order.insert(0, self._good_crop[0])
        for ci in order:
            (x0, y0, x1, y1) = crops[ci]
            sub = frame[y0:y1, x0:x1]
            if sub.shape[0] < 80 or sub.shape[1] < 80:
                continue
            variants = [(sub, 1.0)]
            up = cv2.resize(sub, None, fx=2.0, fy=2.0,
                            interpolation=cv2.INTER_CUBIC)
            variants.append((up, 2.0))
            s2 = None
            if self._good_crop is not None and self._good_crop[0] == ci:
                vi = self._good_crop[1]
                if 0 <= vi < len(variants):
                    variants = [variants[vi]] + [v for j, v in enumerate(variants) if j != vi]
            for variant, scale in variants:
                cand = FrameSample(t=s.t)
                cand.brightness, cand.sharpness = s.brightness, s.sharpness
                procs = []
                if self._landmarker is not None:
                    procs.append(lambda f, sm: self._process_tasks(f, sm))
                if self._mp is not None:
                    procs.append(lambda f, sm: self._process_mp(f, sm))
                if not mesh_only:
                    procs.append(lambda f, sm: self._process_cv(
                        f, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), sm))
                for proc in procs:
                    proc(variant, cand)
                    if cand.landmarks is not None:
                        break
                if cand.landmarks is not None:
                    self._good_crop = (ci, 0 if scale == 1.0 else 1)
                    if scale != 1.0:
                        cand.landmarks = [(px / scale, py / scale)
                                          for (px, py) in cand.landmarks]
                        cand.face_w_px = (cand.face_w_px or 0) / scale
                    s2 = cand
                    break
            if s2 is not None and s2.landmarks:
                s2.landmarks = [(px + x0, py + y0) for (px, py) in s2.landmarks]
                keep = ("landmarks", "engine", "ear", "blink", "gaze", "faces_detected",
                        "iris_ratio", "mouth_open", "mouth_width", "mouth_asym",
                        "jaw_drop", "lip_press", "brow_raise", "brow_lower",
                        "cheek_raise", "lip_corner_pull", "skin_rgb",
                        "face_w_px", "blendshapes", "quality")
                for k in keep:
                    setattr(s, k, getattr(s2, k))
                s.head_y = s2.landmarks[NOSE][1] / h if len(s2.landmarks) > NOSE else s2.head_y
                if s2.engine == "mediapipe" and len(s.landmarks) > 400:
                    s.pitch, s.yaw, s.roll = self._pose(s.landmarks, w, h)
                else:
                    s.pitch, s.yaw, s.roll = s2.pitch, s2.yaw, s2.roll
                s.quality = round(s.quality * 0.9, 3)  # crop recovery: slight downgrade
                return

    def _body_motion(self, gray, s: FrameSample):
        if self._prev_gray is None or s.landmarks is None:
            return None
        h, w = gray.shape
        ys = [p[1] for p in s.landmarks]
        y0 = int(min(h - 1, max(ys) * 1.15))
        if h - y0 < 8:
            return None
        diff = cv2.absdiff(gray[y0:, :], self._prev_gray[y0:, :])
        return float(diff.mean()) / 255.0

    # -- Face Landmarker (Tasks) path: primary ------------------------------
    def _process_tasks(self, frame, s: FrameSample):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp_module.Image(
            image_format=self._mp_module.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect(mp_image)
        if not res.face_landmarks:
            return
        s.faces_detected = len(res.face_landmarks)
        fi = max(range(len(res.face_landmarks)),
                 key=lambda i: abs(res.face_landmarks[i][234].x
                                   - res.face_landmarks[i][454].x))
        lm = res.face_landmarks[fi]
        pts = [(p.x * w, p.y * h) for p in lm]
        s.landmarks = pts
        s.engine = "landmarker"
        face_w = max(_dist(pts[234], pts[454]), 1.0)
        s.face_w_px = float(face_w)
        ear_l, ear_r = _ear(pts, L_EYE), _ear(pts, R_EYE)
        ears = [e for e in (ear_l, ear_r) if e is not None]
        s.ear = float(np.mean(ears)) if ears else None
        # blink flag is provisional here; the pipeline re-derives blinks
        # with a per-person adaptive EAR threshold (research §2a).
        s.blink = bool(s.ear is not None and s.ear < 0.19)
        if len(pts) > 477:
            gazes, ratios = [], []
            for iris_i, c_in, c_out in ((L_IRIS, 33, 133), (R_IRIS, 362, 263)):
                eye_w = _dist(pts[c_in], pts[c_out])
                if eye_w > 1e-6:
                    cx = (pts[c_in][0] + pts[c_out][0]) / 2
                    cy = (pts[c_in][1] + pts[c_out][1]) / 2
                    gazes.append(((pts[iris_i][0] - cx) / eye_w,
                                  (pts[iris_i][1] - cy) / eye_w))
                    ring = [pts[iris_i + k] for k in (1, 2, 3, 4) if iris_i + k < len(pts)]
                    if ring:
                        d = max(_dist(ring[0], ring[2]), _dist(ring[1], ring[3]))
                        ratios.append(d / eye_w)
            if gazes:
                s.gaze = (float(np.mean([g[0] for g in gazes])),
                          float(np.mean([g[1] for g in gazes])))
            if ratios:
                s.iris_ratio = float(np.mean(ratios))
        self._mouth_and_face(pts, s, face_w)
        s.head_y = pts[NOSE][1] / h
        s.torso_visible = bool(s.landmarks and max(p[1] for p in pts) < h * 0.98)
        s.skin_rgb = self._skin_rgb(frame, pts)
        if res.face_blendshapes:
            s.blendshapes = {
                c.category_name: round(float(c.score), 4)
                for c in res.face_blendshapes[fi]
                if c.category_name not in self.UNRELIABLE_BLENDSHAPES}
        if res.facial_transformation_matrixes:
            m = np.array(res.facial_transformation_matrixes[fi], dtype=np.float64)
            try:
                angles, *_ = cv2.RQDecomp3x3(m[:3, :3])
                s.pitch, s.yaw, s.roll = (float(a) for a in angles)
            except Exception:
                s.pitch, s.yaw, s.roll = self._pose(pts, w, h)
        else:
            s.pitch, s.yaw, s.roll = self._pose(pts, w, h)
        sharp_q = min(1.0, s.sharpness / 120.0)
        bright_q = 1.0 - min(1.0, abs(s.brightness - 0.45) * 1.6)
        s.quality = round(0.6 + 0.25 * sharp_q + 0.15 * bright_q, 3)

    # -- MediaPipe path ----------------------------------------------------
    def _process_mp(self, frame, s: FrameSample):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self._mp.process(rgb)
        if not res.multi_face_landmarks:
            return
        s.faces_detected = len(res.multi_face_landmarks)
        lm = max(res.multi_face_landmarks,
                 key=lambda f: abs(f.landmark[234].x - f.landmark[454].x)).landmark
        pts = [(p.x * w, p.y * h) for p in lm]
        s.landmarks = pts
        s.engine = "mediapipe"
        face_w = max(_dist(pts[234], pts[454]), 1.0)
        s.face_w_px = float(face_w)
        ear_l, ear_r = _ear(pts, L_EYE), _ear(pts, R_EYE)
        ears = [e for e in (ear_l, ear_r) if e is not None]
        s.ear = float(np.mean(ears)) if ears else None
        s.blink = bool(s.ear is not None and s.ear < 0.19)
        # gaze + iris ratio from iris centres vs eye corners
        if len(pts) > 477:
            gazes, ratios = [], []
            for iris_i, c_in, c_out in ((L_IRIS, 33, 133), (R_IRIS, 362, 263)):
                eye_w = _dist(pts[c_in], pts[c_out])
                if eye_w > 1e-6:
                    cx = (pts[c_in][0] + pts[c_out][0]) / 2
                    cy = (pts[c_in][1] + pts[c_out][1]) / 2
                    gazes.append(((pts[iris_i][0] - cx) / eye_w,
                                  (pts[iris_i][1] - cy) / eye_w))
                    ring = [pts[iris_i + k] for k in (1, 2, 3, 4) if iris_i + k < len(pts)]
                    if ring:
                        d = max(_dist(ring[0], ring[2]), _dist(ring[1], ring[3]))
                        ratios.append(d / eye_w)
            if gazes:
                s.gaze = (float(np.mean([g[0] for g in gazes])),
                          float(np.mean([g[1] for g in gazes])))
            if ratios:
                s.iris_ratio = float(np.mean(ratios))
        self._mouth_and_face(pts, s, face_w)
        s.head_y = pts[NOSE][1] / h
        s.skin_rgb = self._skin_rgb(frame, pts)
        s.pitch, s.yaw, s.roll = self._pose(pts, w, h)
        sharp_q = min(1.0, s.sharpness / 120.0)
        bright_q = 1.0 - min(1.0, abs(s.brightness - 0.45) * 1.6)
        s.quality = round(0.6 + 0.25 * sharp_q + 0.15 * bright_q, 3)

    def _mouth_and_face(self, pts, s: FrameSample, face_w: float):
        ap = _dist(pts[LIP_UP], pts[LIP_LO])
        wid = _dist(pts[LIP_L], pts[LIP_R])
        s.mouth_open = ap / face_w
        s.mouth_width = wid / face_w
        mid_y = (pts[LIP_UP][1] + pts[LIP_LO][1]) / 2
        s.mouth_asym = abs((pts[LIP_L][1] - mid_y) - (pts[LIP_R][1] - mid_y)) / face_w
        s.jaw_drop = _dist(pts[CHIN], pts[LIP_LO]) / face_w
        s.lip_press = float(max(0.0, min(1.0, 1.0 - (ap / max(wid, 1e-6)) * 3.0)))
        eye_y = (pts[33][1] + pts[263][1]) / 2
        brow_y = (pts[L_BROW][1] + pts[R_BROW][1]) / 2
        s.brow_raise = (eye_y - brow_y) / face_w
        inner = _dist(pts[70], pts[300])  # brow inner span proxy
        s.brow_lower = inner / face_w
        cheek_y = (pts[L_CHEEK][1] + pts[R_CHEEK][1]) / 2
        s.cheek_raise = (pts[NOSE][1] - cheek_y) / face_w
        corner_y = (pts[LIP_L][1] + pts[LIP_R][1]) / 2
        s.lip_corner_pull = (mid_y - corner_y) / face_w + wid / face_w

    def _skin_rgb(self, frame, pts):
        h, w = frame.shape[:2]
        patches = []
        for idx, r in ((FOREHEAD, 0.06), (L_CHEEK, 0.05), (R_CHEEK, 0.05)):
            cx, cy = pts[idx]
            rad = max(3, int(min(h, w) * r))
            x0, x1 = int(max(0, cx - rad)), int(min(w, cx + rad))
            y0, y1 = int(max(0, cy - rad)), int(min(h, cy + rad))
            if x1 > x0 and y1 > y0:
                patches.append(frame[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0))
        if not patches:
            return None
        m = np.mean(patches, axis=0)  # BGR order
        return (float(m[2]), float(m[1]), float(m[0]))

    def _pose(self, pts, w, h):
        img_pts = np.array([pts[i] for i in _POSE_IDX], dtype=np.float64)
        cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(_MODEL_3D, img_pts, cam,
                                   np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None, None, None
        rmat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rmat)
        pitch, yaw, roll = (float(a) for a in angles)
        return pitch, yaw, roll

    # -- OpenCV fallback path ---------------------------------------------
    def _process_cv(self, frame, gray, s: FrameSample):
        h, w = gray.shape
        faces = self._face.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return
        s.faces_detected = int(len(faces))
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        roi = gray[y:y + fh, x:x + fw]
        eyes = self._eyes.detectMultiScale(roi, 1.1, 4, minSize=(12, 12))
        eyes = sorted([e for e in eyes if e[1] < fh * 0.6],
                      key=lambda e: e[0])[:2]
        # landmark stand-ins: face box corners + eye centres (honest geometry)
        pts = [(float(x), float(y)), (float(x + fw), float(y)),
               (float(x), float(y + fh)), (float(x + fw), float(y + fh)),
               (float(x + fw / 2), float(y + fh / 2))]
        ears, gazes = [], []
        for (ex, ey, ew, eh) in eyes:
            ears.append(eh / max(ew, 1))
            cx, cy = x + ex + ew / 2, y + ey + eh / 2
            pts.append((float(cx), float(cy)))
            sub = roi[ey:ey + eh, ex:ex + ew]
            _, _, _, maxloc = cv2.minMaxLoc(cv2.bitwise_not(sub)) \
                if sub.size else (0, 0, 0, (ew / 2, eh / 2))
            gazes.append(((maxloc[0] - ew / 2) / max(ew, 1),
                          (maxloc[1] - eh / 2) / max(eh, 1)))
        s.landmarks = pts
        s.engine = "opencv"
        if ears:
            s.ear = float(np.mean(ears)) * 0.55  # eye-box ratio -> EAR scale
            s.blink = s.ear < 0.19
        if gazes:
            s.gaze = (float(np.mean([g[0] for g in gazes])),
                      float(np.mean([g[1] for g in gazes])))
        s.yaw = float(((x + fw / 2) / w - 0.5) * 60.0)
        s.pitch = float(((y + fh / 2) / h - 0.5) * 40.0)
        s.roll = 0.0
        if len(eyes) == 2:
            (x1, y1), (x2, y2) = pts[5], pts[6]
            s.roll = float(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        s.head_y = (y + fh * 0.45) / h
        roi_bgr = frame[y:y + fh, x:x + fw]
        if roi_bgr.size:
            m = roi_bgr.reshape(-1, 3).mean(axis=0)
            s.skin_rgb = (float(m[2]), float(m[1]), float(m[0]))
        sharp_q = min(1.0, s.sharpness / 120.0)
        bright_q = 1.0 - min(1.0, abs(s.brightness - 0.45) * 1.6)
        s.quality = round(0.35 + 0.2 * sharp_q + 0.1 * bright_q, 3)


def draw_mesh(frame_bgr: np.ndarray, s: FrameSample) -> np.ndarray:
    """Draw the mesh/feature overlay used by the live preview + export."""
    out = frame_bgr.copy()
    if not s.landmarks:
        return out
    col = (90, 255, 190)
    if s.engine == "mediapipe" and len(s.landmarks) > 100:
        for (px, py) in s.landmarks[::3]:
            cv2.circle(out, (int(px), int(py)), 1, col, -1)
        for idx in (L_IRIS, R_IRIS, LIP_UP, LIP_LO, LIP_L, LIP_R):
            if idx < len(s.landmarks):
                p = s.landmarks[idx]
                cv2.circle(out, (int(p[0]), int(p[1])), 3, (255, 190, 60), -1)
    else:
        for (px, py) in s.landmarks:
            cv2.circle(out, (int(px), int(py)), 3, col, -1)
        xs = [p[0] for p in s.landmarks[:4]]; ys = [p[1] for p in s.landmarks[:4]]
        cv2.rectangle(out, (int(min(xs)), int(min(ys))),
                      (int(max(xs)), int(max(ys))), col, 1)
    return out
