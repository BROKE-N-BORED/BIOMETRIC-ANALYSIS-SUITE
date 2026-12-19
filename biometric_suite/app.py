"""Main window: Overview (live player + scanning panels) plus one tab per
analytics domain, a live Swarm tab, Report/Export, and History.

Live mode is primary: the video plays immediately, a lightweight live
tracker draws the mesh and fills the Overview readouts in sync with the
playhead, and computed results stay attached to their timestamps
(scrubbing back shows that moment's scores). The swarm pre-analyzes
segment-ahead in the background; its progress is shown separately in the
Swarm tab and never confused with playback progress.
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QProgressBar, QPushButton,
                               QHeaderView, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from . import (downloader, face_engine, history, pipeline, report, segments,
               video_engine)
from .player import VideoPlayer
from .swarm import LEADS, SwarmCoordinator

GLASS = """
QMainWindow, QWidget { background:#0a0f1a; color:#e2e8f0; font-family:system-ui; }
QTabWidget::pane { border:1px solid #1e293b; border-radius:10px; }
QTabBar::tab { background:#111a2e; padding:7px 11px; border-radius:8px; margin:2px; }
QTabBar::tab:selected { background:#164e63; color:#a5f3fc; }
QPushButton { background:#155e75; border:none; border-radius:8px; padding:7px 13px; color:#ecfeff; }
QPushButton:hover { background:#0e7490; }
QLineEdit { background:#111a2e; border:1px solid #1e293b; border-radius:8px; padding:7px; }
QProgressBar { background:#111a2e; border-radius:6px; height:14px; text-align:center; }
QProgressBar::chunk { background:#2dd4bf; border-radius:6px; }
QTableWidget { background:#0d1526; gridline-color:#1e293b; }
QListWidget { background:#0d1526; }
.card { background:#111a2e; border-radius:12px; }
.big { font-size:26px; color:#5eead4; }
"""


def fmt(v, nd=2):
    if v is None:
        return "not measurable"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


class ChartWidget(QWidget):
    """Time-series chart with a playhead cursor; click seeks the player."""
    seek_requested = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(130)
        self.series = []      # [(label, [t], [v|None], color)]
        self.duration = 0.0
        self.cursor = 0.0

    def set_data(self, series, duration):
        self.series = series
        self.duration = duration or 0.0
        self.update()

    def set_cursor(self, t):
        self.cursor = t
        self.update()

    def mousePressEvent(self, ev):
        if self.duration > 0:
            self.seek_requested.emit(ev.position().x() / max(1, self.width()) * self.duration)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0b1220"))
        vals = [v for _, _, vs, _ in self.series for v in vs if v is not None]
        if vals:
            lo, hi = min(vals), max(vals)
            p.setPen(QPen(QColor("#7d8aa5"), 1))
            p.drawText(2, self.height() - 2, f"{lo:.3g}")
            p.drawText(2, 10, f"{hi:.3g}")
            if self.duration > 0:
                p.drawText(self.width() - 44, self.height() - 2,
                           f"{self.duration:.0f}s")
            if hi - lo < 1e-9:
                hi = lo + 1
            for label, ts, vs, color in self.series:
                p.setPen(QPen(QColor(color), 1.4))
                prev = None
                for t, v in zip(ts, vs):
                    if v is None or self.duration <= 0:
                        prev = None
                        continue
                    x = t / self.duration * self.width()
                    y = self.height() - 6 - (v - lo) / (hi - lo) * (self.height() - 14)
                    if prev is not None:
                        p.drawLine(int(prev[0]), int(prev[1]), int(x), int(y))
                    prev = (x, y)
                p.drawText(8, 14 + 14 * self.series.index((label, ts, vs, color)), label)
        if self.duration > 0:
            x = self.cursor / self.duration * self.width()
            p.setPen(QPen(QColor("#fbbf24"), 2))
            p.drawLine(int(x), 0, int(x), self.height())
        p.end()


def series_from_chart(result, keys_colors):
    if not result:
        return []
    ch = result["chart"]
    return [(label, ch["t"], ch[key], color) for key, label, color in keys_colors
            if key in ch]


def series_from_segments(result, getter, label, color="#5eead4"):
    if not result:
        return []
    ts = [(s["start"] + s["end"]) / 2 for s in result["segments"]]
    vs = [getter(s) for s in result["segments"]]
    return [(label, ts, vs, color)]


class DomainTab(QWidget):
    """Same layout for every analytics domain: chart, segment table,
    summary, quality — clicking a segment seeks the player."""
    seek_requested = Signal(float)

    def __init__(self, title, chart_builder, columns, row_builder, parent=None):
        super().__init__(parent)
        self.chart_builder = chart_builder
        self.columns = columns
        self.row_builder = row_builder
        self.summary = QLabel(f"{title}: no analysis yet")
        self.summary.setWordWrap(True)
        self.quality = QLabel("Quality: —")
        self.chart = ChartWidget()
        self.chart.seek_requested.connect(self.seek_requested)
        self.table = QTableWidget(0, len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.cellClicked.connect(self._clicked)
        lay = QVBoxLayout(self)
        lay.addWidget(self.summary)
        lay.addWidget(self.quality)
        lay.addWidget(self.chart)
        lay.addWidget(self.table, 1)
        self._starts = []

    def _clicked(self, row, _col):
        if 0 <= row < len(self._starts):
            self.seek_requested.emit(self._starts[row])

    def set_result(self, result, summary_text, quality_text):
        self.summary.setText(summary_text)
        self.quality.setText(quality_text)
        if not result:
            return
        self.chart.set_data(self.chart_builder(result), result["video"]["duration_s"])
        segs = result["segments"]
        self.table.setRowCount(len(segs))
        self._starts = [s["start"] for s in segs]
        for i, s in enumerate(segs):
            for j, val in enumerate(self.row_builder(s)):
                if val is None:
                    txt = "not measurable"
                elif isinstance(val, float):
                    txt = fmt(val, 3)
                else:
                    txt = str(val)
                item = QTableWidgetItem(txt)
                if s.get("low_confidence"):
                    item.setForeground(QColor("#64748b"))
                self.table.setItem(i, j, item)

    def set_cursor(self, t):
        self.chart.set_cursor(t)


class AnalysisThread(QThread):
    event = Signal(str, dict)
    finished_result = Signal(dict)
    failed = Signal(str)

    def __init__(self, path, cache_dir, priority, baseline_marked=None):
        super().__init__()
        self.path, self.cache_dir = path, cache_dir
        self.priority, self.baseline_marked = priority, baseline_marked
        self.coordinator = None

    def run(self):
        try:
            self.coordinator = SwarmCoordinator(
                on_event=lambda kind, **kw: self.event.emit(kind, kw),
                cache_dir=self.cache_dir)
            res = self.coordinator.run(self.path, priority_time=self.priority,
                                       baseline_marked=self.baseline_marked)
            self.finished_result.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))

    def stop(self):
        if self.coordinator:
            self.coordinator.emergency_stop()


class ExportVideoThread(QThread):
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, video_path, out_path, sample_fps):
        super().__init__()
        self.video_path, self.out_path = video_path, out_path
        self.sample_fps = sample_fps

    def run(self):
        try:
            report.export_annotated(self.video_path, self.out_path,
                                    self.sample_fps)
            self.done.emit(self.out_path)
        except Exception as exc:
            self.failed.emit(str(exc))


class LiveTracker(QThread):
    """Live face tracking OFF the GUI thread (audit #6: v1.0.0 tracked on
    the GUI thread and dragged playback to 0.69x). The GUI submits the
    newest frame only when the worker is free — frames are dropped, the
    player never waits."""
    result = Signal(object)   # (t, annotated_frame, sample)

    def __init__(self):
        super().__init__()
        self._pending = None
        self._cond = threading.Condition()
        self._stop = False

    def submit(self, t, frame):
        with self._cond:
            if self._pending is not None:
                return False
            self._pending = (t, frame)
            self._cond.notify()
            return True

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.wait(5000)

    def run(self):
        eng = face_engine.FaceEngine()
        try:
            while True:
                with self._cond:
                    while self._pending is None and not self._stop:
                        self._cond.wait(0.25)
                    if self._stop:
                        return
                    t, frame = self._pending
                    self._pending = None
                try:
                    import cv2
                    small = frame
                    if frame.shape[1] > 640:
                        r = 640 / frame.shape[1]
                        small = cv2.resize(frame, (640, int(frame.shape[0] * r)))
                    sm = eng.process(small, t)
                    annotated = None
                    if sm.landmarks:
                        scale = frame.shape[1] / small.shape[1]
                        big = face_engine.FrameSample(t=t)
                        big.landmarks = [(x * scale, y * scale) for (x, y) in sm.landmarks]
                        big.engine = sm.engine
                        annotated = face_engine.draw_mesh(frame, big)
                    self.result.emit((t, annotated, sm))
                except Exception:
                    pass
        finally:
            eng.close()


class DownloadThread(QThread):
    progress = Signal(object, str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, url, dest):
        super().__init__()
        self.url, self.dest = url, dest

    def run(self):
        try:
            p = downloader.download(
                self.url, self.dest,
                progress=lambda f, t: self.progress.emit(f, t))
            self.done.emit(p)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Biometric Analysis Suite")
        self.resize(1420, 900)
        self.setStyleSheet(GLASS)
        self.setAcceptDrops(True)
        self.video_path = None
        self.info = None
        self.result = None
        self.thread = None
        self.dl_thread = None
        self.baseline_mark = [None, None]
        self._live_engine = None
        self._live_last_t = -1.0
        self._live_tracker = LiveTracker()
        self._live_tracker.result.connect(self._on_live_result)
        self._live_tracker.start()
        self._export_thread = None
        self._run_started = None
        self._closing = False
        self._build_ui()

    # -- UI construction -----------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        # intake row: any file (content-detected), any URL, no caps
        row = QHBoxLayout()
        open_btn = QPushButton("Open Video File…")
        open_btn.clicked.connect(self.open_file)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText(
            "Paste any video URL (any site or direct file link) and press Load URL")
        url_btn = QPushButton("Load URL")
        url_btn.clicked.connect(self.load_url)
        self.analyze_btn = QPushButton("Analyze (Swarm)")
        self.analyze_btn.clicked.connect(self.start_analysis)
        self.stop_btn = QPushButton("Emergency Stop")
        self.stop_btn.clicked.connect(self.stop_analysis)
        row.addWidget(open_btn)
        row.addWidget(self.url_edit, 1)
        row.addWidget(url_btn)
        row.addWidget(self.analyze_btn)
        row.addWidget(self.stop_btn)
        root.addLayout(row)
        self.dl_bar = QProgressBar()
        self.dl_bar.setVisible(False)
        root.addWidget(self.dl_bar)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self._build_overview()
        self.domain_tabs = {}
        self._build_domain_tabs()
        self._build_transcript_tab()
        self._build_swarm_tab()
        self._build_report_tab()
        self._build_history_tab()
        self.status = QLabel("Ready. Open any video — any size, any length, any format ffmpeg can decode.")
        root.addWidget(self.status)

    def _build_overview(self):
        tab = QWidget()
        lay = QHBoxLayout(tab)
        self.player = VideoPlayer()
        self.player.position_changed.connect(self._on_position)
        left = QVBoxLayout()
        left.addWidget(self.player, 1)
        mark_row = QHBoxLayout()
        b1 = QPushButton("Mark baseline start at playhead")
        b1.clicked.connect(lambda: self._mark(0))
        b2 = QPushButton("Mark baseline end at playhead")
        b2.clicked.connect(lambda: self._mark(1))
        self.mark_label = QLabel("Baseline: first portion of the video (auto)")
        mark_row.addWidget(b1); mark_row.addWidget(b2); mark_row.addWidget(self.mark_label, 1)
        left.addLayout(mark_row)
        lay.addLayout(left, 3)
        right = QWidget()
        rl = QVBoxLayout(right)
        self.scan_label = QLabel("Scanning: —")
        self.scan_bar = QProgressBar()
        self.live_label = QLabel("Live readout follows the playhead. Background swarm progress is in the Swarm tab.")
        self.live_label.setWordWrap(True)
        self.consistency_label = QLabel("Consistency with own baseline: —")
        self.consistency_label.setStyleSheet("font-size:22px;color:#5eead4")
        self.deviation_label = QLabel("Baseline deviation: —")
        self.calm_label = QLabel("Calm / baseline segments: —")
        self.mesh_label = QLabel("Face Mesh: —")
        self.iris_label = QLabel("Dual Iris / Gaze: —")
        self.signals_list = QListWidget()
        self.verdict_label = QLabel("Verdict: run an analysis to lock a result")
        self.verdict_label.setWordWrap(True)
        self.verdict_label.setStyleSheet("font-size:16px;color:#fbbf24")
        for w in (self.scan_label, self.scan_bar, self.live_label,
                  self.consistency_label, self.deviation_label, self.calm_label,
                  self.mesh_label, self.iris_label,
                  QLabel("Biometric signals at playhead:"), self.signals_list,
                  self.verdict_label):
            rl.addWidget(w)
        rl.addStretch(1)
        lay.addWidget(right, 2)
        self.tabs.addTab(tab, "Overview / Verdict")

    def _build_domain_tabs(self):
        def seg_series(key_path, label, color="#5eead4"):
            def get(s, kp=key_path):
                cur = s
                for k in kp:
                    cur = cur.get(k) if isinstance(cur, dict) else None
                    if cur is None:
                        return None
                return cur
            return lambda r: series_from_segments(r, get, label, color)
        specs = [
            ("Face Capture",
             lambda r: series_from_chart(r, [("quality", "Tracking quality", "#5eead4")]),
             ["Seg", "Start", "Engine", "Frames", "Quality", "Face width px", "Brightness"],
             lambda s: [s["index"], s["start"], s["face"]["engine"], s["face"]["frames"],
                        s["face"]["quality"], s["face"]["face_width_px"], s["face"]["brightness"]]),
            ("Eyes",
             lambda r: series_from_chart(r, [("ear", "EAR", "#5eead4"), ("iris_ratio", "Pupil/iris ratio (gated)", "#f0abfc")]),
             ["Seg", "Start", "EAR", "Blink /min", "PERCLOS %", "Gaze deviation", "Fixation-like dwell s", "Pupil/iris"],
             lambda s: [s["index"], s["start"], s["eyes"]["ear"], s["eyes"]["blink_rate"],
                        s["eyes"]["perclos_pct"], s["eyes"]["gaze_deviation"],
                        s["eyes"]["fixation_like_dwell_s"], s["eyes"]["iris_ratio"]]),
            ("Mouth",
             lambda r: series_from_chart(r, [("mouth_open", "Mouth open ratio", "#5eead4")]),
             ["Seg", "Start", "Open ratio", "Width", "Asymmetry", "Jaw drop", "Lip press", "Lip corner pull"],
             lambda s: [s["index"], s["start"], s["mouth"]["mouth_open"], s["mouth"]["mouth_width"],
                        s["mouth"]["asymmetry"], s["mouth"]["jaw_drop"], s["mouth"]["lip_press"],
                        s["mouth"]["lip_corner_pull"]]),
            ("Lip Reading",
             seg_series(("lips", "lip_movement"), "Lip movement (SD)"),
             ["Seg", "Start", "Viseme changes", "Lip movement SD", "Dominant visemes"],
             lambda s: [s["index"], s["start"], s["lips"]["viseme_changes"], s["lips"]["lip_movement"],
                        " ".join(sorted(set(s["lips"]["visemes"]), key=s["lips"]["visemes"].count, reverse=True)[:3])]),
            ("Voice",
             seg_series(("raw", "pitch_std"), "Pitch SD (Hz)", "#f0abfc"),
             ["Seg", "Start", "Pitch mean Hz", "Pitch SD Hz", "RMS", "Pause s"],
             lambda s: [s["index"], s["start"], s["voice"]["pitch_mean"], s["voice"]["pitch_std"],
                        s["voice"]["rms"], s["voice"]["pause_s"]]),
            ("Vitals",
             lambda r: [(("Heart rate bpm"), [ (w["start"]+w["end"])/2 for w in r["vitals_windows"]],
                         [w["heart_rate"]["bpm"] for w in r["vitals_windows"]], "#fb7185")],
             ["Seg", "Start", "Heart rate bpm", "HR quality", "Respiration /min", "Resp quality"],
             lambda s: [s["index"], s["start"], s["vitals"]["heart_rate"]["bpm"],
                        s["vitals"]["heart_rate"]["quality"],
                        s["vitals"]["respiration"]["breaths_per_min"],
                        s["vitals"]["respiration"]["quality"]]),
            ("Expression (FACS)",
             seg_series(("facs", "au12_lip_corner_pull"), "AU12 lip corner pull", "#fbbf24"),
             ["Seg", "Start", "Source", "AU1 brow raise", "AU4 brow lower", "AU6 cheek raise", "AU12 corner pull", "AU25 lips part", "AU26 jaw drop"],
             lambda s: [s["index"], s["start"], s["facs"]["source"], s["facs"]["au1_inner_brow_raise"],
                        s["facs"]["au4_brow_lower"], s["facs"]["au6_cheek_raise"],
                        s["facs"]["au12_lip_corner_pull"], s["facs"]["au25_lips_part"],
                        s["facs"]["au26_jaw_drop_geometry"]]),
            ("Head & Body",
             lambda r: series_from_chart(r, [("yaw", "Yaw", "#93c5fd"), ("pitch_head", "Pitch", "#fca5a5")]),
             ["Seg", "Start", "Pitch", "Yaw", "Roll", "Movement SD", "Body motion"],
             lambda s: [s["index"], s["start"], s["head_body"]["pitch"], s["head_body"]["yaw"],
                        s["head_body"]["roll"], s["head_body"]["movement"], s["head_body"]["body_motion"]]),
            ("Language",
             seg_series(("language", "hedge_rate"), "Hedge rate", "#a78bfa"),
             ["Seg", "Start", "Words", "Hedge rate", "1st person", "3rd person", "Negation", "Disfluencies", "Detail density", "Verifiable details"],
             lambda s: [s["index"], s["start"], s["language"]["words"], s["language"]["hedge_rate"],
                        s["language"]["first_person_rate"], s["language"]["third_person_rate"],
                        s["language"]["negation_rate"], s["language"]["disfluency_count"],
                        s["language"]["detail_density"], s["language"]["verifiable_details"]]),
            ("AV Sync",
             seg_series(("avsync", "sync_offset_ms"), "Sync offset ms", "#fb923c"),
             ["Seg", "Start", "Offset ms", "Correlation", "Match", "Confidence"],
             lambda s: [s["index"], s["start"], s["avsync"]["sync_offset_ms"], s["avsync"]["sync_corr"],
                        ("—" if s["avsync"]["sync_match"] is None else ("match" if s["avsync"]["sync_match"] else "MISMATCH")),
                        s["avsync"]["confidence"]]),
        ]
        for title, builder, cols, rowb in specs:
            dt = DomainTab(title, builder, cols, rowb)
            dt.seek_requested.connect(self.player.seek)
            self.domain_tabs[title] = dt
            self.tabs.addTab(dt, title)

    def _build_transcript_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.transcript_list = QListWidget()
        self.transcript_list.itemClicked.connect(
            lambda it: self.player.seek(it.data(Qt.UserRole) or 0.0))
        lay.addWidget(QLabel("Transcript / claim timeline — click a line to seek. "
                             "Segments are also the scoring units. The FIRST "
                             "transcription downloads the speech model once "
                             "(needs network); after that it runs offline."))
        lay.addWidget(self.transcript_list)
        self.tabs.addTab(w, "Transcript / Timeline")

    def _build_swarm_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.swarm_label = QLabel("Swarm idle. Coordinator → Leads → Workers.")
        self.swarm_bar = QProgressBar()
        self.swarm_workers = QListWidget()
        self.swarm_records = QListWidget()
        lay.addWidget(self.swarm_label)
        lay.addWidget(QLabel("Background pre-analysis progress (separate from playback):"))
        lay.addWidget(self.swarm_bar)
        lay.addWidget(QLabel("Active leads / workers:"))
        lay.addWidget(self.swarm_workers)
        lay.addWidget(QLabel("Records Keeper — wins / failures / skips / gaps:"))
        lay.addWidget(self.swarm_records, 1)
        self.tabs.addTab(w, "Swarm")

    def _build_report_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.report_summary = QTextEdit()
        self.report_summary.setReadOnly(True)
        b_html = QPushButton("Export HTML Report…")
        b_html.clicked.connect(lambda: self._export("html"))
        b_json = QPushButton("Export JSON…")
        b_json.clicked.connect(lambda: self._export("json"))
        b_vid = QPushButton("Export Annotated Video…")
        b_vid.clicked.connect(lambda: self._export("video"))
        lay.addWidget(self.report_summary)
        for b in (b_html, b_json, b_vid):
            lay.addWidget(b)
        self.tabs.addTab(w, "Report / Export")

    def _build_history_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.history_list = QListWidget()
        self.history_list.itemDoubleClicked.connect(self._reopen_history)
        refresh = QPushButton("Refresh history")
        refresh.clicked.connect(self.refresh_history)
        lay.addWidget(self.history_list)
        lay.addWidget(refresh)
        self.tabs.addTab(w, "History")
        self.refresh_history()

    # -- intake ---------------------------------------------------------------
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        for url in ev.mimeData().urls():
            p = url.toLocalFile()
            if p:
                self.load_video(p)
                return

    def open_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open any video file", "",
                                           "All files (*)")
        if p:
            self.load_video(p)

    def load_video(self, path):
        info = video_engine.probe(path)
        if info is None:
            self.status.setText("That file has no video stream ffmpeg can decode.")
            return
        self.video_path, self.info = path, info
        self.result = None
        self.player.load(path, info.duration, info.fps)
        self.status.setText(
            f"Loaded {os.path.basename(path)} — {info.duration:.1f}s, "
            f"{info.width}×{info.height}, {info.codec}. Press Play for live "
            "readout, or Analyze (Swarm) for the full scored run.")
        self.verdict_label.setText("Verdict: playing live — run Analyze (Swarm) for the scored result")
        self.player.set_playing(True)

    def load_url(self):
        url = self.url_edit.text().strip()
        if not downloader.is_url(url):
            self.status.setText("Paste a full http(s) URL first.")
            return
        dest = os.path.join(history.data_dir(), "downloads")
        self.dl_bar.setVisible(True)
        self.dl_bar.setValue(0)
        self.status.setText("Downloading…")
        self.dl_thread = DownloadThread(url, dest)
        self.dl_thread.progress.connect(self._dl_progress)
        self.dl_thread.done.connect(self._dl_done)
        self.dl_thread.failed.connect(lambda e: self.status.setText(f"Download failed: {e}"))
        self.dl_thread.start()

    def _dl_progress(self, frac, text):
        if frac is not None:
            self.dl_bar.setValue(int(frac * 100))
        self.status.setText(text)

    def _dl_done(self, path):
        self.dl_bar.setVisible(False)
        self.load_video(path)

    # -- baseline marking -------------------------------------------------------
    def _mark(self, which):
        if self.info is None:
            return
        self.baseline_mark[which] = self.player.position
        a, b = self.baseline_mark
        if a is not None and b is not None and b > a:
            self.mark_label.setText(f"Baseline: user-marked known-truth {a:.1f}s – {b:.1f}s")
        else:
            self.mark_label.setText("Baseline: mark both start and end (or leave auto)")

    def _marked_range(self):
        a, b = self.baseline_mark
        return (a, b) if (a is not None and b is not None and b > a) else None

    # -- live readout -------------------------------------------------------------
    def _live_sample(self, t):
        """Submit the displayed frame to the background live tracker.
        Playback is never blocked: if the tracker is busy the frame is
        simply skipped (audit #6)."""
        frame = self.player.frame
        if frame is None or abs(t - self._live_last_t) < 0.08:
            return
        if self._live_tracker.submit(t, frame.copy()):
            self._live_last_t = t

    def _on_live_result(self, payload):
        t, annotated, s = payload
        if annotated is not None:
            self.player.show_annotated(annotated)
        if s is None or s.landmarks is None or s.engine == "none":
            # Face lost: CLEAR the readouts — v1.0.0 left the last gaze /
            # iris values frozen on screen as if they were live (#6).
            self.mesh_label.setText("Face Mesh: none · quality 0.00")
            self.iris_label.setText("Dual Iris / Gaze: not measurable (no face in frame)")
            self._update_live_signals(s)
            return
        faces = f" · {s.faces_detected} faces in frame — largest (primary) tracked" \
            if getattr(s, "faces_detected", 0) > 1 else ""
        self.mesh_label.setText(
            f"Face Mesh: {s.engine} · quality {s.quality:.2f} · EAR {fmt(s.ear, 3)}{faces}")
        if s.gaze:
            self.iris_label.setText(
                f"Dual Iris / Gaze: x {s.gaze[0]:+.2f}, y {s.gaze[1]:+.2f} (coarse) · "
                f"pupil/iris ratio {fmt(s.iris_ratio, 3)}")
        else:
            self.iris_label.setText("Dual Iris / Gaze: not measurable on this frame")
        self._update_live_signals(s)

    def _update_live_signals(self, s):
        seg = self._segment_at(s.t)
        items = []
        if seg is not None:
            for name, val in seg.get("signals", {}).items():
                items.append(f"{name}: {fmt(val, 1)}")
            items.append(f"Segment consistency: {fmt(seg.get('consistency'), 1)}% "
                         f"(confidence {fmt(seg.get('confidence'), 2)})")
        else:
            items = [f"EAR {fmt(s.ear, 3)}", f"Mouth open {fmt(s.mouth_open, 3)}",
                     f"Head pitch/yaw {fmt(s.pitch, 1)} / {fmt(s.yaw, 1)}",
                     "Full segment scores land as the swarm completes them"]
        self.signals_list.clear()
        self.signals_list.addItems(items)

    def _segment_at(self, t):
        if not self.result:
            return None
        for s in self.result["segments"]:
            if s["start"] <= t < s["end"]:
                return s
        return self.result["segments"][-1] if self.result["segments"] else None

    def _on_position(self, t):
        if self.player.playing:
            self._live_sample(t)
        seg = self._segment_at(t)
        if seg is not None:
            self.scan_label.setText(
                f"Playhead segment #{seg['index']} ({seg['start']:.0f}–{seg['end']:.0f}s) — "
                f"consistency {fmt(seg.get('consistency'), 1)}%")
        for dt in self.domain_tabs.values():
            dt.set_cursor(t)

    # -- swarm run ------------------------------------------------------------------
    def start_analysis(self):
        if not self.video_path:
            self.status.setText("Open a video first.")
            return
        if self.thread and self.thread.isRunning():
            self.status.setText("Analysis already running — see the Swarm tab.")
            return
        key = pipeline.video_key(self.video_path)
        # Cache is versioned: segment samples cached by an older build
        # must never be silently reused by a newer one (v1.0 caches lack
        # the face boxes AV Sync needs and carry pre-fix measurements).
        from . import __version__ as _ver
        cache_dir = os.path.join(history.data_dir(), "cache", f"{key}-v{_ver}")
        os.makedirs(cache_dir, exist_ok=True)
        self.thread = AnalysisThread(self.video_path, cache_dir,
                                     priority=self.player.position,
                                     baseline_marked=self._marked_range())
        self.thread.event.connect(self._on_swarm_event)
        self.thread.finished_result.connect(self._on_result)
        self.thread.failed.connect(lambda e: self.status.setText(f"Analysis failed: {e}"))
        self.swarm_records.clear()
        self.swarm_workers.clear()
        self.thread.start()
        self.status.setText("Swarm analysis running — keep watching; tabs fill in as real results land.")

    def stop_analysis(self):
        if self.thread:
            self.thread.stop()
            self.status.setText("Emergency Stop: no new segment work will start; finished work is kept.")

    def _on_swarm_event(self, kind, kw):
        if kind == "record":
            rec = kw["record"]
            pid = f" · pid {rec['pid']}" if rec.get("pid") else ""
            self.swarm_records.addItem(
                f"{rec['lead']} · seg {rec['segment']} · {rec['status']} · {rec['detail']}{pid}")
            self.swarm_records.scrollToBottom()
            return
        if kind == "plan":
            self._run_started = time.time()
            w = kw["workers"]
            self.swarm_label.setText(
                f"Coordinator → {len(kw['leads'])} leads → {w} worker"
                f"{'s' if w != 1 else ''} "
                f"(sized from measured CPU/RAM) · {kw['segments']} segments")
            for lead in kw["leads"]:
                self.swarm_workers.addItem(f"{lead} — lead ready")
        elif kind == "worker":
            self.swarm_workers.addItem(
                f"Face Capture worker {kw['worker']} — segment {kw['segment']} ({kw['state']})")
            self.swarm_workers.scrollToBottom()
        elif kind == "progress":
            self.swarm_bar.setValue(int(kw["fraction"] * 100))
            self.scan_bar.setValue(int(kw["fraction"] * 100))
            eta = ""
            if self._run_started and kw["done"]:
                el = time.time() - self._run_started
                rem = el / kw["done"] * (kw["total"] - kw["done"])
                eta = f" · elapsed {el:.0f}s · ~{rem:.0f}s remaining"
            self.scan_label.setText(
                f"Background scanning: {kw['done']}/{kw['total']} segments "
                f"({int(kw['fraction'] * 100)}%){eta}")

    def _on_result(self, result, save=True):
        self.result = result
        ov = result["overall"]
        ci = ov.get("consistency_ci95")
        self.consistency_label.setText(
            f"Consistency with own baseline: {fmt(ov.get('consistency'), 1)}%"
            + (f" ± {ci}" if ci else ""))
        self.deviation_label.setText(
            f"Baseline deviation: {fmt(ov.get('deception_signal'), 1)}% "
            f"(deviation-from-baseline, confidence grade: {ov.get('confidence_grade', '—')})")
        self.calm_label.setText(f"Calm / baseline segments: {fmt(ov.get('calm_baseline'), 1)}%")
        self.verdict_label.setText(
            f"ANALYSIS LOCKED — deviation from own baseline "
            f"{fmt(ov.get('deception_signal'), 1)}% ± {ci if ci else '—'}, grade "
            f"{ov.get('confidence_grade', '—')}. Indicators vs this person's "
            "baseline, not a lie/truth verdict.")
        self.scan_bar.setValue(100)
        self.scan_label.setText(
            f"Scanning complete: {ov.get('scored_segments')}/{ov.get('total_segments')} "
            "segments scored (low-confidence segments excluded)")
        summaries = {
            "Face Capture": lambda r: (f"Engine: {r['engine_mode']} · adaptive EAR threshold {fmt(r.get('ear_threshold'), 3)}"
                                       + (f" · {r['faces_detected_max']} faces detected in some frames — the largest (primary) face is tracked"
                                          if r.get("faces_detected_max", 0) > 1 else "")),
            "Eyes": lambda r: "Blink = per-person adaptive EAR threshold; pupil/iris is ratio-only and gated; gaze is coarse.",
            "Mouth": lambda r: "Mouth movement measurements (geometry), pose-gated.",
            "Lip Reading": lambda r: "Viseme layer (no word transcript is faked); heavy visual-speech model is an optional download.",
            "Voice": lambda r: (f"Pitch mean {fmt(r['audio'].get('pitch_mean'), 1)} Hz · SD {fmt(r['audio'].get('pitch_std'), 1)} Hz · "
                                f"jitter {fmt(r['audio'].get('jitter'), 4)} · shimmer {fmt(r['audio'].get('shimmer'), 4)} · "
                                "acoustic measurements only — no voice-stress score."),
            "Vitals": lambda r: "rPPG heart rate + respiration, quality-gated over 24 s windows; no HRV score.",
            "Expression (FACS)": lambda r: "AU movement labels only (automated AU F1 ~0.49–0.62) — no emotion labels.",
            "Head & Body": lambda r: "Head pose dynamics + body motion energy, movement only.",
            "Language": lambda r: (f"Transcript: {r['transcript']['engine']} · {r['word_count']} words. "
                                    "LIWC-style counts only — reported as counts/deviations, weighted low."),
            "AV Sync": lambda r: "Envelope-correlation sync (SyncNet-style); flags need a sustained ≥ ~2-frame offset.",
        }
        for title, dt in self.domain_tabs.items():
            dt.set_result(result, summaries[title](result),
                          f"Quality: mean tracking quality "
                          f"{fmt(float(np.mean([s['quality'] for s in result['segments']])) if result['segments'] else None, 2)} · "
                          f"baseline {result['baseline'].get('seconds')}s "
                          f"({'adequate' if result['baseline'].get('adequate') else 'short — research recommends 60–120 s comparable content'})")
        self.transcript_list.clear()
        if result["transcript"]["available"]:
            for ts in result["transcript"]["segments"]:
                it = QListWidgetItem(f"[{ts['start']:.1f}s] {ts['text']}")
                it.setData(Qt.UserRole, ts["start"])
                self.transcript_list.addItem(it)
        else:
            self.transcript_list.addItem(result["transcript"]["note"] or "No transcript.")
        for s in result["segments"]:
            if s.get("text"):
                pass
        self.report_summary.setPlainText(json.dumps(
            {"overall": ov, "baseline": {k: result["baseline"][k] for k in
             ("source", "seconds", "adequate")},
             "audio": result["audio"], "engine": result["engine_mode"]},
            indent=1, default=str))
        if self.swarm_records.count() == 0:
            for rec in result.get("records", []):
                self.swarm_records.addItem(
                    f"{rec['lead']} · seg {rec['segment']} · {rec['status']} · {rec['detail']}")
        if not save:
            self.status.setText("History entry reopened (not re-saved).")
            return
        # persist + history
        rep_dir = os.path.join(history.data_dir(), "reports")
        stamp = str(int(self.player.position * 0 + __import__('time').time()))
        json_path = os.path.join(rep_dir, f"result-{stamp}.json")
        html_path = os.path.join(rep_dir, f"report-{stamp}.html")
        report.export_json(result, json_path)
        report.export_html(result, html_path, self.video_path)
        history.add_record({"video": self.video_path, "json_path": json_path,
                            "html_path": html_path,
                            "consistency": ov.get("consistency")})
        self.refresh_history()
        self.status.setText("Analysis complete. Report + JSON saved; see Report / Export and History.")

    # -- export -----------------------------------------------------------------------
    def _export(self, kind):
        if not self.result:
            self.status.setText("Run an analysis first.")
            return
        if kind == "html":
            p, _ = QFileDialog.getSaveFileName(self, "Export HTML report", "biometric-report.html", "HTML (*.html)")
            if p:
                report.export_html(self.result, p, self.video_path)
                self.status.setText(f"HTML report written to {p}")
        elif kind == "json":
            p, _ = QFileDialog.getSaveFileName(self, "Export JSON", "biometric-report.json", "JSON (*.json)")
            if p:
                report.export_json(self.result, p)
                self.status.setText(f"JSON written to {p}")
        else:
            p, _ = QFileDialog.getSaveFileName(self, "Export annotated video", "annotated.mp4", "Video (*.mp4)")
            if p:
                from .settings_auto import auto_settings
                st = auto_settings(self.info.duration if self.info else 60)
                self.status.setText("Exporting annotated video…")
                self._export_thread = ExportVideoThread(self.video_path, p, st.sample_fps)
                self._export_thread.done.connect(
                    lambda path: self.status.setText(f"Annotated video written to {path}"))
                self._export_thread.failed.connect(
                    lambda e: self.status.setText(f"Annotated video export failed: {e}"))
                self._export_thread.start()

    # -- history ------------------------------------------------------------------------
    def refresh_history(self):
        if not hasattr(self, "history_list"):
            return
        self.history_list.clear()
        for rec in history.load_history():
            self.history_list.addItem(
                f"{rec.get('created', '')} · {os.path.basename(rec.get('video', ''))} · "
                f"consistency {rec.get('consistency')} · {rec.get('id')}")

    def _reopen_history(self, item):
        recs = history.load_history()
        for rec in recs:
            if rec.get("id") in item.text():
                res = history.load_result(rec)
                if res:
                    if rec.get("video") and os.path.exists(rec["video"]):
                        self.load_video(rec["video"])
                    self._on_result(res, save=False)
                return


    def closeEvent(self, ev):
        """Clean shutdown (audit #2): stop the swarm (its pool processes
        are terminated by the coordinator), wait for threads to finish,
        then close. Never let Qt destroy a running QThread."""
        self._closing = True
        try:
            self.player.set_playing(False)
        except Exception:
            pass
        if self.thread is not None and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait(20000)
        if self.dl_thread is not None and self.dl_thread.isRunning():
            self.dl_thread.wait(5000)
        if self._export_thread is not None and self._export_thread.isRunning():
            self._export_thread.wait(10000)
        try:
            self._live_tracker.stop()
            self._live_tracker.wait(3000)
        except Exception:
            pass
        super().closeEvent(ev)


def main():
    import sys
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    # automated proof mode: load a video, run the swarm, screenshot, exit
    test_video = os.environ.get("BAS_TEST_VIDEO")
    if test_video:
        shot = os.environ.get("BAS_TEST_SCREENSHOT", "/tmp/bas-shot.png")
        delay = int(os.environ.get("BAS_TEST_DELAY_MS", "45000"))
        win.load_video(test_video)
        win.start_analysis()

        def finish():
            win.grab().save(shot)
            app.quit()
        from PySide6.QtCore import QTimer
        QTimer.singleShot(delay, finish)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
