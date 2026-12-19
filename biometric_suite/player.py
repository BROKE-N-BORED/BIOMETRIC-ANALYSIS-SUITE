"""Video player: pops up playable the moment a video is added.

Play / pause / seek / scrub / volume / fullscreen like a normal player.
Playback is frame-driven (OpenCV) so the face mesh and live analytics can
be drawn on the exact frame on screen; sound comes from QtMultimedia in
sync when available. Analysis never blocks playback: if live measurement
can't keep up, it samples fewer frames and the confidence reflects that.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QPushButton, QSlider,
                               QVBoxLayout, QWidget)

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
except Exception:  # headless / no multimedia backend: silent playback
    QMediaPlayer = None


class VideoPlayer(QWidget):
    position_changed = Signal(float)
    playing_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cap = None
        self.fps = 25.0
        self.duration = 0.0
        self.position = 0.0
        self.playing = False
        self.frame = None            # current BGR frame
        self.overlay = None          # optional annotated BGR frame to show
        self._last_tick = None
        self._audio = None
        self._audio_out = None

        self.view = QLabel("Open a video file or paste a URL to begin")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(320, 240)
        self.view.setStyleSheet("background:#05080f;color:#7d8aa5;border-radius:10px")
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderMoved.connect(self._scrub)
        self.slider.sliderReleased.connect(self._scrub_released)
        self._scrubbing = False
        self.time_label = QLabel("0:00 / 0:00")
        self.vol = QSlider(Qt.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(80)
        self.vol.setFixedWidth(90)
        self.vol.valueChanged.connect(self._set_volume)
        fs_btn = QPushButton("Fullscreen")
        fs_btn.clicked.connect(self._fullscreen)
        row = QHBoxLayout()
        row.addWidget(self.play_btn)
        row.addWidget(self.slider, 1)
        row.addWidget(self.time_label)
        row.addWidget(QLabel("Volume"))
        row.addWidget(self.vol)
        row.addWidget(fs_btn)
        lay = QVBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addLayout(row)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        if QMediaPlayer is not None:
            try:
                self._audio_out = QAudioOutput()
                self._audio_out.setVolume(0.8)
                self._audio = QMediaPlayer()
                self._audio.setAudioOutput(self._audio_out)
            except Exception:
                self._audio = None

    # -- loading -----------------------------------------------------------
    def load(self, path: str, duration: float, fps: float):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(path)
        self.path = path
        self.duration = duration or 0.0
        self.fps = fps or 25.0
        self.position = 0.0
        self.overlay = None
        if self._audio is not None:
            from PySide6.QtCore import QUrl
            self._audio.setSource(QUrl.fromLocalFile(path))
        self.seek(0.0)
        self._update_label()

    # -- transport -----------------------------------------------------------
    def toggle(self):
        self.set_playing(not self.playing)

    def set_playing(self, on: bool):
        if self.cap is None:
            return
        self.playing = on
        self.play_btn.setText("Pause" if on else "Play")
        if on:
            self._last_tick = time.monotonic()
            self.timer.start()
            if self._audio is not None:
                self._audio.setPosition(int(self.position * 1000))
                self._audio.play()
        else:
            self.timer.stop()
            if self._audio is not None:
                self._audio.pause()
        self.playing_changed.emit(on)

    def seek(self, t: float):
        if self.cap is None:
            return
        t = max(0.0, min(t, max(0.0, self.duration - 0.01)))
        self.cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
            self.overlay = None
            self.position = t
            self._show(frame)
        if self._audio is not None:
            self._audio.setPosition(int(t * 1000))
        self._update_label()
        self.position_changed.emit(self.position)

    def _scrub(self, value):
        self._scrubbing = True
        if self.duration:
            self.seek(value / 1000.0 * self.duration)

    def _scrub_released(self):
        self._scrubbing = False

    def _set_volume(self, v):
        if self._audio_out is not None:
            self._audio_out.setVolume(v / 100.0)

    def _fullscreen(self):
        win = self.window()
        if win.isFullScreen():
            win.showNormal()
        else:
            win.showFullScreen()

    # -- playback loop -------------------------------------------------------
    def _tick(self):
        if self.cap is None or not self.playing:
            return
        now = time.monotonic()
        dt = now - (self._last_tick or now)
        self._last_tick = now
        # Cap the per-tick advance (audit #6): after a stall the v1.0.0
        # player teleported forward by the whole stall, skipping frames
        # the user never saw. At most ~3 frame intervals per tick.
        dt = min(dt, 3.0 * (self.timer.interval() / 1000.0))
        target = self.position + dt
        if target >= self.duration:
            self.seek(self.duration - 0.01)
            self.set_playing(False)
            return
        # advance capture to target (grab-skip keeps this cheap)
        cur_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        frame = None
        while cur_ms < target - (0.5 / self.fps):
            if not self.cap.grab():
                break
            cur_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ok, fr = self.cap.read()
        if ok:
            frame = fr
        if frame is not None:
            self.frame = frame
            self.position = target
            self._show(self.overlay if self.overlay is not None else frame)
            self.overlay = None
        if not self._scrubbing:
            self.slider.setValue(int(self.position / max(self.duration, 0.01) * 1000))
        self._update_label()
        self.position_changed.emit(self.position)

    def show_annotated(self, frame_bgr):
        """Called by live analysis with the mesh drawn on the current frame."""
        if self.playing:
            self.overlay = frame_bgr
        else:
            self._show(frame_bgr)

    def _show(self, frame_bgr):
        if frame_bgr is None:
            return
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(img)
        box = self.view.size()
        self.view.setPixmap(pix.scaled(box, Qt.KeepAspectRatio,
                                       Qt.SmoothTransformation))

    def _update_label(self):
        f = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
        self.time_label.setText(f"{f(self.position)} / {f(self.duration)}")

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.frame is not None:
            self._show(self.overlay if self.overlay is not None else self.frame)
