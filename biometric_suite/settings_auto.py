"""Dynamic auto-settings: pick sampling/model choices from the machine and
the video itself so the user never has to configure anything."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class AutoSettings:
    sample_fps: float          # frames per second to analyze
    whisper_model: str         # tiny / base
    workers: int
    baseline_fraction: float = 0.2   # first 20% of a run = personal baseline
    segment_seconds: float = 4.0

    def describe(self) -> dict:
        return {
            "sample_fps": self.sample_fps,
            "whisper_model": self.whisper_model,
            "workers": self.workers,
            "baseline_fraction": self.baseline_fraction,
            "segment_seconds": self.segment_seconds,
        }


def auto_settings(duration_s: float, cpu_count: int | None = None,
                  total_ram_gb: float | None = None) -> AutoSettings:
    """Sampling adapts to length so long videos stay light on an 8 GB PC:
    short clips get dense sampling, long videos get sparse sampling."""
    cpus = cpu_count or (os.cpu_count() or 2)
    if total_ram_gb is None:
        try:
            total_ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        except Exception:
            total_ram_gb = 8.0
    if duration_s <= 120:
        fps = 5.0
    elif duration_s <= 600:
        fps = 2.0
    elif duration_s <= 1800:
        fps = 1.0
    else:
        fps = 0.5
    # 8 GB class machines stay on the tiny whisper model; roomier ones get base.
    whisper = "base" if total_ram_gb >= 12 else "tiny"
    workers = max(1, min(4, cpus - 1)) if cpus > 1 else 1
    seg = 4.0 if duration_s <= 600 else 8.0
    return AutoSettings(sample_fps=fps, whisper_model=whisper,
                        workers=workers, segment_seconds=seg)
