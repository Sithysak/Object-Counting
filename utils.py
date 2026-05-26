"""Shared utilities: FPS counter, HUD/zone overlay drawing."""

import cv2
import numpy as np
import time


class FPSCounter:
    """Rolling-window FPS estimator."""

    def __init__(self, window: int = 30):
        self._times: list[float] = []
        self._window = window

    def tick(self) -> None:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


def draw_hud(
    frame: np.ndarray,
    fps: float,
    tracking: int,
    count: int,
    mode: str,
    threshold_text: str = "",
    tune_text: str = "",
) -> None:
    """Draw top HUD banner. Mutates frame in-place.

    threshold_text — current mode's active threshold values (shown in amber)
    tune_text      — which parameter is being tuned with +/- keys
    """
    h, w = frame.shape[:2]
    hud_h = 55 + (18 if threshold_text else 0) + (18 if tune_text else 0)
    cv2.rectangle(frame, (0, 0), (w, hud_h), (20, 20, 20), -1)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)
    cv2.putText(frame, f"Tracking: {tracking}", (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    cv2.putText(frame, f"COUNT: {count}", (w // 2 - 60, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 180), 2)

    cv2.putText(frame, f"Mode: {mode.upper()}", (w - 160, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 80), 1)
    cv2.putText(frame, "B=B/W  D=dbg  W/G/K/C/A=mode  Tab/+/-=tune  Q=quit", (w - 340, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 120, 120), 1)

    row = 66
    if threshold_text:
        cv2.putText(frame, f"Thresholds: {threshold_text}", (10, row),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 160, 60), 1)
        row += 18
    if tune_text:
        cv2.putText(frame, f"Tuning: {tune_text}  [Tab=next  +/-=adjust]", (10, row),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 200, 255), 1)
