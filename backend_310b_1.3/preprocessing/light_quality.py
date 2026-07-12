# -*- coding: utf-8 -*-
"""Light quality classification for camera frames.

The analyzer is read-only: it computes brightness statistics and never modifies
the input frame.
"""

import cv2
import numpy as np


class LightQualityAnalyzer:
    """Classify a BGR frame as normal, dark, bright, or backlight."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._last_state = "normal"

    def analyze(self, frame_bgr):
        """Return JSON-serializable light statistics for one BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            self._last_state = "normal"
            return {
                "state": "normal",
                "mean_brightness": 0.0,
                "dark_ratio": 0.0,
                "over_ratio": 0.0,
            }

        analyze_frame = self._resize_for_analysis(frame_bgr)
        gray = cv2.cvtColor(analyze_frame, cv2.COLOR_BGR2GRAY)
        total = float(gray.size)
        dark_pixel_val = int(self.cfg.get("illum_dark_pixel_val", 15))
        over_pixel_val = int(self.cfg.get("illum_over_pixel_val", 240))

        mean_brightness = float(gray.mean())
        dark_ratio = float(np.count_nonzero(gray < dark_pixel_val) / total)
        over_ratio = float(np.count_nonzero(gray > over_pixel_val) / total)

        state = self._classify(mean_brightness, dark_ratio, over_ratio)
        self._last_state = state

        return {
            "state": state,
            "mean_brightness": mean_brightness,
            "dark_ratio": dark_ratio,
            "over_ratio": over_ratio,
        }

    def reset(self):
        self._last_state = "normal"

    def _resize_for_analysis(self, frame_bgr):
        analyze_size = self.cfg.get("illum_analyze_size", (160, 120))
        if not analyze_size:
            return frame_bgr
        try:
            width, height = int(analyze_size[0]), int(analyze_size[1])
        except Exception:
            return frame_bgr
        if width <= 0 or height <= 0:
            return frame_bgr
        if frame_bgr.shape[1] == width and frame_bgr.shape[0] == height:
            return frame_bgr
        return cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)

    def _classify(self, mean_brightness, dark_ratio, over_ratio):
        dark_thresh = float(self.cfg.get("illum_dark_thresh", 80))
        bright_thresh = float(self.cfg.get("illum_bright_thresh", 180))
        hysteresis = max(0.0, float(self.cfg.get("illum_hysteresis", 15)))
        backlight_over = float(self.cfg.get("illum_backlight_over", 0.10))
        backlight_dark = float(self.cfg.get("illum_backlight_dark", 0.10))

        is_mid_brightness = dark_thresh <= mean_brightness <= bright_thresh
        if is_mid_brightness and over_ratio > backlight_over and dark_ratio > backlight_dark:
            return "backlight"
        if self._last_state == "dark":
            return "dark" if mean_brightness <= dark_thresh + hysteresis else "normal"
        if self._last_state == "bright":
            return "bright" if mean_brightness >= bright_thresh - hysteresis else "normal"
        if mean_brightness < dark_thresh:
            return "dark"
        if mean_brightness > bright_thresh:
            return "bright"
        return "normal"
