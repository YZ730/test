# -*- coding: utf-8 -*-
"""Illumination-adaptive preprocessing for inference frames."""

import cv2
import numpy as np


class AdaptivePreprocessor:
    """Enhance a BGR frame according to LightQualityAnalyzer output.

    process() expects the dict returned by LightQualityAnalyzer.analyze(). The
    normal/disabled path returns the input object directly without copying.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        tile = tuple(cfg.get("illum_clahe_tile", (8, 8)))
        clip = min(float(cfg.get("illum_clahe_clip", 2.0)), 3.0)
        self._clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
        self._lut_cache = {}
        self._gamma_prev = None
        self._last_state = "normal"

    def process(self, frame_bgr, light_state):
        if not self.cfg.get("illum_enabled", True) or frame_bgr is None or frame_bgr.size == 0:
            self.reset()
            return frame_bgr

        if not isinstance(light_state, dict):
            raise TypeError("light_state must be the dict returned by LightQualityAnalyzer.analyze()")

        state = str(light_state.get("state", "normal"))
        mean_brightness = float(light_state.get("mean_brightness", 128.0))
        if state != self._last_state:
            self._gamma_prev = None
            self._last_state = state

        if state == "normal":
            self._gamma_prev = None
            return frame_bgr
        if self._is_extreme_frame(mean_brightness):
            self._gamma_prev = None
            return frame_bgr

        if state in ("dark", "bright"):
            gamma = self._smooth_gamma(self._auto_gamma(mean_brightness))
            out = self._apply_gamma(frame_bgr, gamma)
            if state == "dark" and self.cfg.get("illum_dark_denoise", False):
                return self._denoise_dark(out)
            return out

        if state == "backlight":
            gamma = self._smooth_gamma(
                self._auto_gamma(
                    mean_brightness,
                    scale=float(self.cfg.get("illum_backlight_gamma_scale", 0.6)),
                )
            )
            gamma_corrected = self._apply_gamma(frame_bgr, gamma)
            return self._apply_clahe_l(gamma_corrected)

        return frame_bgr

    def reset(self):
        self._gamma_prev = None
        self._last_state = "normal"

    def _auto_gamma(self, mean_brightness, scale=1.0):
        current = np.clip(float(mean_brightness), 1.0, 254.0) / 255.0
        target = np.clip(float(self.cfg.get("illum_target_brightness", 128.0)), 1.0, 254.0) / 255.0
        gamma = float(np.log(target) / np.log(current))
        gamma = 1.0 + (gamma - 1.0) * float(scale)
        gamma_min = float(self.cfg.get("illum_gamma_min", 0.4))
        gamma_max = float(self.cfg.get("illum_gamma_max", 2.2))
        return float(np.clip(gamma, gamma_min, gamma_max))

    def _smooth_gamma(self, gamma):
        alpha = float(self.cfg.get("illum_gamma_ema_alpha", 0.7))
        alpha = float(np.clip(alpha, 0.0, 0.99))
        if self._gamma_prev is None:
            smoothed = float(gamma)
        else:
            smoothed = alpha * float(self._gamma_prev) + (1.0 - alpha) * float(gamma)
        self._gamma_prev = smoothed
        return smoothed

    def _is_extreme_frame(self, mean_brightness):
        skip_low = float(self.cfg.get("illum_skip_low", 10.0))
        skip_high = float(self.cfg.get("illum_skip_high", 250.0))
        return mean_brightness < skip_low or mean_brightness > skip_high

    def _apply_gamma(self, frame_bgr, gamma):
        key = round(float(gamma) / 0.05) * 0.05
        lut = self._lut_cache.get(key)
        if lut is None:
            x = np.arange(256, dtype=np.float32) / 255.0
            lut = np.clip((x ** key) * 255.0, 0, 255).astype(np.uint8)
            self._lut_cache[key] = lut
        return cv2.LUT(frame_bgr, lut)

    def _apply_clahe_l(self, frame_bgr):
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        if self.cfg.get("illum_clahe_downscale", False):
            h, w = l_channel.shape[:2]
            small = cv2.resize(l_channel, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            small = self._clahe.apply(small)
            l_channel = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            l_channel = self._clahe.apply(l_channel)
        lab = cv2.merge((l_channel, a_channel, b_channel))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _denoise_dark(self, frame_bgr):
        method = str(self.cfg.get("illum_dark_denoise_method", "gaussian")).lower()
        if method == "bilateral":
            return cv2.bilateralFilter(frame_bgr, 5, 25, 25)
        return cv2.GaussianBlur(frame_bgr, (3, 3), 0)
