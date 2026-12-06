"""Optional VHS tape / playback simulation.

The tape stage sits between the received composite video and the colour
decoder.  It limits luma/chroma bandwidth, adds tape noise, chroma smear,
dropouts, head-switching noise and time-base wobble.  The audio stage applies
the corresponding linear-track bandwidth, hiss, wow and dropouts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy import signal

from .settings import RenderSettings
from .standards import ColorParams


_MODE_DATA = {
    # mode: (label, luma MHz, chroma MHz, saturation, chroma delay px,
    #        noise, dropouts/field, head lines, head shift px,
    #        jitter line frac, wow line frac, audio Hz, audio noise,
    #        audio wow seconds)
    "sp": ("VHS SP", 3.2, 0.70, 0.85, 2, 0.012, 0.040, 8, 10, 0.0010, 0.0020, 10000, 0.0020, 0.0004),
    "lp": ("VHS LP", 2.6, 0.50, 0.75, 3, 0.021, 0.100, 10, 14, 0.0018, 0.0035, 7500, 0.0040, 0.0008),
    "ep": ("VHS EP", 2.1, 0.40, 0.65, 4, 0.032, 0.200, 12, 18, 0.0028, 0.0055, 5500, 0.0070, 0.0012),
    "svhs": ("S-VHS", 4.2, 0.90, 0.93, 1, 0.006, 0.015, 6, 7, 0.0004, 0.0008, 12000, 0.0010, 0.0002),
}


@dataclass(frozen=True)
class VHSProfile:
    mode: str
    label: str
    luma_cutoff_hz: float
    chroma_bw_hz: float
    saturation: float
    chroma_delay_px: int
    noise_sigma: float
    dropout_rate_per_field: float
    head_switch_lines: int
    head_shift_px: int
    jitter_line_frac: float
    wow_line_frac: float
    audio_bw_hz: float
    audio_noise: float
    audio_wow_s: float

    @classmethod
    def from_settings(cls, settings: RenderSettings) -> Optional["VHSProfile"]:
        mode = (settings.vhs_mode or "off").lower()
        if mode == "off":
            return None
        if mode not in _MODE_DATA:
            return None
        (
            label, luma_mhz, chroma_mhz, sat, delay, noise, drop, head,
            head_shift, jitter, wow, audio_bw, audio_noise, audio_wow,
        ) = _MODE_DATA[mode]
        wear = max(0.0, min(1.0, float(settings.vhs_noise) / 100.0))
        # A worn tape is noisier, less stable and drops out more often.
        wear_scale = 0.35 + 1.65 * wear
        return cls(
            mode=mode,
            label=label,
            luma_cutoff_hz=luma_mhz * 1e6,
            chroma_bw_hz=chroma_mhz * 1e6,
            saturation=sat,
            chroma_delay_px=delay,
            noise_sigma=noise * (0.45 + 1.55 * wear_scale / 1.35),
            dropout_rate_per_field=drop * (0.25 + 1.75 * wear),
            head_switch_lines=head + int(round(4.0 * wear)),
            head_shift_px=max(2, int(round(head_shift * (0.7 + 0.9 * wear)))),
            jitter_line_frac=jitter * (0.45 + 1.55 * wear_scale / 1.35),
            wow_line_frac=wow * (0.45 + 1.55 * wear_scale / 1.35),
            audio_bw_hz=audio_bw,
            audio_noise=audio_noise * (0.35 + 1.65 * wear),
            audio_wow_s=audio_wow * (0.4 + 1.6 * wear),
        )


class VHSVideoStage:
    """Streaming luma/chroma tape response and tape noise."""

    def __init__(self, profile: VHSProfile, fs: int, tx_color: ColorParams):
        self.profile = profile
        self.fs = int(fs)
        self.tx_color = tx_color
        self.luma_sos = signal.butter(
            4,
            min(profile.luma_cutoff_hz, 0.46 * self.fs),
            btype="low",
            fs=self.fs,
            output="sos",
        )
        self.luma_zi = np.zeros((self.luma_sos.shape[0], 2), dtype=np.float64)
        self.mono = tx_color.fsc <= 0.0
        self.chroma_sos = None
        self.chroma_zi = None
        if self.mono:
            pass
        elif tx_color.is_secam:
            # SECAM is FM chroma with ±500 kHz deviation; a narrow PAL-style
            # bandpass would destroy it.  Keep the full SECAM chroma band.
            lo = max(0.4e6, tx_color.fsc - 0.95e6)
            hi = min(0.475 * self.fs, tx_color.fsc + 0.55e6)
        else:
            fsc = tx_color.fsc
            bw = profile.chroma_bw_hz
            lo = max(0.2e6, fsc - 0.5 * bw)
            hi = min(0.475 * self.fs, fsc + 0.5 * bw)
        if not self.mono:
            self.chroma_sos = signal.butter(
                2, [lo, hi], btype="bandpass", fs=self.fs, output="sos"
            )
            self.chroma_zi = np.zeros(
                (self.chroma_sos.shape[0], 2), dtype=np.float64
            )
        self.rng = np.random.default_rng(0x5EC0 + int(profile.mode != "off"))

    def process(self, comp_full: np.ndarray, comp_luma: np.ndarray):
        n = comp_full.size
        luma, self.luma_zi = signal.sosfilt(
            self.luma_sos, comp_luma.astype(np.float64), zi=self.luma_zi
        )
        noise = self.rng.normal(0.0, self.profile.noise_sigma, n)
        luma_out = luma + noise
        if self.mono:
            full_out = luma + noise
        else:
            chroma_raw = comp_full.astype(np.float64) - comp_luma.astype(
                np.float64
            )
            chroma, self.chroma_zi = signal.sosfilt(
                self.chroma_sos, chroma_raw, zi=self.chroma_zi
            )
            chroma_noise = self.rng.normal(
                0.0, self.profile.noise_sigma * 0.35, n
            )
            full_out = (
                luma
                + chroma * self.profile.saturation
                + chroma_noise
                + noise
            )
        return (
            full_out.astype(np.float32),
            luma_out.astype(np.float32),
        )


class VHSAudioStage:
    """Linear VHS audio track: bandwidth, hiss, wow and dropouts."""

    def __init__(self, profile: VHSProfile, fs_dec: float):
        self.profile = profile
        self.fs = float(fs_dec)
        cutoff = min(profile.audio_bw_hz, 0.42 * self.fs)
        self.sos = signal.butter(4, cutoff, btype="low", fs=self.fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)
        self.rng = np.random.default_rng(0xA0D10)
        self.total = 0
        self.base_delay = 0.0015
        self.wow_depth = profile.audio_wow_s
        self.flutter_depth = 0.00006 * (0.5 + profile.audio_wow_s / 0.0012)
        self.max_delay = int(
            (self.base_delay + self.wow_depth + self.flutter_depth + 0.001) * self.fs
        ) + 8
        self.history = np.zeros(self.max_delay, dtype=np.float64)

    def process(self, audio: np.ndarray) -> np.ndarray:
        n = audio.size
        if n == 0:
            return audio.astype(np.float32)
        x, self.zi = signal.sosfilt(
            self.sos, audio.astype(np.float64), zi=self.zi
        )
        x += self.rng.normal(0.0, self.profile.audio_noise, n)

        # Modulated fractional delay: a light tape wow/flutter.
        t = (self.total + np.arange(n, dtype=np.float64)) / self.fs
        delay = (
            self.base_delay
            + self.wow_depth * np.sin(2.0 * math.pi * 0.65 * t)
            + self.flutter_depth * np.sin(2.0 * math.pi * 6.1 * t)
        ) * self.fs
        buf = np.concatenate([self.history, x])
        read_pos = (self.history.size + np.arange(n, dtype=np.float64)) - delay
        y = np.interp(read_pos, np.arange(buf.size, dtype=np.float64), buf)
        self.history = buf[-self.max_delay:]

        # Sparse tape dropouts.
        count = int(self.rng.poisson(self.profile.dropout_rate_per_field * 0.25 * n / max(1.0, self.fs)))
        if count:
            for _ in range(count):
                length = int(self.rng.uniform(0.004, 0.025) * self.fs)
                if length < 2 or length >= n:
                    continue
                start = int(self.rng.integers(0, n - length))
                fade = np.sin(np.linspace(0.0, math.pi, length)) ** 2
                y[start:start + length] *= (1.0 - 0.92 * fade)

        y = np.tanh(y * 1.08) * 0.95
        self.total += n
        return np.clip(y, -0.98, 0.98).astype(np.float32)
