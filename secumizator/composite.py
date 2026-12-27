"""Composite video generation (the "camera + transmitter" side)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy import signal as sp_signal

from . import gpu
from .standards import BroadcastStandard, ColorParams, ColorSystem

# Composite levels (0..1-ish).
SYNC_LEVEL = 0.0
BLANK_LEVEL = 0.3
WHITE_LEVEL = 1.0
CHROMA_AMP = 0.45
SECAM_AMP = 0.28
BURST_AMP = 0.15


@dataclass
class FrameGeometry:
    fs: int
    std: BroadcastStandard
    frame_samples: int
    line_starts: np.ndarray
    line_ends: np.ndarray
    sync_n: int
    backporch_n: int
    active_n: int
    active_offset: int
    burst_start: int
    burst_n: int
    bp_blank_start: int
    bp_blank_end: int
    f1_start: int
    f2_start: int
    f1_src: np.ndarray
    f2_src: np.ndarray
    x0: np.ndarray
    x1: np.ndarray
    xfrac: np.ndarray

    @property
    def active_line_count(self) -> int:
        return int(self.f1_src.size)


def make_geometry(
    std: BroadcastStandard, fs: int, width: int = 720
) -> FrameGeometry:
    fs = int(fs)
    width = int(width)
    tline = std.line_time
    frame_samples = int(round(std.frame_time * fs))
    starts = np.round(np.arange(std.lines, dtype=np.float64) * tline * fs).astype(np.int64)
    ends = np.round((np.arange(std.lines, dtype=np.float64) + 1.0) * tline * fs).astype(np.int64)
    ends[-1] = frame_samples
    # Clamp in case of a one-sample rounding hiccup.
    starts = np.clip(starts, 0, frame_samples - 1)
    ends = np.clip(ends, 1, frame_samples)

    sync_n = int(round(std.sync_us * 1e-6 * fs))
    backporch_n = int(round(std.backporch_us * 1e-6 * fs))
    active_n = int(round(std.active_us * 1e-6 * fs))
    active_offset = sync_n + backporch_n
    # Keep the active window inside the shortest line.
    min_line = int(np.min(ends - starts))
    if active_offset + active_n > min_line:
        active_n = max(16, min_line - active_offset - 2)

    burst_start = int(round(std.burst_start_us * 1e-6 * fs))
    # The actual burst length depends on the colour subcarrier and is filled
    # in by CompositeGenerator.
    burst_n = 0

    # Back-porch region used for AGC / blanking restoration.  It deliberately
    # avoids the burst (the generator updates this once the burst is known).
    bp_blank_start = sync_n + burst_start + 70
    bp_blank_end = max(bp_blank_start + 4, sync_n + backporch_n - 4)

    f1_start = std.vblank_lines
    if std.interlaced:
        f2_start = int(math.floor(std.lines / 2.0 + std.vblank_lines + 0.5))
        f1_src = np.arange(0, std.active_lines, 2, dtype=np.int64)
        f2_src = np.arange(1, std.active_lines, 2, dtype=np.int64)
    else:
        # Progressive services have one complete picture per frame.
        f2_start = std.vblank_lines
        f1_src = np.arange(0, std.active_lines, dtype=np.int64)
        f2_src = np.empty(0, dtype=np.int64)

    x = np.linspace(0.0, float(width - 1), active_n, dtype=np.float64)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, width - 1)
    x1 = np.clip(x0 + 1, 0, width - 1)
    xfrac = (x - x0).astype(np.float32)

    return FrameGeometry(
        fs=fs,
        std=std,
        frame_samples=frame_samples,
        line_starts=starts,
        line_ends=ends,
        sync_n=sync_n,
        backporch_n=backporch_n,
        active_n=active_n,
        active_offset=active_offset,
        burst_start=burst_start,
        burst_n=burst_n,
        bp_blank_start=bp_blank_start,
        bp_blank_end=bp_blank_end,
        f1_start=f1_start,
        f2_start=f2_start,
        f1_src=f1_src,
        f2_src=f2_src,
        x0=x0,
        x1=x1,
        xfrac=xfrac,
    )


def _interp2d(arr: np.ndarray, src_lines: np.ndarray, geom: FrameGeometry) -> np.ndarray:
    rows = arr[src_lines]
    return rows[:, geom.x0] * (1.0 - geom.xfrac) + rows[:, geom.x1] * geom.xfrac


class CompositeGenerator:
    """Generate baseband composite video for one standard and colour system."""

    def __init__(
        self,
        std: BroadcastStandard,
        color: ColorParams,
        fs: int,
        use_gpu: bool = False,
        crosstalk: float = 0.0,
    ):
        self.std = std
        self.color = color
        self.fs = int(fs)
        self.width = int(std.display_width)
        self.crosstalk = max(0.0, min(100.0, float(crosstalk))) / 100.0
        # Which colour-difference planes are actually used by this system.
        # SECAM/MESECAM only need Y, B-Y, R-Y; PAL/NTSC only need Y, U, V;
        # MONO only needs Y.  Avoid converting/interpolating unused planes.
        self._need_by_ry = bool(self.color.is_secam)
        self._need_uv = bool(
            not self.color.is_secam
            and self.color.system is not ColorSystem.MONO
        )
        detail_tau = 0.7e-6
        detail_a = math.exp(-1.0 / (detail_tau * self.fs))
        self._detail_b = np.asarray([1.0 - detail_a], dtype=np.float64)
        self._detail_a = np.asarray([1.0, -detail_a], dtype=np.float64)
        self.geom = make_geometry(std, fs, self.width)
        if self.color.fsc > 0.0:
            self.burst_n = int(round(std.burst_cycles / self.color.fsc * fs))
        else:
            self.burst_n = 0
        self.geom.burst_n = self.burst_n
        # Recompute the AGC window now that we know the burst length.
        g = self.geom
        g.bp_blank_start = g.sync_n + g.burst_start + self.burst_n + 2
        g.bp_blank_end = max(g.bp_blank_start + 4, g.sync_n + g.backporch_n - 3)

        self.omega = 2.0 * math.pi * self.color.fsc
        self.secam_db = self.color.secam_db
        self.secam_dr = self.color.secam_dr
        self.secam_dev_db = self.color.secam_dev_db
        self.secam_dev_dr = self.color.secam_dev_dr

        # Global line count within the frame determines the PAL switch and
        # SECAM line alternation.
        self._active_indices = []
        g = self.geom
        for field, start, src in ((0, g.f1_start, g.f1_src), (1, g.f2_start, g.f2_src)):
            for l, src_line in enumerate(src):
                self._active_indices.append((field, start + l, l))

        # SECAM needs a small gate at line edges to avoid clicks.
        edge = max(4, int(round(1.0e-6 * fs)))
        gate = np.ones(g.active_n, dtype=np.float32)
        k = min(edge, g.active_n // 2)
        if k > 1:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, k, dtype=np.float32))
            gate[:k] = ramp
            gate[-k:] = ramp[::-1]
        self._secam_gate = gate

        # Vectorised per-field layout, used by the GPU path.  The line order
        # matches ``_active_indices``: all field-1 lines, then all field-2.
        active_lines = np.asarray(
            [
                start + l
                for _field, start, src in (
                    (0, g.f1_start, g.f1_src),
                    (1, g.f2_start, g.f2_src),
                )
                for l in range(src.size)
            ],
            dtype=np.int64,
        )
        active_a0 = g.line_starts[active_lines] + g.active_offset
        self._active_valid = active_a0 + g.active_n <= g.frame_samples
        self._active_a0 = active_a0
        self._active_line_odd = (active_lines & 1).astype(np.uint8)

        mid = int(round(std.lines / 2.0))
        burst_lines = np.asarray(
            [
                line
                for line in range(std.lines)
                if not (line < 3 or mid <= line < mid + 3)
            ],
            dtype=np.int64,
        )
        burst_b0 = g.line_starts[burst_lines] + g.sync_n + g.burst_start
        keep = burst_b0 + self.burst_n <= g.frame_samples
        burst_lines = burst_lines[keep]
        burst_b0 = burst_b0[keep]
        self._burst_line_odd = (burst_lines & 1).astype(np.uint8)
        self._burst_b0 = burst_b0
        self._burst_idx = burst_b0[:, None] + np.arange(
            self.burst_n, dtype=np.int64
        )[None, :]

        sync_idx = g.line_starts[:, None] + np.arange(
            g.sync_n, dtype=np.int64
        )[None, :]
        self._sync_idx = sync_idx
        vsync_mask = np.zeros(g.frame_samples, dtype=bool)
        for line in range(std.lines):
            if line < 3 or mid <= line < mid + 3:
                vsync_mask[g.line_starts[line]:g.line_ends[line]] = True
        self._vsync_mask = vsync_mask

        self.use_gpu = bool(use_gpu and gpu.available())
        self._cp = gpu.cupy() if self.use_gpu else None
        self._gp = None
        self._cs_signal = None
        if self.use_gpu:
            try:
                cp = self._cp
                from cupyx.scipy import signal as cs_signal

                self._cs_signal = cs_signal
                self._gp = {
                    "x0": cp.asarray(g.x0),
                    "x1": cp.asarray(g.x1),
                    "xfrac": cp.asarray(g.xfrac),
                    "f1_src": cp.asarray(g.f1_src),
                    "f2_src": cp.asarray(g.f2_src),
                    "gate": cp.asarray(gate),
                    "active_a0": cp.asarray(active_a0),
                    "active_valid": cp.asarray(self._active_valid),
                    "active_line_odd": cp.asarray(self._active_line_odd),
                    "burst_b0": cp.asarray(burst_b0),
                    "burst_line_odd": cp.asarray(self._burst_line_odd),
                    "burst_idx": cp.asarray(self._burst_idx),
                    "sync_idx": cp.asarray(sync_idx),
                    "vsync_mask": cp.asarray(vsync_mask),
                    "detail_b": cp.asarray(
                        self._detail_b, dtype=cp.float32
                    ),
                    "detail_a": cp.asarray(
                        self._detail_a, dtype=cp.float32
                    ),
                }
                active_idx_np = (
                    active_a0[:, None]
                    + np.arange(g.active_n, dtype=np.int64)[None, :]
                )[self._active_valid]
                self._gp["flat_active_idx"] = cp.asarray(
                    active_idx_np.ravel()
                )
                if self.burst_n > 0:
                    burst_cols = (
                        self._burst_b0[:, None]
                        + np.arange(self.burst_n, dtype=np.float64)[None, :]
                    ) / float(fs)
                    self._gp["burst_phase_base"] = cp.asarray(
                        self.omega * burst_cols
                    )
            except Exception:
                self.use_gpu = False
                self._cp = None
                self._gp = None

    def _yuv_gpu(self, rgb: np.ndarray):
        cp = self._cp
        rgb_f = cp.asarray(rgb, dtype=cp.float32) * cp.float32(1.0 / 255.0)
        r = rgb_f[:, :, 0]
        gg = rgb_f[:, :, 1]
        b = rgb_f[:, :, 2]
        y = 0.299 * r + 0.587 * gg + 0.114 * b
        if self._need_by_ry:
            return y, b - y, r - y
        if self._need_uv:
            return y, 0.492 * (b - y), 0.877 * (r - y)
        return y, None, None

    def _apply_overload_gpu(self, yuv, overload: float):
        cp = self._cp
        y, c1, c2 = yuv
        over = max(0.0, min(1.0, float(overload) / 100.0))
        if over <= 1e-6:
            return y, c1, c2
        y = cp.clip(y * (1.0 + 0.65 * over), 0.0, 1.0)
        chroma_scale = 1.0 - 0.25 * over
        if c1 is not None:
            c1 = c1 * chroma_scale
            c2 = c2 * chroma_scale
        return y, c1, c2

    def _interp2d_gpu(self, arr, src_lines):
        gp = self._gp
        rows = arr[src_lines]
        return (
            rows[:, gp["x0"]] * (1.0 - gp["xfrac"])
            + rows[:, gp["x1"]] * gp["xfrac"]
        )

    def _generate_gpu(
        self,
        rgb: np.ndarray,
        frame_idx: int,
        overload: float,
        rgb_second: Optional[np.ndarray],
    ) -> np.ndarray:
        cp = self._cp
        gp = self._gp
        g = self.geom
        std = self.std
        color = self.color
        fs = self.fs

        first = self._apply_overload_gpu(self._yuv_gpu(rgb), overload)
        if rgb_second is None or rgb_second is rgb:
            second = first
        else:
            second = self._apply_overload_gpu(self._yuv_gpu(rgb_second), overload)

        def prepare(yuv, src_lines):
            y, c1, c2 = yuv
            if c1 is None:
                return self._interp2d_gpu(y, src_lines), None, None
            return (
                self._interp2d_gpu(y, src_lines),
                self._interp2d_gpu(c1, src_lines),
                self._interp2d_gpu(c2, src_lines),
            )

        y1, c11, c12 = prepare(first, gp["f1_src"])
        y2, c21, c22 = prepare(second, gp["f2_src"])
        n = g.active_n
        y_all = cp.concatenate([y1, y2], axis=0)
        if c11 is not None:
            c1_all = cp.concatenate([c11, c21], axis=0)
            c2_all = cp.concatenate([c12, c22], axis=0)
        else:
            c1_all = c2_all = None

        comp = cp.full(g.frame_samples, BLANK_LEVEL, dtype=cp.float32)
        comp[gp["sync_idx"]] = SYNC_LEVEL

        t_frame = frame_idx * std.frame_time
        base_odd = (frame_idx * std.lines) & 1
        line_odd = gp["active_line_odd"] ^ int(base_odd)
        active = BLANK_LEVEL + 0.7 * y_all
        valid = gp["active_valid"]
        active_sel = active[valid]
        flat_idx = gp["flat_active_idx"]

        if color.is_secam:
            m = cp.where(
                line_odd[:, None] == 0,
                1.5 * c1_all,
                -1.9 * c2_all,
            )
            if self.crosstalk > 0.0:
                # Luma detail leaks into the SECAM FM chroma, producing
                # false colour on textured/low-saturation areas.
                y_lag = self._cs_signal.lfilter(
                    gp["detail_b"], gp["detail_a"], y_all, axis=1
                )
                hp_y = y_all - y_lag
                gate = 0.3 + 0.7 / (1.0 + 2.5 * cp.abs(m))
                m = m + cp.float32(self.crosstalk * 0.55) * hp_y * gate
            m = cp.clip(m, -1.2, 1.2).astype(cp.float32)
            center = cp.where(
                line_odd == 0,
                cp.float32(self.secam_db),
                cp.float32(self.secam_dr),
            )
            deviation = cp.where(
                line_odd == 0,
                cp.float32(self.secam_dev_db),
                cp.float32(self.secam_dev_dr),
            )
            inst = center[:, None] + deviation[:, None] * m
            phase = cp.cumsum(inst, axis=1, dtype=cp.float32) * cp.float32(
                2.0 * math.pi / fs
            )
            chroma = cp.float32(SECAM_AMP) * cp.cos(phase)
            chroma *= gp["gate"][None, :]
            values = (active_sel + chroma[valid]).astype(cp.float32)
        elif color.system is ColorSystem.MONO:
            values = active_sel.astype(cp.float32)
        else:
            a0 = gp["active_a0"][:, None]
            t_abs = t_frame + (
                a0 + cp.arange(n, dtype=cp.float64)[None, :]
            ) / fs
            ph = self.omega * t_abs
            v_term = c2_all.astype(cp.float64) * cp.cos(ph)
            if color.system is ColorSystem.PAL:
                v_sign = cp.where(line_odd == 0, 1.0, -1.0).astype(cp.float64)
                v_term = v_sign[:, None] * v_term
            chroma = cp.float32(CHROMA_AMP) * (
                c1_all.astype(cp.float64) * cp.sin(ph) + v_term
            )
            values = (active_sel + chroma[valid]).astype(cp.float32)
        comp[flat_idx] = values.ravel()

        # Back-porch colour burst / SECAM identification.
        if self.burst_n <= 0:
            comp[gp["vsync_mask"]] = SYNC_LEVEL
            cp.clip(comp, -0.05, 1.35, out=comp)
            return comp
        burst_odd = gp["burst_line_odd"] ^ int(base_odd)
        ph = cp.float64(self.omega * t_frame) + gp["burst_phase_base"]
        system = color.system
        if system is ColorSystem.PAL:
            phase = cp.radians(135.0 + 90.0 * burst_odd.astype(cp.float64))
            amp = cp.float32(BURST_AMP)
        elif system is ColorSystem.NTSC:
            phase = cp.full(burst_odd.shape, math.pi, dtype=cp.float64)
            amp = cp.float32(BURST_AMP)
        elif system is ColorSystem.MESECAM:
            phase = cp.radians(135.0 + 90.0 * burst_odd.astype(cp.float64))
            amp = cp.float32(0.12)
        else:
            phase = cp.zeros(burst_odd.shape, dtype=cp.float64)
            amp = cp.float32(0.07)
        burst = amp * cp.cos(ph + phase[:, None]).astype(cp.float32)
        comp[gp["burst_idx"].ravel()] += burst.ravel()

        comp[gp["vsync_mask"]] = SYNC_LEVEL
        cp.clip(comp, -0.05, 1.35, out=comp)
        return comp

    def _yuv(self, rgb: np.ndarray):
        rgb_f = rgb.astype(np.float32) * (1.0 / 255.0)
        r = rgb_f[:, :, 0]
        gg = rgb_f[:, :, 1]
        b = rgb_f[:, :, 2]
        y = 0.299 * r + 0.587 * gg + 0.114 * b
        by = b - y
        ry = r - y
        u = 0.492 * by
        v = 0.877 * ry
        return y, by, ry, u, v

    @staticmethod
    def _apply_overload(yuv, overload: float):
        y, by, ry, u, v = yuv
        over = max(0.0, min(1.0, float(overload) / 100.0))
        if over <= 1e-6:
            return y, by, ry, u, v
        # Luma gain/white clip plus a little chroma desaturation.  Keeping
        # the nonlinearity out of the colour subcarrier avoids the "digital
        # rainbow" look of clipping the composite as a whole.
        y = np.clip(y * (1.0 + 0.65 * over), 0.0, 1.0)
        chroma_scale = 1.0 - 0.25 * over
        u = u * chroma_scale
        v = v * chroma_scale
        by = by * chroma_scale
        ry = ry * chroma_scale
        return y, by, ry, u, v

    def generate(
        self,
        rgb: np.ndarray,
        frame_idx: int,
        overload: float = 0.0,
        rgb_second: Optional[np.ndarray] = None,
        return_gpu: bool = False,
    ) -> np.ndarray:
        g = self.geom
        std = self.std
        fs = self.fs
        if rgb.shape[0] != std.active_lines or rgb.shape[1] != self.width:
            raise ValueError(
                f"Expected a {self.width}x{std.active_lines} source frame, got "
                f"{rgb.shape[1]}x{rgb.shape[0]}"
            )
        if rgb_second is None:
            rgb_second = rgb
        elif (
            rgb_second.shape[0] != std.active_lines
            or rgb_second.shape[1] != self.width
        ):
            raise ValueError(
                f"Expected a {self.width}x{std.active_lines} second field frame, "
                f"got {rgb_second.shape[1]}x{rgb_second.shape[0]}"
            )

        if self.use_gpu:
            out = self._generate_gpu(rgb, frame_idx, overload, rgb_second)
            return out if return_gpu else self._cp.asnumpy(out)

        # Field 1 may come from source frame t, field 2 from source frame
        # t + field_time.  This preserves 50p/60p motion instead of forming
        # both fields from the same 25p image.
        first = self._apply_overload(self._yuv(rgb), overload)
        second = first if rgb_second is rgb else self._apply_overload(self._yuv(rgb_second), overload)

        def prepare(yuv, src_lines):
            y, by, ry, u, v = yuv
            return (
                _interp2d(y, src_lines, g),
                _interp2d(by, src_lines, g),
                _interp2d(ry, src_lines, g),
                _interp2d(u, src_lines, g),
                _interp2d(v, src_lines, g),
            )

        # Interpolate all active lines of both fields in one vector operation.
        y1, by1, ry1, u1, v1 = prepare(first, g.f1_src)
        y2, by2, ry2, u2, v2 = prepare(second, g.f2_src)
        detail1 = detail2 = None
        if self.color.is_secam and self.crosstalk > 0.0:
            detail1 = y1 - sp_signal.lfilter(
                self._detail_b, self._detail_a, y1, axis=1
            )
            detail2 = y2 - sp_signal.lfilter(
                self._detail_b, self._detail_a, y2, axis=1
            )

        comp = np.full(g.frame_samples, BLANK_LEVEL, dtype=np.float32)
        t_frame = frame_idx * std.frame_time
        base_line = frame_idx * std.lines

        # Horizontal sync / blanking for every line.
        for line in range(std.lines):
            s = int(g.line_starts[line])
            e = int(g.line_ends[line])
            comp[s:s + g.sync_n] = SYNC_LEVEL
            # A very simple vertical sync: broad black pulses at the field
            # boundaries.  The active picture is unaffected, but a receiver
            # that loses lock sees a plausible sync waveform.
            if line < 3 or int(round(std.lines / 2.0)) <= line < int(round(std.lines / 2.0)) + 3:
                comp[s:e] = SYNC_LEVEL

        # Active lines and colour modulation.
        for field, frame_line, field_line in self._active_indices:
            s = int(g.line_starts[frame_line])
            a0 = s + g.active_offset
            a1 = a0 + g.active_n
            if a1 > g.frame_samples:
                continue
            if field == 0:
                ysrc, bysrc, rysrc, usrc, vsrc = y1, by1, ry1, u1, v1
            else:
                ysrc, bysrc, rysrc, usrc, vsrc = y2, by2, ry2, u2, v2
            yl = ysrc[field_line]
            ul = usrc[field_line]
            vl = vsrc[field_line]
            by_l = bysrc[field_line]
            ry_l = rysrc[field_line]

            global_line = base_line + frame_line
            t_abs = t_frame + (a0 + np.arange(g.active_n, dtype=np.float64)) / fs
            active = BLANK_LEVEL + 0.7 * yl

            if self.color.is_secam:
                if (global_line & 1) == 0:
                    m = 1.5 * by_l
                    f_center = self.secam_db
                    deviation = self.secam_dev_db
                else:
                    m = -1.9 * ry_l
                    f_center = self.secam_dr
                    deviation = self.secam_dev_dr
                if detail1 is not None:
                    detail = detail1 if field == 0 else detail2
                    gate = 0.3 + 0.7 / (1.0 + 2.5 * np.abs(m))
                    m = m + self.crosstalk * 0.55 * detail[field_line] * gate
                m = np.clip(m, -1.2, 1.2).astype(np.float64)
                inst = f_center + deviation * m
                phase = 2.0 * math.pi * np.cumsum(inst) / fs
                chroma = SECAM_AMP * np.cos(phase).astype(np.float32)
                chroma *= self._secam_gate
                comp[a0:a1] = active + chroma
            elif self.color.system is ColorSystem.MONO:
                comp[a0:a1] = active
            else:
                ph = self.omega * t_abs
                v_sign = 1.0
                if self.color.system is ColorSystem.PAL and (global_line & 1):
                    v_sign = -1.0
                chroma = CHROMA_AMP * (
                    ul.astype(np.float64) * np.sin(ph)
                    + v_sign * vl.astype(np.float64) * np.cos(ph)
                )
                comp[a0:a1] = active + chroma.astype(np.float32)

        # Back-porch colour burst / SECAM identification.
        if self.burst_n <= 0:
            np.clip(comp, -0.05, 1.35, out=comp)
            return comp
        for line in range(std.lines):
            s = int(g.line_starts[line])
            b0 = s + g.sync_n + g.burst_start
            b1 = b0 + self.burst_n
            if b1 > g.frame_samples:
                continue
            if line < 3 or int(round(std.lines / 2.0)) <= line < int(round(std.lines / 2.0)) + 3:
                continue
            global_line = base_line + line
            tb = t_frame + (b0 + np.arange(self.burst_n, dtype=np.float64)) / fs
            ph = self.omega * tb
            if self.color.system is ColorSystem.PAL:
                burst_phase = math.radians(135.0 + (90.0 if (global_line & 1) else 0.0))
                amp = BURST_AMP
            elif self.color.system is ColorSystem.NTSC:
                burst_phase = math.radians(180.0)
                amp = BURST_AMP
            elif self.color.system is ColorSystem.MESECAM:
                # MESECAM is a PAL-compatible colour-under variant of SECAM:
                # keep the SECAM FM chroma, but provide a PAL-like burst.
                burst_phase = math.radians(135.0 + (90.0 if (global_line & 1) else 0.0))
                amp = 0.12
            else:
                # SECAM has no standard colour burst, but the identification
                # signal is a useful "pilot" for a mismatched PAL receiver.
                burst_phase = 0.0
                amp = 0.07
            comp[b0:b1] += amp * np.cos(ph + burst_phase).astype(np.float32)

        np.clip(comp, -0.05, 1.35, out=comp)
        return comp
