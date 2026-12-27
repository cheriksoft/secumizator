"""Receiver: IF filtering, synchronous detection, colour decoding and audio."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from scipy import fft as sp_fft, signal

from . import gpu
from .composite import BLANK_LEVEL, FrameGeometry, make_geometry
from .settings import RenderSettings
from .standards import ColorSystem
from .vhs import VHSProfile


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _sos_state(sos: np.ndarray) -> np.ndarray:
    return np.zeros((sos.shape[0], 2), dtype=np.float64)


def _resample_rows(a: np.ndarray, out_w: int = 720) -> np.ndarray:
    rows, n = a.shape
    if n == out_w:
        return a.astype(np.float32, copy=False)
    x_old = np.arange(n, dtype=np.float64)
    x_new = np.linspace(0.0, n - 1.0, out_w, dtype=np.float64)
    out = np.empty((rows, out_w), dtype=np.float32)
    for i in range(rows):
        out[i] = np.interp(x_new, x_old, a[i])
    return out


def _lowpass_mask(n: int, fs: int, cutoff: float, rolloff: float, order: int = 4) -> np.ndarray:
    # Full FFT grid: the colour signals are complex and therefore need a
    # two-sided low-pass mask.
    f = np.fft.fftfreq(n, d=1.0 / fs)
    mask = 1.0 / np.sqrt(1.0 + (np.abs(f) / max(cutoff, 1.0)) ** (2 * order))
    return mask.astype(np.float32)


def _take_or_blank(
    buf: np.ndarray,
    buf_start: int,
    idx: np.ndarray,
    fill: float = BLANK_LEVEL,
) -> np.ndarray:
    rel = idx - int(buf_start)
    # Fast path: line windows are contiguous and increasing, so checking the
    # two corners proves that every sample is inside the buffer.  Most fields
    # take this path; the masked fallback only runs at the buffer boundaries.
    if idx.size and rel[0, 0] >= 0 and rel[-1, -1] < buf.size:
        return np.asarray(buf[rel], dtype=np.float32)
    out = np.full(idx.shape, fill, dtype=np.float32)
    valid = (rel >= 0) & (rel < buf.size)
    if np.any(valid):
        out[valid] = buf[rel[valid]]
    return out


def _take_or_blank_gpu(
    buf,
    buf_start: int,
    idx,
    fill: float = BLANK_LEVEL,
):
    """CuPy version of :func:`_take_or_blank` for the GPU field decoder."""
    cp = gpu.cupy()
    rel = idx - int(buf_start)
    if idx.size and rel[0, 0] >= 0 and rel[-1, -1] < buf.size:
        return cp.take(buf, rel)
    flat = rel.ravel()
    valid = (flat >= 0) & (flat < buf.size)
    vals = cp.take(buf, cp.clip(flat, 0, buf.size - 1))
    vals = cp.where(valid, vals, cp.float32(fill))
    return vals.reshape(idx.shape)


# ---------------------------------------------------------------------------
# IF / video front end
# ---------------------------------------------------------------------------
class ReceiverFrontEnd:
    """Mix the IQ down with a possibly detuned LO and detect the video."""

    def __init__(self, settings: RenderSettings, fs: int):
        self.settings = settings
        self.fs = int(fs)
        self.rx_std = settings.rx_std_obj
        self.rx_color = settings.rx_color_obj
        self.use_cuda = bool(settings.use_cuda)
        self.offset = settings.freq_offset_hz
        self.bandwidth = max(5.0, float(settings.bandwidth))

        cutoff = self.rx_std.video_bw_mhz * 1e6 * self.bandwidth / 100.0
        cutoff = max(0.35e6, min(cutoff, 0.46 * self.fs))
        self.video_sos = signal.butter(4, cutoff, btype="low", fs=self.fs, output="sos")
        self.video_zi = _sos_state(self.video_sos)

        # Luma channel: remove the colour subcarrier and limit the bandwidth.
        fm_into_quadrature = bool(
            settings.tx_color_obj.is_secam
            and self.rx_color.system in (ColorSystem.PAL, ColorSystem.NTSC)
        )

        def luma_notch_filter(lo: float, hi: float, order: int):
            if hi <= lo + 0.05e6:
                # Receiver's expected chroma lies above the available IQ
                # bandwidth (very different TX/RX line standards): bypass.
                return np.array(
                    [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64
                )
            return signal.butter(
                order, [lo, hi], btype="bandstop", fs=self.fs, output="sos"
            )

        if self.rx_color.is_secam:
            lo = max(0.4e6, 3.55e6)
            hi = min(0.46 * self.fs, 4.95e6)
            self.luma_notch = luma_notch_filter(lo, hi, 2)
            luma_cut = 3.65e6
        elif fm_into_quadrature:
            # A PAL/NTSC notch centred on its own burst misses much of the
            # SECAM FM chroma (Db/Dr carriers and deviation).  Use a deeper,
            # wider luminance notch so the picture stays sharp and clean.
            lo = max(0.4e6, 3.90e6)
            hi = min(0.47 * self.fs, 4.72e6)
            self.luma_notch = luma_notch_filter(lo, hi, 4)
            luma_cut = min(
                self.rx_std.video_bw_mhz * 1e6 * 0.95,
                4.45e6,
                max(2.8e6, self.rx_color.fsc * 0.98),
            )
        else:
            fsc = self.rx_color.fsc
            bw = max(0.45e6, fsc / 5.0)
            lo = max(0.2e6, fsc - 0.5 * bw)
            hi = min(0.475 * self.fs, fsc + 0.5 * bw)
            self.luma_notch = luma_notch_filter(lo, hi, 2)
            luma_cut = min(
                self.rx_std.video_bw_mhz * 1e6 * 0.95,
                4.45e6,
                max(2.8e6, fsc * 0.98),
            )
        luma_cut = max(1.0e6, min(luma_cut, 0.46 * self.fs))
        self.luma_sos = signal.butter(4, luma_cut, btype="low", fs=self.fs, output="sos")
        self.luma_zi = _sos_state(self.luma_notch)
        self.luma_lp_zi = _sos_state(self.luma_sos)

        self.mixer_phase = 0.0
        self.n_processed = 0

        self.use_gpu = bool(settings.use_cuda and gpu.available())
        self._cs_signal = None
        self._video_sos_gpu = None
        self._luma_notch_gpu = None
        self._luma_sos_gpu = None
        self._video_zi_gpu = None
        self._luma_zi_gpu = None
        self._luma_lp_zi_gpu = None
        if self.use_gpu:
            try:
                from cupyx.scipy import signal as cs_signal

                cp = gpu.cupy()
                self._cs_signal = cs_signal
                self._video_sos_gpu = cp.asarray(
                    self.video_sos, dtype=cp.float32
                )
                self._luma_notch_gpu = cp.asarray(
                    self.luma_notch, dtype=cp.float32
                )
                self._luma_sos_gpu = cp.asarray(
                    self.luma_sos, dtype=cp.float32
                )
                # cupyx uses SciPy's (n_sections, 4) state layout for 1-D input.
                # Float32 avoids promoting the multi-megasample IQ chunk to
                # float64, which is much slower on consumer GPUs.
                self._video_zi_gpu = cp.zeros(
                    (self.video_sos.shape[0], 4), dtype=cp.float32
                )
                self._luma_zi_gpu = cp.zeros(
                    (self.luma_notch.shape[0], 4), dtype=cp.float32
                )
                self._luma_lp_zi_gpu = cp.zeros(
                    (self.luma_sos.shape[0], 4), dtype=cp.float32
                )
            except Exception:
                self.use_gpu = False
                self._cs_signal = None

    def process_chunk(
        self,
        iq: np.ndarray,
        start_sample: int,
        gpu_output: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = iq.size
        if self.use_gpu:
            cp = gpu.cupy()
            if isinstance(iq, cp.ndarray):
                x = iq.astype(cp.complex64, copy=False)
            else:
                x = cp.asarray(iq, dtype=cp.complex64)
            if self.offset != 0.0:
                phase = self.mixer_phase + (
                    2.0 * math.pi * self.offset / self.fs
                ) * cp.arange(n, dtype=cp.float64)
                x = (x * cp.exp(-1j * phase)).astype(cp.complex64)
                self.mixer_phase = float(
                    (self.mixer_phase + 2.0 * math.pi * self.offset * n / self.fs)
                    % (2.0 * math.pi)
                )
            # Keep the IQ on the GPU for the audio decoder; transferring it
            # back to the host and up again was a major bottleneck.
            iq_shift = x

            rf = x.real.astype(cp.float32)
            comp_full, self._video_zi_gpu = self._cs_signal.sosfilt(
                self._video_sos_gpu, rf, zi=self._video_zi_gpu
            )
            comp_full = comp_full.astype(cp.float32)
            if self.rx_std.negative_modulation:
                # Negative vision modulation: sync is the maximum carrier.  A
                # synchronous detector recovers an inverted picture; restore
                # the composite polarity before AGC and colour decoding.
                comp_full = 1.0 - comp_full

            notched, self._luma_zi_gpu = self._cs_signal.sosfilt(
                self._luma_notch_gpu, comp_full, zi=self._luma_zi_gpu
            )
            comp_luma, self._luma_lp_zi_gpu = self._cs_signal.sosfilt(
                self._luma_sos_gpu, notched, zi=self._luma_lp_zi_gpu
            )
            self.n_processed += n
            if gpu_output:
                return comp_full, comp_luma, iq_shift
            return (
                cp.asnumpy(comp_full),
                cp.asnumpy(comp_luma),
                iq_shift,
            )

        if not isinstance(iq, np.ndarray) and hasattr(iq, "get"):
            iq = iq.get()
        if self.offset != 0.0:
            phase = self.mixer_phase + (2.0 * math.pi * self.offset / self.fs) * np.arange(n, dtype=np.float64)
            iq_shift = (iq * np.exp(-1j * phase)).astype(np.complex64)
            self.mixer_phase = float(
                (self.mixer_phase + 2.0 * math.pi * self.offset * n / self.fs) % (2.0 * math.pi)
            )
        else:
            iq_shift = np.asarray(iq, dtype=np.complex64)

        rf = np.real(iq_shift).astype(np.float32)
        comp_full, self.video_zi = signal.sosfilt(
            self.video_sos, rf, zi=self.video_zi
        )
        comp_full = comp_full.astype(np.float32)
        if self.rx_std.negative_modulation:
            # Negative vision modulation: sync is the maximum carrier.  A
            # synchronous detector recovers an inverted picture; restore the
            # composite polarity before AGC and colour decoding.
            comp_full = 1.0 - comp_full

        notched, self.luma_zi = signal.sosfilt(
            self.luma_notch, comp_full, zi=self.luma_zi
        )
        comp_luma, self.luma_lp_zi = signal.sosfilt(
            self.luma_sos, notched, zi=self.luma_lp_zi
        )
        self.n_processed += n
        return comp_full.astype(np.float32), comp_luma.astype(np.float32), iq_shift


# ---------------------------------------------------------------------------
# Video decoder
# ---------------------------------------------------------------------------
class VideoDecoder:
    """Decode composite samples into deinterlaced, frame-doubled RGB frames."""

    def __init__(
        self,
        settings: RenderSettings,
        fs: int,
        time_offset: float = 0.0,
    ):
        self.settings = settings
        self.fs = int(fs)
        self.rx_std = settings.rx_std_obj
        self.tx_color = settings.tx_color_obj
        self.rx_color = settings.rx_color_obj
        # FM SECAM chroma fed into a PAL/NTSC quadrature decoder cannot lock:
        # a real colour killer rejects most of it.  Keep a weak, vertically
        # smoothed residual false colour, leaving luminance intact.
        self._fm_into_quadrature = bool(
            self.tx_color.is_secam
            and self.rx_color.system in (ColorSystem.PAL, ColorSystem.NTSC)
        )
        self.time_offset = float(time_offset)
        self.field_rate = self.rx_std.field_rate
        self.out_w = int(self.rx_std.display_width)
        self.geom: FrameGeometry = make_geometry(
            self.rx_std, self.fs, self.out_w
        )
        if self.rx_color.fsc > 0.0:
            self.geom.burst_n = int(
                round(self.rx_std.burst_cycles / self.rx_color.fsc * self.fs)
            )
        else:
            self.geom.burst_n = 0
        self.geom.bp_blank_start = (
            self.geom.sync_n + self.geom.burst_start + self.geom.burst_n + 2
        )
        self.geom.bp_blank_end = max(
            self.geom.bp_blank_start + 4,
            self.geom.sync_n + self.geom.backporch_n - 3,
        )
        self.seg_len = self.geom.active_offset + self.geom.active_n
        self.burst_n = self.geom.burst_n
        self.vhs = VHSProfile.from_settings(settings)

        # SECAM FM chroma has a characteristic slow trailing transient on
        # vertical colour edges ("flares").  A one-pole lag subtracted from
        # the chroma gives an adjustable overshoot of the new colour.
        self.secam_flare = max(
            0.0, min(100.0, float(settings.secam_flare))
        ) / 100.0
        flare_tau = 2.2e-6
        flare_a = math.exp(-1.0 / (flare_tau * self.fs))
        self._flare_b = np.asarray([1.0 - flare_a], dtype=np.float64)
        self._flare_a = np.asarray([1.0, -flare_a], dtype=np.float64)
        self.secam_crosstalk = max(
            0.0, min(100.0, float(settings.secam_crosstalk))
        ) / 100.0
        detail_tau = 0.7e-6
        detail_a = math.exp(-1.0 / (detail_tau * self.fs))
        self._detail_b = np.asarray([1.0 - detail_a], dtype=np.float64)
        self._detail_a = np.asarray([1.0, -detail_a], dtype=np.float64)
        # Precomputed 720-pixel resampling of the native active line.
        n = self.geom.active_n
        x = np.linspace(0.0, n - 1.0, self.out_w, dtype=np.float64)
        x0 = np.clip(np.floor(x).astype(np.int64), 0, n - 1)
        self._r_x0 = x0
        self._r_x1 = np.clip(x0 + 1, 0, n - 1)
        self._r_frac = (x - x0).astype(np.float32)

        self.chroma_mask = _lowpass_mask(
            self.geom.active_n, self.fs, 1.15e6, 0.5e6, order=4
        )
        self.secam_mask = _lowpass_mask(
            self.geom.active_n, self.fs, 0.62e6, 0.28e6, order=4
        )
        self.secam_prev_u = np.zeros(self.geom.active_n, dtype=np.float32)
        self.secam_prev_v = np.zeros(self.geom.active_n, dtype=np.float32)

        self.use_gpu = bool(settings.use_cuda and gpu.available())
        self._cp = gpu.cupy() if self.use_gpu else None
        self._chroma_mask_gpu = None
        self._secam_mask_gpu = None
        self._cs_signal = None
        self._flare_b_gpu = None
        self._flare_a_gpu = None
        self._detail_b_gpu = None
        self._detail_a_gpu = None
        if self.use_gpu:
            try:
                from cupyx.scipy import signal as cs_signal

                self._cs_signal = cs_signal
                self._chroma_mask_gpu = self._cp.asarray(self.chroma_mask)
                self._secam_mask_gpu = self._cp.asarray(self.secam_mask)
                self._flare_b_gpu = self._cp.asarray(
                    self._flare_b, dtype=self._cp.float32
                )
                self._flare_a_gpu = self._cp.asarray(
                    self._flare_a, dtype=self._cp.float32
                )
                self._detail_b_gpu = self._cp.asarray(
                    self._detail_b, dtype=self._cp.float32
                )
                self._detail_a_gpu = self._cp.asarray(
                    self._detail_a, dtype=self._cp.float32
                )
            except Exception:
                self.use_gpu = False
                self._cp = None

        # Static per-line timing constants; the per-field wobble/jitter is
        # added on top of these in _decode_fields_gpu.
        L_field = self.rx_std.field_active_lines
        _lines = np.arange(L_field, dtype=np.float64)
        _vblank = float(self.rx_std.vblank_lines)
        self._line_time_even = (_vblank + _lines) * self.rx_std.line_time
        self._line_time_odd = (
            self._line_time_even + 0.5 * self.rx_std.line_time
            if self.rx_std.interlaced
            else self._line_time_even
        )
        self._line_no_even = _vblank + _lines
        self._line_no_odd = self._line_no_even + (
            0.5 if self.rx_std.interlaced else 0.0
        )
        # Decode several fields per GPU batch to amortise synchronisation and
        # small CPU-side AGC/line-layout work.
        self._decode_batch = 8
        self._secam_col_gpu = None

        # Full GPU field decoding is used unless the VHS stage needs the
        # composite signal on the CPU.  Without VHS, the receiver front end
        # can hand the field decoder GPU buffers directly.
        self.use_gpu_fields = bool(self.use_gpu and self.vhs is None)
        self._gpu_seg_range = None
        self._gpu_active_range = None
        self._r_x0_gpu = None
        self._r_x1_gpu = None
        self._r_frac_gpu = None
        self._secam_prev_u_gpu = None
        self._secam_prev_v_gpu = None
        if self.use_gpu_fields:
            try:
                cp = self._cp
                self._gpu_seg_range = cp.arange(self.seg_len, dtype=cp.int64)
                self._gpu_active_range = cp.arange(n, dtype=cp.float64)
                self._r_x0_gpu = cp.asarray(self._r_x0)
                self._r_x1_gpu = cp.asarray(self._r_x1)
                self._r_frac_gpu = cp.asarray(self._r_frac)
                self._secam_prev_u_gpu = cp.zeros(n, dtype=cp.float32)
                self._secam_prev_v_gpu = cp.zeros(n, dtype=cp.float32)
                if self.rx_color.is_secam:
                    col_j = (
                        float(self.geom.active_offset)
                        + np.arange(n, dtype=np.float64)
                    ) / float(self.fs)
                    c_db = np.exp(
                        -1j * 2.0 * math.pi * self.rx_color.secam_db * col_j
                    ).astype(np.complex64)
                    c_dr = np.exp(
                        -1j * 2.0 * math.pi * self.rx_color.secam_dr * col_j
                    ).astype(np.complex64)
                    self._secam_col_gpu = cp.asarray(
                        np.stack([c_db, c_dr], axis=0)
                    )
            except Exception:
                self.use_gpu_fields = False

        self.buf_full: Optional[np.ndarray] = None
        self.buf_luma: Optional[np.ndarray] = None
        self.buf_start = 0
        self.next_field = int(math.ceil(self.time_offset * self.field_rate - 1e-9))
        self.next_field = max(0, self.next_field)
        self._jitter_rng_seed = int(settings.seed)

    # -- buffer management -------------------------------------------------
    def feed(
        self,
        comp_full: np.ndarray,
        comp_luma: np.ndarray,
        start_sample: int,
    ) -> List[Tuple[int, np.ndarray]]:
        if self.use_gpu_fields:
            return self._feed_gpu(comp_full, comp_luma, start_sample)
        start_sample = int(start_sample)
        if self.buf_full is None:
            self.buf_full = np.asarray(comp_full, dtype=np.float32).copy()
            self.buf_luma = np.asarray(comp_luma, dtype=np.float32).copy()
            self.buf_start = start_sample
        else:
            if start_sample != self.buf_start + self.buf_full.size:
                # This should not happen in normal streaming; handle gracefully
                # by resetting if the gap is large.
                if start_sample > self.buf_start + self.buf_full.size:
                    gap = start_sample - (self.buf_start + self.buf_full.size)
                    self.buf_full = np.concatenate(
                        [self.buf_full, np.full(gap, BLANK_LEVEL, dtype=np.float32)]
                    )
                    self.buf_luma = np.concatenate(
                        [self.buf_luma, np.full(gap, BLANK_LEVEL, dtype=np.float32)]
                    )
            self.buf_full = np.concatenate(
                [self.buf_full, np.asarray(comp_full, dtype=np.float32)]
            )
            self.buf_luma = np.concatenate(
                [self.buf_luma, np.asarray(comp_luma, dtype=np.float32)]
            )
        return self._decode_ready()

    def _feed_gpu(
        self,
        comp_full,
        comp_luma,
        start_sample: int,
    ) -> List[Tuple[int, np.ndarray]]:
        cp = self._cp
        full = (
            comp_full
            if isinstance(comp_full, cp.ndarray)
            else cp.asarray(comp_full, dtype=cp.float32)
        )
        luma = (
            comp_luma
            if isinstance(comp_luma, cp.ndarray)
            else cp.asarray(comp_luma, dtype=cp.float32)
        )
        start_sample = int(start_sample)
        if self.buf_full is None:
            self.buf_full = full.copy()
            self.buf_luma = luma.copy()
            self.buf_start = start_sample
        else:
            if start_sample > self.buf_start + self.buf_full.size:
                gap = start_sample - (self.buf_start + self.buf_full.size)
                pad = cp.full(gap, BLANK_LEVEL, dtype=cp.float32)
                self.buf_full = cp.concatenate([self.buf_full, pad])
                self.buf_luma = cp.concatenate([self.buf_luma, pad])
            self.buf_full = cp.concatenate([self.buf_full, full])
            self.buf_luma = cp.concatenate([self.buf_luma, luma])
        return self._decode_ready()

    def flush(self, end_sample: int) -> List[Tuple[int, np.ndarray]]:
        """Decode all fields that begin before ``end_sample`` (relative)."""
        if self.buf_full is None:
            return []
        end_time = self.time_offset + float(end_sample) / self.fs
        out: List[Tuple[int, np.ndarray]] = []
        guard = 0
        while (
            self.next_field / self.field_rate < end_time - 1e-9
            and guard < 1000000
        ):
            ready: List[int] = []
            while (
                len(ready) < self._decode_batch
                and self.next_field / self.field_rate < end_time - 1e-9
            ):
                ready.append(self.next_field)
                self.next_field += 1
                guard += 1
            if not ready:
                break
            if self.use_gpu_fields:
                frames = self._decode_fields_gpu(ready)
                out.extend(zip(ready, frames))
            else:
                for field_idx in ready:
                    out.append((field_idx, self._decode_field(field_idx)))
        self._trim()
        return out

    def _decode_ready(self) -> List[Tuple[int, np.ndarray]]:
        out: List[Tuple[int, np.ndarray]] = []
        if self.buf_full is None:
            return out
        buf_end = self.buf_start + self.buf_full.size
        guard = 0
        while guard < 100000:
            guard += 1
            ready: List[int] = []
            while len(ready) < self._decode_batch:
                field_start = self.next_field / self.field_rate
                field_end_sample = int(
                    math.floor(
                        (field_start + self.rx_std.field_time - self.time_offset)
                        * self.fs
                    )
                )
                if field_end_sample > buf_end:
                    break
                ready.append(self.next_field)
                self.next_field += 1
            if not ready:
                break
            if self.use_gpu_fields:
                frames = self._decode_fields_gpu(ready)
                out.extend(zip(ready, frames))
            else:
                for field_idx in ready:
                    out.append((field_idx, self._decode_field(field_idx)))
        self._trim()
        return out

    def _trim(self) -> None:
        if self.buf_full is None:
            return
        next_start_sample = (self.next_field / self.field_rate - self.time_offset) * self.fs
        keep_from = int(math.floor(next_start_sample - 0.002 * self.fs))
        k = keep_from - self.buf_start
        if k > 0:
            k = min(k, self.buf_full.size)
            self.buf_full = self.buf_full[k:]
            self.buf_luma = self.buf_luma[k:]
            self.buf_start += k

    # -- field decoding ----------------------------------------------------
    def _decode_field(self, field_idx: int) -> np.ndarray:
        if self.use_gpu_fields:
            return self._decode_field_gpu(field_idx)
        g = self.geom
        std = self.rx_std
        color = self.rx_color
        L = std.field_active_lines
        n = g.active_n
        odd = std.interlaced and (field_idx & 1) != 0
        line_offset = 0.5 if odd else 0.0
        field_start = field_idx / self.field_rate
        global_base = (
            field_idx * (std.lines / 2.0)
            if std.interlaced
            else field_idx * std.lines
        )

        rng = np.random.default_rng(self.settings.seed + field_idx * 7919)
        sync_jitter = max(0.0, float(self.settings.sync_jitter)) / 100.0
        noise_jitter = max(0.0, (25.0 - self.settings.snr_db) / 25.0)
        jitter_frac = sync_jitter * 0.008 + noise_jitter * 0.004
        if self.vhs is not None:
            jitter_frac += self.vhs.jitter_line_frac
        jitter_sigma = jitter_frac * std.line_time * self.fs
        jitter = rng.normal(0.0, jitter_sigma, size=L) if jitter_sigma > 1e-9 else np.zeros(L)

        wow_time = 0.0
        if self.vhs is not None:
            wow_time = (
                self.vhs.wow_line_frac
                * std.line_time
                * math.sin(2.0 * math.pi * 0.65 * field_idx / self.field_rate + 0.6)
            )

        line_starts = np.empty(L, dtype=np.int64)
        line_start_times = np.empty(L, dtype=np.float64)
        global_lines = np.empty(L, dtype=np.float64)
        for l in range(L):
            t_line = field_start + (std.vblank_lines + line_offset + l) * std.line_time + wow_time
            t_line += float(jitter[l]) / self.fs
            line_start_times[l] = t_line
            line_starts[l] = int(round((t_line - self.time_offset) * self.fs))
            global_lines[l] = global_base + std.vblank_lines + line_offset + l

        seg_idx = line_starts[:, None] + np.arange(self.seg_len, dtype=np.int64)[None, :]
        assert self.buf_full is not None and self.buf_luma is not None
        full_seg = _take_or_blank(self.buf_full, self.buf_start, seg_idx, BLANK_LEVEL)
        luma_seg = _take_or_blank(self.buf_luma, self.buf_start, seg_idx, BLANK_LEVEL)

        # AGC / DC restoration from the sync tip and the back porch.
        s0 = min(4, max(1, g.sync_n // 4))
        s1 = max(s0 + 2, g.sync_n - 4)
        sync_level = np.percentile(full_seg[:, s0:s1], 8, axis=1).astype(np.float32)
        blank_level = np.median(
            full_seg[:, g.bp_blank_start:g.bp_blank_end], axis=1
        ).astype(np.float32)
        denom = np.maximum(blank_level - sync_level, 0.025)
        scale = np.clip(0.3 / denom, 0.25, 6.0).astype(np.float32)
        full_norm = (full_seg - sync_level[:, None]) * scale[:, None]
        luma_norm = (luma_seg - sync_level[:, None]) * scale[:, None]

        a0 = g.active_offset
        a1 = a0 + n
        full_a = full_norm[:, a0:a1]
        luma_a = luma_norm[:, a0:a1]
        y = (luma_a - BLANK_LEVEL) * (1.0 / 0.7)
        c = full_a - luma_a
        y = np.clip(y, 0.0, 1.0).astype(np.float32)

        t_active = line_start_times[:, None] + (
            (g.active_offset + np.arange(n, dtype=np.float64))[None, :] / self.fs
        )

        if color.is_secam:
            u, v = self._decode_secam(c, t_active, global_lines)
            if self.secam_crosstalk > 0.0:
                u, v, y = self._apply_secam_crosstalk_cpu(
                    u, v, y, field_idx
                )
        elif color.system is ColorSystem.MONO:
            u = np.zeros_like(y)
            v = np.zeros_like(y)
        else:
            u, v = self._decode_pal_ntsc(c, full_seg, t_active, global_lines, scale)
            u, v = self._quad_mismatch_chroma_cpu(u, v)

        # SECAM FM chroma is very sensitive at the line edges because the
        # transmitter gates the carrier there.  Replace the noisy edge
        # samples with the local colour just inside the line: this removes
        # the digital side fringes without painting a grey border.
        if color.is_secam:
            edge = max(8, int(round(n * 0.022)))
            edge = min(edge, max(2, n // 4))
            u[:, :edge] = np.median(u[:, edge:2 * edge + 1], axis=1, keepdims=True)
            v[:, :edge] = np.median(v[:, edge:2 * edge + 1], axis=1, keepdims=True)
            u[:, -edge:] = np.median(u[:, -2 * edge - 1:-edge], axis=1, keepdims=True)
            v[:, -edge:] = np.median(v[:, -2 * edge - 1:-edge], axis=1, keepdims=True)

        u = np.clip(u, -1.2, 1.2).astype(np.float32)
        v = np.clip(v, -1.2, 1.2).astype(np.float32)
        y720 = self._resample_720(y)
        u720 = self._resample_720(u)
        v720 = self._resample_720(v)

        if self.vhs is not None:
            sat = float(self.vhs.saturation)
            u720 *= sat
            v720 *= sat
            d = int(self.vhs.chroma_delay_px)
            if d > 0:
                u720 = np.concatenate(
                    [np.zeros((L, d), dtype=np.float32), u720[:, :-d]], axis=1
                )
                v720 = np.concatenate(
                    [np.zeros((L, d), dtype=np.float32), v720[:, :-d]], axis=1
                )

        r = y720 + 1.140 * v720
        gg = y720 - 0.395 * u720 - 0.581 * v720
        b = y720 + 2.032 * u720
        rgb = np.stack([r, gg, b], axis=2)
        rgb = np.clip(rgb, 0.0, 1.0)
        rgb8 = (rgb * 255.0 + 0.5).astype(np.uint8)
        if self.vhs is not None:
            rgb8 = self._vhs_field_artifacts(rgb8, rng)
        if std.interlaced:
            return np.repeat(rgb8, 2, axis=0)
        return rgb8

    def _decode_field_gpu(self, field_idx: int) -> np.ndarray:
        return self._decode_fields_gpu([field_idx])[0]

    def _decode_fields_gpu(self, field_indices):
        cp = self._cp
        g = self.geom
        std = self.rx_std
        color = self.rx_color
        L = std.field_active_lines
        n = g.active_n
        sync_jitter = max(0.0, float(self.settings.sync_jitter)) / 100.0
        noise_jitter = max(0.0, (25.0 - self.settings.snr_db) / 25.0)
        jitter_frac = sync_jitter * 0.008 + noise_jitter * 0.004
        if self.vhs is not None:
            jitter_frac += self.vhs.jitter_line_frac
        jitter_sigma = jitter_frac * std.line_time * self.fs
        total_lines = L * len(field_indices)
        line_times = np.empty(total_lines, dtype=np.float64)
        line_starts = np.empty(total_lines, dtype=np.int64)
        global_lines = np.empty(total_lines, dtype=np.float64)
        pos = 0
        for field_idx in field_indices:
            odd = std.interlaced and (field_idx & 1) != 0
            field_start = field_idx / self.field_rate
            base_t = self._line_time_odd if odd else self._line_time_even
            base_line = self._line_no_odd if odd else self._line_no_even
            t_line = field_start + base_t
            if jitter_sigma > 1e-9:
                rng = np.random.default_rng(
                    self.settings.seed + field_idx * 7919
                )
                t_line = t_line + rng.normal(0.0, jitter_sigma, size=L) / self.fs
            if self.vhs is not None:
                wow_time = (
                    self.vhs.wow_line_frac
                    * std.line_time
                    * math.sin(
                        2.0 * math.pi * 0.65 * field_idx / self.field_rate + 0.6
                    )
                )
                t_line = t_line + wow_time
            line_times[pos:pos + L] = t_line
            line_starts[pos:pos + L] = np.rint(
                (t_line - self.time_offset) * self.fs
            ).astype(np.int64)
            global_base = (
                field_idx * (std.lines / 2.0)
                if std.interlaced
                else field_idx * std.lines
            )
            global_lines[pos:pos + L] = global_base + base_line
            pos += L

        seg_idx = cp.asarray(line_starts)[:, None] + self._gpu_seg_range[None, :]
        full_seg = _take_or_blank_gpu(
            self.buf_full, self.buf_start, seg_idx, BLANK_LEVEL
        )
        luma_seg = _take_or_blank_gpu(
            self.buf_luma, self.buf_start, seg_idx, BLANK_LEVEL
        )

        # AGC / DC restoration, all on the GPU: avoids a host synchronisation
        # and two tiny strided copies for every decoded field batch.
        s0 = min(4, max(1, g.sync_n // 4))
        s1 = max(s0 + 2, g.sync_n - 4)
        sync_width = max(1, s1 - s0)
        sync_sorted = cp.sort(full_seg[:, s0:s1], axis=1)
        qpos = 0.08 * (sync_width - 1)
        qlo = int(math.floor(qpos))
        qhi = int(math.ceil(qpos))
        if qlo == qhi:
            sync_level = sync_sorted[:, qlo].astype(cp.float32)
        else:
            qfrac = cp.float32(qpos - qlo)
            sync_level = (
                sync_sorted[:, qlo] * (cp.float32(1.0) - qfrac)
                + sync_sorted[:, qhi] * qfrac
            ).astype(cp.float32)
        blank_start = g.bp_blank_start
        blank_end = g.bp_blank_end
        blank_width = max(1, blank_end - blank_start)
        if blank_end > blank_start:
            blank_sorted = cp.sort(
                full_seg[:, blank_start:blank_end], axis=1
            )
        else:
            blank_sorted = full_seg[:, blank_start:blank_start + 1]
        if blank_width & 1:
            blank_level = blank_sorted[:, blank_width // 2].astype(cp.float32)
        else:
            blank_level = (
                blank_sorted[:, blank_width // 2 - 1]
                + blank_sorted[:, blank_width // 2]
            ) * cp.float32(0.5)
        scale_gpu = cp.clip(
            cp.float32(0.3)
            / cp.maximum(blank_level - sync_level, cp.float32(0.025)),
            cp.float32(0.25),
            cp.float32(6.0),
        )
        sync_gpu = sync_level[:, None]
        scale_col = scale_gpu[:, None]
        full_norm = (full_seg - sync_gpu) * scale_col
        luma_norm = (luma_seg - sync_gpu) * scale_col

        a0 = g.active_offset
        a1 = a0 + n
        full_a = full_norm[:, a0:a1]
        luma_a = luma_norm[:, a0:a1]
        y = (luma_a - cp.float32(BLANK_LEVEL)) * cp.float32(1.0 / 0.7)
        c = full_a - luma_a
        y = cp.clip(y, 0.0, 1.0).astype(cp.float32)

        if color.is_secam:
            u, v = self._decode_secam_field_gpu(c, line_times, global_lines)
            if self.secam_crosstalk > 0.0:
                u, v, y = self._apply_secam_crosstalk_gpu(
                    u, v, y, field_indices
                )
        elif color.system is ColorSystem.MONO:
            u = cp.zeros_like(y)
            v = cp.zeros_like(y)
        else:
            t_active = cp.asarray(line_times, dtype=cp.float64)[:, None] + (
                cp.float64(g.active_offset) + self._gpu_active_range
            )[None, :] / cp.float64(self.fs)
            scale = cp.asnumpy(scale_gpu)
            u, v = self._decode_pal_ntsc_field_gpu(
                c, full_seg, t_active, global_lines, scale, line_times
            )
            u, v = self._quad_mismatch_chroma_gpu(u, v)

        if color.is_secam:
            edge = max(8, int(round(n * 0.022)))
            edge = min(edge, max(2, n // 4))
            w = edge + 1
            edge_vals = cp.concatenate(
                [
                    u[:, edge:2 * edge + 1],
                    v[:, edge:2 * edge + 1],
                    u[:, -2 * edge - 1:-edge],
                    v[:, -2 * edge - 1:-edge],
                ],
                axis=0,
            )
            edge_sorted = cp.sort(edge_vals, axis=1)
            if w & 1:
                edge_med = edge_sorted[:, w // 2]
            else:
                edge_med = (
                    edge_sorted[:, w // 2 - 1]
                    + edge_sorted[:, w // 2]
                ) * cp.float32(0.5)
            rows = u.shape[0]
            u[:, :edge] = edge_med[:rows, None]
            v[:, :edge] = edge_med[rows:2 * rows, None]
            u[:, -edge:] = edge_med[2 * rows:3 * rows, None]
            v[:, -edge:] = edge_med[3 * rows:4 * rows, None]

        u = cp.clip(u, -1.2, 1.2).astype(cp.float32)
        v = cp.clip(v, -1.2, 1.2).astype(cp.float32)
        y720 = self._resample_720_gpu(y)
        u720 = self._resample_720_gpu(u)
        v720 = self._resample_720_gpu(v)

        r = y720 + cp.float32(1.140) * v720
        gg = y720 - cp.float32(0.395) * u720 - cp.float32(0.581) * v720
        b = y720 + cp.float32(2.032) * u720
        rgb = cp.stack([r, gg, b], axis=2)
        cp.clip(rgb, 0.0, 1.0, out=rgb)
        rgb8 = (rgb * cp.float32(255.0) + cp.float32(0.5)).astype(cp.uint8)
        if std.interlaced:
            doubled = [
                cp.repeat(rgb8[i * L:(i + 1) * L], 2, axis=0)
                for i in range(len(field_indices))
            ]
            data = cp.asnumpy(cp.concatenate(doubled, axis=0))
            return [
                data[i * 2 * L:(i + 1) * 2 * L]
                for i in range(len(field_indices))
            ]
        data = cp.asnumpy(rgb8)
        return [
            data[i * L:(i + 1) * L]
            for i in range(len(field_indices))
        ]

    def _resample_720_gpu(self, a):
        cp = self._cp
        if a.shape[1] == self.out_w:
            return a.astype(cp.float32, copy=False)
        return (
            a[:, self._r_x0_gpu] * (1.0 - self._r_frac_gpu)
            + a[:, self._r_x1_gpu] * self._r_frac_gpu
        ).astype(cp.float32)

    def _resample_720(self, a: np.ndarray) -> np.ndarray:
        if a.shape[1] == self.out_w:
            return a.astype(np.float32, copy=False)
        return (
            a[:, self._r_x0] * (1.0 - self._r_frac)
            + a[:, self._r_x1] * self._r_frac
        ).astype(np.float32)

    def _vhs_field_artifacts(self, rgb8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Tape dropouts and the noisy head-switching band at the bottom."""
        if self.vhs is None:
            return rgb8
        out = rgb8.copy()
        lines, width, _ = out.shape
        head = min(int(self.vhs.head_switch_lines), max(0, lines - 4))
        safe_bottom = max(4, lines - head - 2)
        drop_count = int(rng.poisson(self.vhs.dropout_rate_per_field))
        for _ in range(drop_count):
            line = int(rng.integers(0, max(1, safe_bottom)))
            x0 = int(rng.integers(0, max(1, width - 16)))
            length = int(rng.integers(10, 90))
            x1 = min(width, x0 + length)
            # A dropout is a soft bright/dark streak, not a pixel-noise block.
            wave = np.maximum(
                np.sin(np.linspace(0.0, math.pi, x1 - x0, dtype=np.float32)), 0.0
            )
            alpha = (wave ** 0.75) * 0.8
            target = 245.0 if rng.random() < 0.5 else 18.0
            seg = out[line, x0:x1].astype(np.float32)
            seg = seg * (1.0 - alpha[:, None]) + target * alpha[:, None]
            out[line, x0:x1] = np.clip(seg, 0, 255).astype(np.uint8)
            if x1 - x0 >= 3:
                padded = np.pad(
                    out[line].astype(np.float32), ((1, 1), (0, 0)), mode="edge"
                )
                out[line] = np.clip(
                    0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:],
                    0,
                    255,
                ).astype(np.uint8)

        if head > 0:
            band = out[-head:].astype(np.float32)
            # Head switching on a real VHS tape is not random snow: it is the
            # last few video lines with a horizontal time-base error and
            # softness.  Use the actual picture content, not a noise field.
            base_shift = float(self.vhs.head_shift_px)
            for i in range(head):
                phase = (i + 1) / float(head)
                shift = int(
                    round(
                        base_shift * (phase ** 1.25)
                        + 1.5 * math.sin(2.0 * math.pi * 1.3 * phase + 0.6)
                    )
                )
                if shift:
                    band[i] = self._shift_rgb_line(band[i], shift)
            if head > 1:
                band[1:] = band[1:] * 0.72 + band[:-1] * 0.28
            padded = np.pad(band, ((0, 0), (1, 1), (0, 0)), mode="edge")
            band = (
                0.25 * padded[:, :-2]
                + 0.50 * padded[:, 1:-1]
                + 0.25 * padded[:, 2:]
            )
            out[-head:] = np.clip(band, 0, 255).astype(np.uint8)
        return out

    @staticmethod
    def _shift_rgb_line(line: np.ndarray, shift: int) -> np.ndarray:
        """Shift one RGB line horizontally, filling the edge with its border."""
        width = line.shape[0]
        out = np.empty_like(line)
        if shift > 0:
            s = min(shift, width - 1)
            out[:s] = line[0]
            out[s:] = line[:-s]
        elif shift < 0:
            s = min(-shift, width - 1)
            out[-s:] = line[-1]
            out[:-s] = line[s:]
        else:
            out[:] = line
        return out

    def _decode_pal_ntsc(
        self,
        c: np.ndarray,
        full_seg: np.ndarray,
        t_active: np.ndarray,
        global_lines: np.ndarray,
        norm_scale: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.use_gpu:
            return self._decode_pal_ntsc_gpu(
                c, full_seg, t_active, global_lines, norm_scale
            )
        g = self.geom
        color = self.rx_color
        L, n = c.shape
        b0 = g.sync_n + g.burst_start
        b1 = b0 + self.burst_n
        burst = full_seg[:, b0:b1].astype(np.float64)
        burst = burst - np.mean(burst, axis=1, keepdims=True)
        t_burst = (
            (t_active[:, 0] - (g.active_offset / self.fs))[:, None]
            + (np.arange(self.burst_n, dtype=np.float64)[None, :] / self.fs)
            + (b0 / self.fs)
        )
        ph_b = 2.0 * math.pi * color.fsc * t_burst
        B = np.sum(burst * np.exp(-1j * ph_b), axis=1)
        burst_amp = (2.0 * np.abs(B) / max(1, self.burst_n)).astype(np.float32)
        phases = np.angle(B).astype(np.float64)
        valid = burst_amp > 0.012
        gl = np.round(global_lines).astype(np.int64)

        # Nominal transmitted burst phase.  PAL switches it by 90 degrees on
        # alternate lines; NTSC is fixed.  Mixing with the *measured* phase
        # removes the channel phase, while the final rotation by the *nominal*
        # phase removes the modulation reference.  Using the measured phase for
        # both would leave the channel's phase shift in the hue.
        if color.system is ColorSystem.PAL:
            ph_nom = np.radians(135.0 + 90.0 * (gl & 1)).astype(np.float64)
        else:
            ph_nom = np.full(L, math.pi, dtype=np.float64)

        ph = np.empty(L, dtype=np.float64)
        theta_est = 0.0
        for i in range(L):
            if valid[i]:
                d = phases[i] - ph_nom[i] - theta_est
                d = math.atan2(math.sin(d), math.cos(d))
                theta_est += 0.25 * d
                ph[i] = phases[i]
            else:
                ph[i] = ph_nom[i] + theta_est
        # The AGC normalisation has already scaled the active chroma by
        # ``norm_scale``.  Compare the burst after the same normalisation, so
        # the ACC restores the standard 0.15 burst level and the chroma
        # coefficient stays known.
        gain = np.ones(L, dtype=np.float32)
        denom = np.maximum(burst_amp[valid] * norm_scale[valid], 1e-6)
        gain[valid] = np.clip(0.15 / denom, 0.5, 4.0)

        phase = 2.0 * math.pi * color.fsc * t_active
        demod = c.astype(np.complex64) * np.exp(-1j * (phase + ph[:, None])).astype(np.complex64)
        spec = sp_fft.fft(demod, axis=1, workers=-1)
        spec *= self.chroma_mask[None, :]
        demod = sp_fft.ifft(spec, axis=1, workers=-1)
        a = 2.0 * demod * np.exp(1j * ph_nom[:, None])
        # The transmitter used a chroma coefficient of 0.45.  Undo it after
        # ACC so the returned U/V are standard BT.601 colour differences.
        chroma_gain = gain / 0.45
        v = a.real.astype(np.float32) * chroma_gain[:, None]
        u = (-a.imag).astype(np.float32) * chroma_gain[:, None]

        if color.system is ColorSystem.PAL:
            s = np.where((gl & 1) == 0, 1.0, -1.0).astype(np.float32)
            v = v * s[:, None]
        return u, v

    def _decode_pal_ntsc_gpu(
        self,
        c: np.ndarray,
        full_seg: np.ndarray,
        t_active: np.ndarray,
        global_lines: np.ndarray,
        norm_scale: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cp = self._cp
        g = self.geom
        color = self.rx_color
        L, n = c.shape
        b0 = g.sync_n + g.burst_start
        b1 = b0 + self.burst_n
        burst = full_seg[:, b0:b1].astype(np.float64)
        burst = burst - np.mean(burst, axis=1, keepdims=True)
        t_burst = (
            (t_active[:, 0] - (g.active_offset / self.fs))[:, None]
            + (np.arange(self.burst_n, dtype=np.float64)[None, :] / self.fs)
            + (b0 / self.fs)
        )
        ph_b = 2.0 * math.pi * color.fsc * t_burst
        B = np.sum(burst * np.exp(-1j * ph_b), axis=1)
        burst_amp = (2.0 * np.abs(B) / max(1, self.burst_n)).astype(np.float32)
        phases = np.angle(B).astype(np.float64)
        valid = burst_amp > 0.012
        gl = np.round(global_lines).astype(np.int64)
        if color.system is ColorSystem.PAL:
            ph_nom = np.radians(135.0 + 90.0 * (gl & 1)).astype(np.float64)
        else:
            ph_nom = np.full(L, math.pi, dtype=np.float64)
        ph = np.empty(L, dtype=np.float64)
        theta_est = 0.0
        for i in range(L):
            if valid[i]:
                d = phases[i] - ph_nom[i] - theta_est
                d = math.atan2(math.sin(d), math.cos(d))
                theta_est += 0.25 * d
                ph[i] = phases[i]
            else:
                ph[i] = ph_nom[i] + theta_est
        gain = np.ones(L, dtype=np.float32)
        denom = np.maximum(burst_amp[valid] * norm_scale[valid], 1e-6)
        gain[valid] = np.clip(0.15 / denom, 0.5, 4.0)

        phase = 2.0 * math.pi * color.fsc * t_active
        c_gpu = cp.asarray(c, dtype=cp.complex64)
        phase_gpu = cp.asarray(phase, dtype=cp.float64)
        ph_gpu = cp.asarray(ph, dtype=cp.float64)
        demod = c_gpu * cp.exp(
            -1j * (phase_gpu + ph_gpu[:, None])
        ).astype(cp.complex64)
        spec = cp.fft.fft(demod, axis=1)
        spec *= self._chroma_mask_gpu[None, :]
        demod = cp.fft.ifft(spec, axis=1)
        a = 2.0 * demod * cp.exp(
            1j * cp.asarray(ph_nom, dtype=cp.float64)[:, None]
        ).astype(cp.complex64)
        # The transmitter used a chroma coefficient of 0.45; undo it after
        # ACC so the returned U/V are standard BT.601 colour differences.
        chroma_gain = gain / 0.45
        v = cp.asnumpy(a.real.astype(cp.float32)) * chroma_gain[:, None]
        u = cp.asnumpy((-a.imag).astype(cp.float32)) * chroma_gain[:, None]
        if color.system is ColorSystem.PAL:
            s = np.where((gl & 1) == 0, 1.0, -1.0).astype(np.float32)
            v = v * s[:, None]
        return u, v

    def _decode_pal_ntsc_field_gpu(
        self,
        c_gpu,
        full_seg_gpu,
        t_active_gpu,
        global_lines: np.ndarray,
        norm_scale: np.ndarray,
        line_times: np.ndarray,
    ):
        cp = self._cp
        g = self.geom
        color = self.rx_color
        L, n = c_gpu.shape
        b0 = g.sync_n + g.burst_start
        b1 = b0 + self.burst_n
        burst = cp.asnumpy(full_seg_gpu[:, b0:b1]).astype(np.float64)
        burst = burst - np.mean(burst, axis=1, keepdims=True)
        t_burst = (
            line_times[:, None]
            + (np.arange(self.burst_n, dtype=np.float64)[None, :] / self.fs)
            + (b0 / self.fs)
        )
        ph_b = 2.0 * math.pi * color.fsc * t_burst
        B = np.sum(burst * np.exp(-1j * ph_b), axis=1)
        burst_amp = (2.0 * np.abs(B) / max(1, self.burst_n)).astype(np.float32)
        phases = np.angle(B).astype(np.float64)
        valid = burst_amp > 0.012
        gl = np.rint(global_lines).astype(np.int64)
        if color.system is ColorSystem.PAL:
            ph_nom = np.radians(135.0 + 90.0 * (gl & 1)).astype(np.float64)
        else:
            ph_nom = np.full(L, math.pi, dtype=np.float64)
        ph = np.empty(L, dtype=np.float64)
        theta_est = 0.0
        for i in range(L):
            if valid[i]:
                d = phases[i] - ph_nom[i] - theta_est
                d = math.atan2(math.sin(d), math.cos(d))
                theta_est += 0.25 * d
                ph[i] = phases[i]
            else:
                ph[i] = ph_nom[i] + theta_est
        gain = np.ones(L, dtype=np.float32)
        denom = np.maximum(burst_amp[valid] * norm_scale[valid], 1e-6)
        gain[valid] = np.clip(0.15 / denom, 0.5, 4.0)
        chroma_gain = cp.asarray(gain / 0.45, dtype=cp.float32)[:, None]

        phase = 2.0 * math.pi * color.fsc * t_active_gpu
        demod = c_gpu * cp.exp(
            -1j * (phase + cp.asarray(ph, dtype=cp.float64)[:, None])
        ).astype(cp.complex64)
        spec = cp.fft.fft(demod, axis=1)
        spec *= self._chroma_mask_gpu[None, :]
        demod = cp.fft.ifft(spec, axis=1)
        a = 2.0 * demod * cp.exp(
            1j * cp.asarray(ph_nom, dtype=cp.float64)[:, None]
        ).astype(cp.complex64)
        v = a.real.astype(cp.float32) * chroma_gain
        u = (-a.imag).astype(cp.float32) * chroma_gain
        if color.system is ColorSystem.PAL:
            s = cp.where(
                cp.asarray((gl & 1) == 0), 1.0, -1.0
            ).astype(cp.float32)
            v = v * s[:, None]
        return u, v

    def _quad_mismatch_chroma_cpu(self, u, v):
        if not self._fm_into_quadrature:
            return u, v
        L = self.rx_std.field_active_lines
        rows, n = u.shape
        if L >= 4 and rows % L == 0:
            uf = u.reshape(-1, L, n)
            vf = v.reshape(-1, L, n)
            up = np.pad(uf, ((0, 0), (2, 2), (0, 0)), mode="edge")
            vp = np.pad(vf, ((0, 0), (2, 2), (0, 0)), mode="edge")
            u = (
                up[:, 0:L] + up[:, 1:L + 1]
                + up[:, 2:L + 2] + up[:, 3:L + 3]
            ) * 0.25
            v = (
                vp[:, 0:L] + vp[:, 1:L + 1]
                + vp[:, 2:L + 2] + vp[:, 3:L + 3]
            ) * 0.25
            u = u.reshape(rows, n)
            v = v.reshape(rows, n)
        gain = np.float32(0.70)
        return (u * gain).astype(np.float32), (v * gain).astype(np.float32)

    def _quad_mismatch_chroma_gpu(self, u, v):
        if not self._fm_into_quadrature:
            return u, v
        cp = self._cp
        L = self.rx_std.field_active_lines
        rows, n = u.shape
        if L >= 4 and rows % L == 0:
            uf = u.reshape(-1, L, n)
            vf = v.reshape(-1, L, n)
            up = cp.concatenate(
                [uf[:, :2], uf, uf[:, -2:]], axis=1
            )
            vp = cp.concatenate(
                [vf[:, :2], vf, vf[:, -2:]], axis=1
            )
            u = (
                up[:, 0:L] + up[:, 1:L + 1]
                + up[:, 2:L + 2] + up[:, 3:L + 3]
            ) * cp.float32(0.25)
            v = (
                vp[:, 0:L] + vp[:, 1:L + 1]
                + vp[:, 2:L + 2] + vp[:, 3:L + 3]
            ) * cp.float32(0.25)
            u = u.reshape(rows, n)
            v = v.reshape(rows, n)
        gain = cp.float32(0.70)
        return (u * gain).astype(cp.float32), (v * gain).astype(cp.float32)

    def _decode_secam_field_gpu(
        self,
        c_gpu,
        line_times: np.ndarray,
        global_lines: np.ndarray,
    ):
        cp = self._cp
        color = self.rx_color
        L, n = c_gpu.shape
        gl = np.rint(global_lines).astype(np.int64)
        parity = gl & 1
        centers_line = np.where(
            parity == 0, color.secam_db, color.secam_dr
        ).astype(np.float64)
        # exp(-i 2*pi*fc*(line_time + (a0+j)/fs)) is separable into a
        # per-line factor and a per-column factor that is precomputed once.
        line_factor = cp.asarray(
            np.exp(-1j * 2.0 * math.pi * centers_line * line_times),
            dtype=cp.complex64,
        )
        col = self._secam_col_gpu[cp.asarray(parity, dtype=cp.int32)]
        mix = line_factor[:, None] * col
        base = c_gpu * mix
        spec = cp.fft.fft(base, axis=1)
        spec *= self._secam_mask_gpu[None, :]
        base = cp.fft.ifft(spec, axis=1)
        d = base[:, 1:] * cp.conj(base[:, :-1])
        freq = cp.angle(d) / (2.0 * math.pi / self.fs)
        dev = cp.where(
            cp.asarray(parity == 0),
            cp.float32(color.secam_dev_db),
            cp.float32(color.secam_dev_dr),
        )[:, None]
        m = cp.concatenate(
            [freq[:, :1] / dev, freq / dev], axis=1
        ).astype(cp.float32)
        m = cp.clip(m, -1.6, 1.6)
        u_line = (m / cp.float32(1.5)) * cp.float32(0.492)
        v_line = (-m / cp.float32(1.9)) * cp.float32(0.877)
        prev_u = cp.concatenate(
            [self._secam_prev_u_gpu[None], u_line[:-1]], axis=0
        )
        prev_v = cp.concatenate(
            [self._secam_prev_v_gpu[None], v_line[:-1]], axis=0
        )
        even = cp.asarray(parity == 0)[:, None]
        u = cp.where(even, u_line, prev_u)
        v = cp.where(even, prev_v, v_line)
        self._secam_prev_u_gpu = u[-1].copy()
        self._secam_prev_v_gpu = v[-1].copy()
        return self._apply_secam_flare_gpu(u, v)

    def _decode_secam_gpu(
        self,
        c: np.ndarray,
        t_active: np.ndarray,
        global_lines: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cp = self._cp
        color = self.rx_color
        L, n = c.shape
        gl = np.round(global_lines).astype(np.int64)
        parity = (gl & 1)
        centers = np.where(parity == 0, color.secam_db, color.secam_dr).astype(np.float64)
        deviations = np.where(
            parity == 0, color.secam_dev_db, color.secam_dev_dr
        ).astype(np.float64)
        c_gpu = cp.asarray(c, dtype=cp.complex64)
        ta_gpu = cp.asarray(t_active, dtype=cp.float64)
        centers_gpu = cp.asarray(centers, dtype=cp.float64)
        mix = cp.exp(-1j * 2.0 * math.pi * centers_gpu[:, None] * ta_gpu)
        base = c_gpu * mix.astype(cp.complex64)
        spec = cp.fft.fft(base, axis=1)
        spec *= self._secam_mask_gpu[None, :]
        base = cp.fft.ifft(spec, axis=1)
        d = base[:, 1:] * cp.conj(base[:, :-1])
        freq_gpu = cp.angle(d) / (2.0 * math.pi / self.fs)
        dev_gpu = cp.asarray(deviations, dtype=cp.float64)[:, None]
        m = cp.concatenate(
            [freq_gpu[:, :1] / dev_gpu, freq_gpu / dev_gpu], axis=1
        ).astype(cp.float32)
        m = cp.clip(m, -1.6, 1.6)
        u_line = (m / cp.float32(1.5)) * cp.float32(0.492)
        v_line = (-m / cp.float32(1.9)) * cp.float32(0.877)

        # One-line SECAM delay (even/odd line pairs), kept on the GPU.
        prev_u = cp.concatenate(
            [
                cp.asarray(self.secam_prev_u[None], dtype=cp.float32),
                u_line[:-1],
            ],
            axis=0,
        )
        prev_v = cp.concatenate(
            [
                cp.asarray(self.secam_prev_v[None], dtype=cp.float32),
                v_line[:-1],
            ],
            axis=0,
        )
        even = cp.asarray(parity == 0)[:, None]
        u = cp.where(even, u_line, prev_u)
        v = cp.where(even, prev_v, v_line)
        self.secam_prev_u = cp.asnumpy(u[-1])
        self.secam_prev_v = cp.asnumpy(v[-1])
        u, v = self._apply_secam_flare_gpu(u, v)
        return cp.asnumpy(u), cp.asnumpy(v)

    def _apply_secam_flare_cpu(self, u: np.ndarray, v: np.ndarray):
        amount = self.secam_flare
        if amount <= 0.0:
            return u, v
        u_lag = signal.lfilter(self._flare_b, self._flare_a, u, axis=1)
        v_lag = signal.lfilter(self._flare_b, self._flare_a, v, axis=1)
        du = u - u_lag
        dv = v - v_lag
        angle = 0.45 * amount
        ca, sa = math.cos(angle), math.sin(angle)
        return (
            (u + amount * (ca * du - sa * dv)).astype(np.float32),
            (v + amount * (sa * du + ca * dv)).astype(np.float32),
        )

    def _apply_secam_flare_gpu(self, u, v):
        amount = self.secam_flare
        if amount <= 0.0:
            return u, v
        cp = self._cp
        u_lag = self._cs_signal.lfilter(
            self._flare_b_gpu, self._flare_a_gpu, u, axis=1
        )
        v_lag = self._cs_signal.lfilter(
            self._flare_b_gpu, self._flare_a_gpu, v, axis=1
        )
        du = u - u_lag
        dv = v - v_lag
        angle = 0.45 * amount
        ca, sa = math.cos(angle), math.sin(angle)
        scale = cp.float32(amount)
        return (
            (u + scale * (ca * du - sa * dv)).astype(cp.float32),
            (v + scale * (sa * du + ca * dv)).astype(cp.float32),
        )

    def _secam_line_gain(self, field_idx: int) -> np.ndarray:
        rng = np.random.default_rng(
            self.settings.seed + field_idx * 104729 + 17
        )
        length = self.rx_std.field_active_lines
        return (0.25 + 1.35 * rng.random(length)).astype(np.float32)

    def _apply_secam_crosstalk_cpu(self, u, v, y, field_idx: int):
        amount = self.secam_crosstalk
        if amount <= 0.0:
            return u, v, y
        y_lag = signal.lfilter(self._detail_b, self._detail_a, y, axis=1)
        hp_y = y - y_lag
        u_lag = signal.lfilter(self._detail_b, self._detail_a, u, axis=1)
        v_lag = signal.lfilter(self._detail_b, self._detail_a, v, axis=1)
        hp_c = (u - u_lag) + (v - v_lag)
        gain = self._secam_line_gain(field_idx)[:, None]
        cmag = np.abs(u) + np.abs(v)
        gate = 0.25 + 0.75 / (1.0 + 3.0 * cmag)
        amp = amount * 0.65
        u = u + amp * gain * hp_y * gate * 0.90
        v = v + amp * gain * hp_y * gate * 0.55
        y = np.clip(y + amp * 0.10 * gain * hp_c, 0.0, 1.0)
        return u.astype(np.float32), v.astype(np.float32), y.astype(np.float32)

    def _apply_secam_crosstalk_gpu(self, u, v, y, field_indices):
        amount = self.secam_crosstalk
        if amount <= 0.0:
            return u, v, y
        cp = self._cp
        cs = self._cs_signal
        y_lag = cs.lfilter(self._detail_b_gpu, self._detail_a_gpu, y, axis=1)
        hp_y = y - y_lag
        u_lag = cs.lfilter(self._detail_b_gpu, self._detail_a_gpu, u, axis=1)
        v_lag = cs.lfilter(self._detail_b_gpu, self._detail_a_gpu, v, axis=1)
        hp_c = (u - u_lag) + (v - v_lag)
        gain_np = np.concatenate(
            [self._secam_line_gain(idx) for idx in field_indices]
        )
        gain = cp.asarray(gain_np, dtype=cp.float32)[:, None]
        cmag = cp.abs(u) + cp.abs(v)
        gate = 0.25 + 0.75 / (1.0 + 3.0 * cmag)
        amp = cp.float32(amount * 0.65)
        u = u + amp * gain * hp_y * gate * cp.float32(0.90)
        v = v + amp * gain * hp_y * gate * cp.float32(0.55)
        y = cp.clip(
            y + amp * cp.float32(0.10) * gain * hp_c,
            0.0,
            1.0,
        )
        return (
            u.astype(cp.float32),
            v.astype(cp.float32),
            y.astype(cp.float32),
        )

    def _decode_secam(
        self,
        c: np.ndarray,
        t_active: np.ndarray,
        global_lines: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.use_gpu:
            return self._decode_secam_gpu(c, t_active, global_lines)
        color = self.rx_color
        L, n = c.shape
        gl = np.round(global_lines).astype(np.int64)
        parity = (gl & 1)
        centers = np.where(parity == 0, color.secam_db, color.secam_dr).astype(np.float64)
        deviations = np.where(
            parity == 0, color.secam_dev_db, color.secam_dev_dr
        ).astype(np.float64)
        mix = np.exp(-1j * 2.0 * math.pi * centers[:, None] * t_active)
        base = c.astype(np.complex64) * mix.astype(np.complex64)
        spec = sp_fft.fft(base, axis=1, workers=-1)
        spec *= self.secam_mask[None, :]
        base = sp_fft.ifft(spec, axis=1, workers=-1)
        d = base[:, 1:] * np.conj(base[:, :-1])
        freq = np.angle(d) / (2.0 * math.pi / self.fs)
        m = np.empty((L, n), dtype=np.float32)
        m[:, 0] = freq[:, 0] / deviations if n > 1 else 0.0
        m[:, 1:] = (freq / deviations[:, None]).astype(np.float32)
        m = np.clip(m, -1.6, 1.6)
        # The discriminator gives normalized Db/Dr.  The SECAM line delay
        # reconstructs colour differences (B-Y, R-Y); the RGB matrix below
        # expects BT.601 U/V, so apply the standard scaling.
        u_line = (m / 1.5) * 0.492
        v_line = (-m / 1.9) * 0.877

        # One-line SECAM delay, vectorised:
        # even (Db) line -> current U, previous line's V;
        # odd (Dr) line  -> current V, previous line's U.
        prev_u = np.empty_like(u_line)
        prev_v = np.empty_like(v_line)
        prev_u[0] = self.secam_prev_u
        prev_v[0] = self.secam_prev_v
        prev_u[1:] = u_line[:-1]
        prev_v[1:] = v_line[:-1]
        even = parity == 0
        odd = ~even
        u = np.empty_like(u_line)
        v = np.empty_like(v_line)
        u[even] = u_line[even]
        v[even] = prev_v[even]
        u[odd] = prev_u[odd]
        v[odd] = v_line[odd]
        self.secam_prev_u = u[-1].copy()
        self.secam_prev_v = v[-1].copy()
        return self._apply_secam_flare_cpu(u, v)


# ---------------------------------------------------------------------------
# Audio decoder
# ---------------------------------------------------------------------------
class AudioDecoder:
    """Extract an FM or AM sound carrier from the IQ and demodulate it."""

    DECIM = 32

    def __init__(
        self,
        settings: RenderSettings,
        fs: int,
        modulation: Optional[str] = None,
        sound_amplitude: Optional[float] = None,
        am_depth: Optional[float] = None,
        sound_bandwidth_khz: Optional[float] = None,
    ):
        self.settings = settings
        self.fs = int(fs)
        self.tx_std = settings.tx_std_obj
        self.rx_std = settings.rx_std_obj
        rx = self.rx_std
        # The receiver works to its own standard: tuning the sound mixer to
        # the receiver's carrier spacing and using its deviation/modulation is
        # what makes a mismatched standard genuinely lose the sound.
        self.f_sound = rx.sound_offset_mhz * 1e6
        self.deviation = rx.sound_deviation_khz * 1e3
        self.fs_dec = self.fs / float(self.DECIM)
        self.use_gpu = bool(settings.use_cuda and gpu.available())
        if modulation is None:
            modulation = rx.sound_modulation
        if sound_amplitude is None:
            sound_amplitude = rx.sound_amplitude
        if am_depth is None:
            am_depth = rx.am_depth
        if sound_bandwidth_khz is None:
            sound_bandwidth_khz = rx.sound_bandwidth_khz
        self.modulation = str(modulation).lower()
        self.sound_amplitude = max(1e-4, float(sound_amplitude))
        self.am_depth = max(0.05, min(0.95, float(am_depth)))
        sound_bandwidth_khz = float(sound_bandwidth_khz)

        # Complex low-pass around the sound carrier.
        self.audio_cutoff = 125e3
        self.audio_sos = signal.butter(
            4, self.audio_cutoff, btype="low", fs=self.fs, output="sos"
        )
        self.audio_zi = np.zeros((self.audio_sos.shape[0], 2), dtype=np.complex128)
        self._cs_signal = None
        self._audio_sos_gpu = None
        self._audio_zi_gpu = None
        self._audio_zi_gpu_i = None
        self._prev_base_gpu = None
        if self.use_gpu:
            try:
                from cupyx.scipy import signal as cs_signal

                cp = gpu.cupy()
                self._cs_signal = cs_signal
                self._audio_sos_gpu = cp.asarray(
                    self.audio_sos, dtype=cp.float32
                )
                # cupyx.scipy.signal.sosfilt uses SciPy's (n_sections, 4)
                # state layout for one-dimensional real input.  Float32 keeps
                # the 3.5M-sample audio filter off the slow FP64 path.
                self._audio_zi_gpu = cp.zeros(
                    (self.audio_sos.shape[0], 4), dtype=cp.float32
                )
                self._audio_zi_gpu_i = cp.zeros(
                    (self.audio_sos.shape[0], 4), dtype=cp.float32
                )
            except Exception:
                self.use_gpu = False
                self._cs_signal = None
                self._audio_sos_gpu = None
                self._audio_zi_gpu = None

        # Audio-domain filters at the decimated rate.
        self.hp_sos = signal.butter(2, 80.0, btype="high", fs=self.fs_dec, output="sos")
        self.hp_zi = _sos_state(self.hp_sos)
        lp_cutoff = min(
            15000.0,
            max(1000.0, float(sound_bandwidth_khz) * 1e3),
        )
        self.lp_sos = signal.butter(
            4, lp_cutoff, btype="low", fs=self.fs_dec, output="sos"
        )
        self.lp_zi = _sos_state(self.lp_sos)

        rc = self.rx_std.preemphasis_us * 1e-6
        dt = 1.0 / self.fs_dec
        self.deemph_alpha = dt / (rc + dt)
        self.deemph_b = np.array([self.deemph_alpha], dtype=np.float64)
        self.deemph_a = np.array([1.0, -(1.0 - self.deemph_alpha)], dtype=np.float64)
        self.deemph_zi = np.zeros(1, dtype=np.float64)

        self.mixer_phase = 0.0
        self.total_in = 0
        self.prev_base = None

    def process(self, iq_shift: np.ndarray, start_sample: int) -> np.ndarray:
        n = iq_shift.size
        if self.use_gpu:
            cp = gpu.cupy()
            if isinstance(iq_shift, cp.ndarray):
                x = iq_shift.astype(cp.complex64, copy=False)
            else:
                x = cp.asarray(iq_shift, dtype=cp.complex64)
            omega = 2.0 * math.pi * self.f_sound / self.fs
            phase = self.mixer_phase + omega * cp.arange(n, dtype=cp.float64)
            base = x * cp.exp(-1j * phase).astype(cp.complex64)
            self.mixer_phase = float(
                (self.mixer_phase + omega * n) % (2.0 * math.pi)
            )
            # cupyx sosfilt does not support complex input; filter I/Q
            # separately with real-valued states.
            base_r, self._audio_zi_gpu = self._cs_signal.sosfilt(
                self._audio_sos_gpu, base.real, zi=self._audio_zi_gpu
            )
            base_i, self._audio_zi_gpu_i = self._cs_signal.sosfilt(
                self._audio_sos_gpu, base.imag, zi=self._audio_zi_gpu_i
            )
            base = base_r + 1j * base_i
            rem = self.total_in % self.DECIM
            first = (-rem) % self.DECIM
            dec = base[first:: self.DECIM]
            self.total_in += n
            if dec.size == 0:
                return np.zeros(0, dtype=np.float32)
            if self.modulation == "am":
                env = cp.abs(dec)
                audio_gpu = (
                    env / cp.float32(self.sound_amplitude) - 1.0
                ) / cp.float32(self.am_depth)
                audio = cp.asnumpy(audio_gpu.astype(cp.float32))
            elif self._prev_base_gpu is None:
                joined = dec
                diff = joined[1:] * cp.conj(joined[:-1])
                freq = cp.angle(diff) / (2.0 * math.pi / self.fs_dec)
                audio_gpu = cp.empty(dec.size, dtype=cp.float32)
                audio_gpu[0] = 0.0
                audio_gpu[1:] = (freq / self.deviation).astype(cp.float32)
                self._prev_base_gpu = dec[-1].copy()
                audio = cp.asnumpy(audio_gpu)
            else:
                joined = cp.concatenate(
                    [self._prev_base_gpu.reshape(1), dec]
                )
                diff = joined[1:] * cp.conj(joined[:-1])
                freq = cp.angle(diff) / (2.0 * math.pi / self.fs_dec)
                audio_gpu = (freq / self.deviation).astype(cp.float32)
                self._prev_base_gpu = dec[-1].copy()
                audio = cp.asnumpy(audio_gpu)
        else:
            if not isinstance(iq_shift, np.ndarray) and hasattr(iq_shift, "get"):
                iq_shift = iq_shift.get()
            phase = self.mixer_phase + (2.0 * math.pi * self.f_sound / self.fs) * np.arange(n, dtype=np.float64)
            base = iq_shift * np.exp(-1j * phase).astype(np.complex64)
            self.mixer_phase = float(
                (self.mixer_phase + 2.0 * math.pi * self.f_sound * n / self.fs) % (2.0 * math.pi)
            )
            base, self.audio_zi = signal.sosfilt(self.audio_sos, base, zi=self.audio_zi)

            # Decimate with a persistent phase so chunks concatenate seamlessly.
            rem = self.total_in % self.DECIM
            first = (-rem) % self.DECIM
            dec = base[first:: self.DECIM]
            self.total_in += n
            if dec.size == 0:
                return np.zeros(0, dtype=np.float32)

            if self.modulation == "am":
                env = np.abs(dec)
                audio = (
                    env / self.sound_amplitude - 1.0
                ) / self.am_depth
                audio = audio.astype(np.float32)
            elif self.prev_base is None:
                joined = dec
                diff = joined[1:] * np.conj(joined[:-1])
                freq = np.angle(diff) / (2.0 * math.pi / self.fs_dec)
                audio = np.empty(dec.size, dtype=np.float32)
                audio[0] = 0.0
                audio[1:] = (freq / self.deviation).astype(np.float32)
                self.prev_base = dec[-1].copy()
            else:
                joined = np.concatenate([self.prev_base[None], dec])
                diff = joined[1:] * np.conj(joined[:-1])
                freq = np.angle(diff) / (2.0 * math.pi / self.fs_dec)
                audio = (freq / self.deviation).astype(np.float32)
                self.prev_base = dec[-1].copy()

        # Remove the carrier offset / DC.  AM radio has no FM de-emphasis.
        audio, self.hp_zi = signal.sosfilt(self.hp_sos, audio, zi=self.hp_zi)
        if self.modulation == "am":
            y = audio
        else:
            y, zf = signal.lfilter(
                self.deemph_b, self.deemph_a, audio, zi=self.deemph_zi
            )
            self.deemph_zi = zf
        y, self.lp_zi = signal.sosfilt(self.lp_sos, y, zi=self.lp_zi)
        return np.clip(y, -0.98, 0.98).astype(np.float32)
