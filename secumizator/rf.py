"""RF/IF building blocks: VSB filtering, FM/AM sound and the channel."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from . import gpu
from .settings import RenderSettings
from .standards import BroadcastStandard, ColorParams

AUDIO_RATE = 96000


def make_video_envelope(comp: np.ndarray, negative_modulation: bool) -> np.ndarray:
    """Map composite video levels to the AM vision envelope.

    Negative modulation (B/G/D/H/I/K/K'/M/N): carrier is maximum at sync and
    minimum at white.  Positive modulation (L): the opposite.  The receiver
    restores the composite polarity according to its own standard.
    """
    if negative_modulation:
        env = 0.15 + 0.85 * (1.0 - comp)
    else:
        env = 0.15 + 0.85 * comp
    np.clip(env, 0.02, 1.35, out=env)
    return env


def make_video_envelope_gpu(comp, negative_modulation: bool):
    """GPU version of :func:`make_video_envelope` for an on-device composite."""
    cp = gpu.cupy()
    if negative_modulation:
        env = cp.float32(0.15) + cp.float32(0.85) * (
            cp.float32(1.0) - comp
        )
    else:
        env = cp.float32(0.15) + cp.float32(0.85) * comp
    return cp.clip(env, cp.float32(0.02), cp.float32(1.35))


# ---------------------------------------------------------------------------
# Vestigial-sideband filter
# ---------------------------------------------------------------------------
def make_vsb_response(n: int, fs: int, video_bw: float, vestige: float) -> np.ndarray:
    """Frequency response of the vision VSB filter, carrier at DC.

    Positive frequencies are the upper sideband (fully kept up to the vision
    bandwidth).  Negative frequencies are the vestigial sideband (a raised
    cosine from the carrier down to ``-vestige``).
    """
    f = np.fft.fftfreq(int(n), d=1.0 / float(fs))
    a = np.abs(f)
    rollout = 0.55e6
    pos = np.zeros_like(a)
    m = a <= video_bw
    pos[m] = 1.0
    m2 = (a > video_bw) & (a < video_bw + rollout)
    pos[m2] = 0.5 * (1.0 + np.cos(math.pi * (a[m2] - video_bw) / rollout))
    neg = np.zeros_like(a)
    m3 = a <= vestige
    neg[m3] = 0.5 * (1.0 + np.cos(math.pi * a[m3] / max(vestige, 1.0)))
    h = np.where(f >= 0.0, pos, neg).astype(np.float32)
    # The RF spectrum is scaled by two when converted to its analytic (IQ)
    # representation.  The receiver's AGC removes the resulting DC level.
    h *= 2.0
    h[0] = 1.0
    return h


class VSBFilter:
    def __init__(self, std: BroadcastStandard, fs: int, n: int):
        self.n = int(n)
        self.fs = int(fs)
        self.h = make_vsb_response(
            self.n, self.fs, std.video_bw_mhz * 1e6, std.vestige_mhz * 1e6
        )
        self._gpu_h = None

    def apply(
        self,
        am: np.ndarray,
        use_gpu: bool,
        gpu_input: bool = False,
        return_gpu: bool = False,
    ) -> np.ndarray:
        n = self.n
        if not gpu_input and am.size != n:
            # Pad/truncate defensively; normal callers always match.
            x = np.zeros(n, dtype=np.float32)
            m = min(n, am.size)
            x[:m] = am[:m]
            am = x
        if use_gpu and gpu.available():
            cp = gpu.cupy()
            if self._gpu_h is None:
                self._gpu_h = cp.asarray(self.h)
            if gpu_input and isinstance(am, cp.ndarray):
                x = am.astype(cp.float32, copy=False)
            else:
                x = cp.asarray(am, dtype=cp.float32)
            if x.size != n:
                y = cp.zeros(n, dtype=cp.float32)
                m = min(n, x.size)
                y[:m] = x[:m]
                x = y
            y = cp.fft.ifft(cp.fft.fft(x) * self._gpu_h)
            y = y.astype(cp.complex64)
            return y if return_gpu else cp.asnumpy(y)
        y = np.fft.ifft(np.fft.fft(np.asarray(am, dtype=np.float32)) * self.h)
        return y.astype(np.complex64)


# ---------------------------------------------------------------------------
# FM sound carrier
# ---------------------------------------------------------------------------
def prepare_am_audio(
    audio: np.ndarray,
    bandwidth_khz: float,
    rate: int = AUDIO_RATE,
) -> np.ndarray:
    """Band-limit and limit audio before AM modulation."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size < 2:
        return x.astype(np.float32)
    cutoff = min(max(1000.0, float(bandwidth_khz) * 1e3), 0.45 * rate)
    sos = sp_signal.butter(4, cutoff, btype="low", fs=rate, output="sos")
    x = sp_signal.sosfilt(sos, x)
    peak = float(np.percentile(np.abs(x), 99.9)) if x.size else 1.0
    peak = max(peak, 0.05)
    x *= min(4.0, 0.95 / peak)
    x = np.tanh(x * 1.05)
    return np.clip(x, -0.98, 0.98).astype(np.float32)


class AudioPreprocessor:
    """Block-wise broadcast audio chain with continuous filter state.

    The memory-bounded pipeline feeds long recordings a few seconds at a time.
    Pre-emphasis/AM low-pass state and the limiter gain are carried between
    blocks, so concatenating the processed blocks is seamless and memory use
    does not grow with the source duration.
    """

    def __init__(
        self,
        modulation: str,
        rc_seconds: float = 50e-6,
        bandwidth_khz: float = 15.0,
        rate: int = AUDIO_RATE,
    ):
        self.modulation = str(modulation).lower()
        self.rate = int(rate)
        self.rc_seconds = float(rc_seconds)
        self.alpha = (1.0 / self.rate) / (
            self.rc_seconds + 1.0 / self.rate
        )
        self.prev_x: Optional[float] = None
        self.gain: Optional[float] = None
        self._am_sos = None
        self._am_zi = None
        if self.modulation == "am":
            cutoff = min(
                max(1000.0, float(bandwidth_khz) * 1e3), 0.45 * self.rate
            )
            self._am_sos = sp_signal.butter(
                4, cutoff, btype="low", fs=self.rate, output="sos"
            )
            self._am_zi = np.zeros(
                (self._am_sos.shape[0], 2), dtype=np.float64
            )

    def process(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float64)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if x.size < 2:
            if self.modulation == "am":
                return x.astype(np.float32)
            if self.prev_x is not None:
                self.prev_x = float(x[-1])
            return x.astype(np.float32)
        if self.modulation == "am":
            y, self._am_zi = sp_signal.sosfilt(
                self._am_sos, x, zi=self._am_zi
            )
        else:
            alpha = self.alpha
            y = np.empty_like(x)
            if self.prev_x is None:
                y[0] = x[0] / alpha
                y[1:] = (x[1:] - (1.0 - alpha) * x[:-1]) / alpha
            else:
                y[0] = (x[0] - (1.0 - alpha) * self.prev_x) / alpha
                y[1:] = (x[1:] - (1.0 - alpha) * x[:-1]) / alpha
            self.prev_x = float(x[-1])

        # Broadcast limiter.  Normalise each block to a stable level, but
        # ramp from the previous block's gain to avoid audible pumping on
        # block boundaries.
        peak = float(np.percentile(np.abs(y), 99.9)) if y.size else 1.0
        target = min(4.0, 0.95 / max(peak, 0.05))
        if self.gain is None:
            gain_arr = target
        else:
            ramp = min(y.size, max(1, int(0.05 * self.rate)))
            gain_arr = np.full(y.size, target, dtype=np.float64)
            gain_arr[:ramp] = np.linspace(
                self.gain, target, ramp, endpoint=False
            )
        self.gain = target
        y *= gain_arr
        y = np.tanh(y * 1.05)
        if self.modulation == "am":
            y = np.clip(y, -0.98, 0.98)
        else:
            y = np.clip(y, -1.0, 1.0)
        return y.astype(np.float32)


class AMRadioProcessor:
    """Streaming simulation of the separate mechanical-TV AM radio channel."""

    def __init__(
        self,
        rate: int = AUDIO_RATE,
        bandwidth_khz: float = 9.0,
        depth: float = 0.8,
    ):
        self.rate = int(rate)
        self.depth = max(0.05, float(depth))
        self.pre = AudioPreprocessor(
            "am", bandwidth_khz=bandwidth_khz, rate=self.rate
        )
        self.carrier_hz = min(0.35 * self.rate, 32000.0)
        self.rng = np.random.default_rng(0xA9)
        self.sos = sp_signal.butter(
            4,
            min(max(1000.0, float(bandwidth_khz) * 1e3), 0.45 * self.rate),
            btype="low",
            fs=self.rate,
            output="sos",
        )
        self.zi = np.zeros((self.sos.shape[0], 2), dtype=np.float64)
        self.total = 0

    def process(self, audio: np.ndarray) -> np.ndarray:
        x = self.pre.process(audio)
        if x.size < 2:
            self.total += x.size
            return x
        n = x.size
        t = (self.total + np.arange(n, dtype=np.float64)) / float(self.rate)
        am = (1.0 + self.depth * x) * np.cos(
            2.0 * math.pi * self.carrier_hz * t
        )
        am = am + self.rng.normal(0.0, 0.006, n)
        env = np.abs(am) - 1.0
        y, self.zi = sp_signal.sosfilt(self.sos, env, zi=self.zi)
        self.total += n
        return np.clip(y / self.depth, -0.98, 0.98).astype(np.float32)


def process_am_radio(
    audio: np.ndarray,
    rate: int = AUDIO_RATE,
    bandwidth_khz: float = 9.0,
    depth: float = 0.8,
) -> np.ndarray:
    """Simulate a medium/short-wave AM radio channel.

    The model band-limits the source to the channel audio bandwidth, applies
    AM with a residual carrier, adds a little receiver noise, then envelope
    detects it.  It is a baseband equivalent of the separate AM radio service
    used alongside mechanical television.
    """
    return AMRadioProcessor(rate, bandwidth_khz, depth).process(audio)


def preemphasize(audio: np.ndarray, rc_seconds: float, rate: int = AUDIO_RATE) -> np.ndarray:
    """Apply the transmitter's first-order pre-emphasis."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size < 2:
        return x.astype(np.float32)
    dt = 1.0 / float(rate)
    alpha = dt / (rc_seconds + dt)
    y = np.empty_like(x)
    y[0] = x[0] / alpha
    y[1:] = (x[1:] - (1.0 - alpha) * x[:-1]) / alpha
    # Limit peaks before FM.  Broadcast audio chains always have a limiter.
    peak = float(np.percentile(np.abs(y), 99.9)) if y.size else 1.0
    peak = max(peak, 0.05)
    y *= min(4.0, 0.95 / peak)
    y = np.tanh(y * 1.05)
    y = np.clip(y, -1.0, 1.0)
    return y.astype(np.float32)


class AudioCarrier:
    """Generate the analytic FM or AM sound carrier at the IQ sample rate."""

    def __init__(
        self,
        std: BroadcastStandard,
        fs: int,
        audio: Optional[np.ndarray],
        has_audio: bool = True,
        amplitude: float = 0.085,
        use_gpu: bool = False,
        modulation: str = "fm",
        am_depth: float = 0.8,
        sound_bandwidth_khz: float = 15.0,
    ):
        self.std = std
        self.fs = int(fs)
        self.use_gpu = bool(use_gpu and gpu.available())
        self.has_audio = bool(has_audio and audio is not None and len(audio) > 0)
        self.amplitude = amplitude if self.has_audio else 0.0
        self.f_sound = float(std.sound_offset_mhz) * 1e6
        self.deviation = float(std.sound_deviation_khz) * 1e3
        self.modulation = str(modulation).lower()
        self.am_depth = max(0.05, min(0.95, float(am_depth)))
        self.preemphasis_us = float(std.preemphasis_us)
        self.sound_bandwidth_khz = float(sound_bandwidth_khz)
        self.audio = None
        self._audio_t = np.zeros(0, dtype=np.float64)
        self._audio_f64 = np.zeros(0, dtype=np.float64)
        self._audio_start_time = 0.0
        self._preprocessor = AudioPreprocessor(
            self.modulation,
            rc_seconds=self.preemphasis_us * 1e-6,
            bandwidth_khz=self.sound_bandwidth_khz,
        )
        self.integral = 0.0
        self.n_generated = 0
        self.phase0 = 0.0
        self._gpu_t_cache = {}
        self._audio_gpu = None
        self._audio_t_gpu = None
        self._integral_gpu = None
        if self.use_gpu and self.has_audio:
            try:
                cp = gpu.cupy()
                self._integral_gpu = cp.float64(0.0)
            except Exception:
                self.use_gpu = False
        if self.has_audio:
            self.set_audio_block(audio, 0.0)

    def set_audio_block(
        self, audio: Optional[np.ndarray], start_time: float
    ) -> None:
        """Replace the source-audio block while keeping carrier phase state.

        Blocks must be supplied in increasing time order.  The pre-emphasis
        filter state and limiter gain are carried across blocks, so a long
        track can be streamed without holding it in memory.
        """
        self._audio_start_time = float(start_time)
        if audio is None or len(audio) == 0:
            self.audio = None
            self._audio_t = np.zeros(0, dtype=np.float64)
            self._audio_f64 = np.zeros(0, dtype=np.float64)
            self._audio_gpu = None
            self._audio_t_gpu = None
            return
        self.audio = self._preprocessor.process(audio)
        self._audio_t = np.arange(self.audio.size, dtype=np.float64)
        self._audio_f64 = self.audio.astype(np.float64)
        if self.use_gpu:
            try:
                cp = gpu.cupy()
                self._audio_gpu = cp.asarray(self._audio_f64)
                self._audio_t_gpu = cp.asarray(self._audio_t)
            except Exception:
                self.use_gpu = False
                self._audio_gpu = None
                self._audio_t_gpu = None

    def generate(
        self,
        t_abs_start: float,
        n: int,
        return_gpu: bool = False,
    ):
        if not self.has_audio or self._audio_f64.size == 0:
            if return_gpu and self.use_gpu:
                cp = gpu.cupy()
                return cp.zeros(n, dtype=cp.complex64)
            return np.zeros(n, dtype=np.complex64)
        if self.use_gpu:
            cp = gpu.cupy()
            cached = self._gpu_t_cache.get(n)
            if cached is None:
                t_local = cp.arange(n, dtype=cp.float64) / cp.float64(self.fs)
                cached = (t_local, t_local * cp.float64(AUDIO_RATE))
                self._gpu_t_cache[n] = cached
            t_local, t_rate = cached
            local_start = t_abs_start - self._audio_start_time
            idx = cp.float64(local_start * AUDIO_RATE) + t_rate
            m = cp.interp(idx, self._audio_t_gpu, self._audio_gpu)
            audio_n = self._audio_t.size
            if n and (
                local_start < 0.0
                or local_start + (n - 1) / self.fs >= (audio_n - 1) / AUDIO_RATE
            ):
                valid = (idx >= 0.0) & (idx < audio_n - 1)
                m = cp.where(valid, m, cp.float64(0.0))
            t_rel = cp.float64(self.n_generated / self.fs) + t_local
            if self.modulation == "am":
                env = cp.float32(1.0) + cp.float32(self.am_depth) * m.astype(
                    cp.float32
                )
                phase = 2.0 * math.pi * self.f_sound * t_rel + self.phase0
                carrier = cp.exp(1j * phase).astype(cp.complex64)
                carrier *= env
                carrier *= self.amplitude
            else:
                cum = (
                    self._integral_gpu
                    + cp.cumsum(m, dtype=cp.float64) / self.fs
                )
                if n:
                    self._integral_gpu = cum[-1]
                phase = (
                    2.0 * math.pi * self.f_sound * t_rel
                    + 2.0 * math.pi * self.deviation * cum
                    + self.phase0
                )
                carrier = cp.exp(1j * phase).astype(cp.complex64)
                carrier *= self.amplitude
            self.n_generated += n
            if return_gpu:
                # The carrier is normally produced on the audio worker thread
                # and consumed by the main transmitter thread; CuPy's default
                # stream keeps the two ordered.
                return carrier
            return cp.asnumpy(carrier)

        # One time base is reused for the audio lookup and the carrier phase.
        t_local = np.arange(n, dtype=np.float64) * (1.0 / self.fs)
        local_start = t_abs_start - self._audio_start_time
        idx = local_start * AUDIO_RATE + t_local * AUDIO_RATE
        # np.interp is substantially faster than two fancy-index gathers for
        # the 700k samples of one TV frame.
        m = np.interp(idx, self._audio_t, self._audio_f64)
        audio_n = self._audio_t.size
        if n and (idx[0] < 0.0 or idx[-1] >= audio_n - 1):
            # Preserve the old "silence outside the source" behaviour.
            m[(idx < 0.0) | (idx >= audio_n - 1)] = 0.0
        t_rel = self.n_generated / self.fs + t_local
        if self.modulation == "am":
            env = 1.0 + self.am_depth * m
            phase = 2.0 * math.pi * self.f_sound * t_rel + self.phase0
            carrier = (
                self.amplitude
                * env.astype(np.float32)
                * np.exp(1j * phase).astype(np.complex64)
            )
        else:
            cum = self.integral + np.cumsum(m, dtype=np.float64) / self.fs
            if n:
                self.integral = float(cum[-1])
            phase = (
                2.0 * math.pi * self.f_sound * t_rel
                + 2.0 * math.pi * self.deviation * cum
                + self.phase0
            )
            carrier = (self.amplitude * np.exp(1j * phase)).astype(
                np.complex64
            )
        self.n_generated += n
        return carrier


# ---------------------------------------------------------------------------
# Channel / "air"
# ---------------------------------------------------------------------------
class ChannelSimulator:
    """Multipath, AWGN, interference, mains hum and impulse noise."""

    def __init__(self, settings: RenderSettings, fs: int, use_gpu: bool = True):
        self.settings = settings
        self.fs = int(fs)
        self.use_gpu = bool(use_gpu and gpu.available())
        self.seed = int(settings.seed)
        self.sigma = 0.45 * (10.0 ** (-settings.snr_db / 20.0))
        self.ghost_amount = max(0.0, min(1.0, settings.ghosting / 100.0))
        self.interference = max(0.0, min(1.0, settings.interference / 100.0))
        self.hum = max(0.0, min(1.0, settings.hum / 100.0))
        self.impulse = max(0.0, min(1.0, settings.impulse / 100.0))
        self.history = None
        self.max_delay = 0
        self.taps: List[Tuple[int, complex]] = []
        if self.ghost_amount > 0.0005:
            delay_us = (1.7, 4.9, 11.3)
            gains = (0.62, 0.34, 0.20)
            phases = (2.1, 4.7, 1.3)
            for d_us, g, ph in zip(delay_us, gains, phases):
                d = max(1, int(round(d_us * 1e-6 * self.fs)))
                self.taps.append((d, complex(g * self.ghost_amount * np.exp(1j * ph))))
            self.max_delay = max(d for d, _ in self.taps)

        # Co-channel / adjacent-channel interference tones.  The last one sits
        # just beside the sound carrier, so it is audible as a whistle.
        self.tones = []
        if self.interference > 0.0005:
            self.tones = [
                (1.15e6, 0.13 * self.interference, 0.7),
                (2.35e6, 0.08 * self.interference, 2.1),
                (
                    float(settings.tx_std_obj.sound_offset_mhz) * 1e6 + 35e3,
                    0.055 * self.interference,
                    4.0,
                ),
            ]

    def process(
        self,
        iq: np.ndarray,
        frame_idx: int,
        t_abs_start: float,
        gpu_input: bool = False,
        return_gpu: bool = False,
    ) -> np.ndarray:
        n = iq.size
        use_gpu = self.use_gpu and gpu.available()
        if use_gpu:
            cp = gpu.cupy()
            if gpu_input and isinstance(iq, cp.ndarray):
                x = iq.astype(cp.complex64, copy=False)
            else:
                x = cp.asarray(iq, dtype=cp.complex64)
            xp = cp
        else:
            cp = None
            x = np.asarray(iq, dtype=np.complex64)
            xp = np

        y = x.copy()

        # Multipath: a handful of discrete reflections.  Delayed tails from
        # the previous frame are kept so the effect is continuous.
        if self.taps:
            if self.history is None or self.history.size != self.max_delay:
                self.history = xp.zeros(self.max_delay, dtype=xp.complex64)
            for delay, gain in self.taps:
                if delay <= 0:
                    y += gain * x
                else:
                    y[delay:] += gain * x[:-delay]
                    y[:delay] += gain * self.history[-delay:]
            self.history = x[-self.max_delay:].copy()

        # AWGN.
        if self.sigma > 0.0:
            rng = xp.random.default_rng(self.seed + int(frame_idx))
            noise = rng.standard_normal(n).astype(xp.float32).astype(xp.complex64)
            noise += 1j * rng.standard_normal(n).astype(xp.float32).astype(xp.complex64)
            y += self.sigma * noise

        t = t_abs_start + xp.arange(n, dtype=xp.float64) / self.fs

        # Narrowband interference.
        for freq, amp, phase in self.tones:
            y += amp * xp.exp(1j * (2.0 * math.pi * freq * t + phase)).astype(xp.complex64)

        # Mains hum: amplitude modulation of the whole carrier.
        if self.hum > 0.0:
            h = 0.12 * self.hum
            y *= (1.0 + h * xp.sin(2.0 * math.pi * 50.0 * t + 0.3)).astype(xp.float32)

        # Impulse / sparkle noise.  Build the sparse impulse train on the CPU
        # (only a few dozen events per frame) and add it to the chosen array.
        if self.impulse > 0.0:
            rng_np = np.random.default_rng(self.seed * 7919 + int(frame_idx))
            rate = 500.0 * self.impulse
            count = int(rng_np.poisson(rate * n / self.fs))
            if count > 0:
                positions = rng_np.integers(0, n, size=count)
                amps = (
                    (0.18 + 0.82 * rng_np.random(count))
                    * 0.7
                    * np.exp(1j * 2.0 * math.pi * rng_np.random(count))
                )
                klen = min(28, n)
                kernel = np.exp(-np.arange(klen, dtype=np.float64) / 6.0)
                train = np.zeros(n, dtype=np.complex64)
                for pos, amp in zip(positions, amps):
                    end = min(n, int(pos) + klen)
                    train[int(pos):end] += (amp * kernel[: end - int(pos)]).astype(np.complex64)
                if use_gpu:
                    y += cp.asarray(train)
                else:
                    y += train

        if use_gpu:
            y = y.astype(cp.complex64)
            return y if return_gpu else cp.asnumpy(y)
        return y.astype(np.complex64)
