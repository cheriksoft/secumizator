"""End-to-end transmit / receive simulation and preview."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import atexit
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import gpu
from .composite import CompositeGenerator
from .decoder import AudioDecoder, ReceiverFrontEnd, VideoDecoder
from .ffmpeg_io import (
    AudioStreamReader,
    MediaInfo,
    RawVideoEncoder,
    VideoFrameReader,
    mux_final,
    nvenc_available,
    probe,
)
from .rf import (
    AUDIO_RATE,
    AMRadioProcessor,
    AudioCarrier,
    ChannelSimulator,
    VSBFilter,
    make_video_envelope,
    make_video_envelope_gpu,
)
from .settings import RenderSettings
from .standards import tx_sample_rate
from .vhs import VHSAudioStage, VHSProfile, VHSVideoStage

APP_DIR = Path(__file__).resolve().parent.parent
TEMP_DIR = APP_DIR / "temp"
# Source audio is decoded in short blocks so multi-hour recordings do not
# allocate gigabytes of float64 samples / lookup tables.
AUDIO_BLOCK_SECONDS = 8.0
RADIO_BLOCK_SECONDS = 4.0


class OperationCancelled(Exception):
    pass


@dataclass
class PreviewResult:
    source: np.ndarray
    received: np.ndarray
    time: float
    field_index: int
    tx_frame_index: int
    gpu_text: str


# ---------------------------------------------------------------------------
# Temporary workspace
#
# Several instances may run at once.  A cleanup must never remove another
# process's session.  Each workspace holds an OS file lock for its lifetime;
# cleanup only removes sessions whose lock can be acquired.  A short global
# lock in the system temp directory serialises session creation and cleanup.
# ---------------------------------------------------------------------------
_GLOBAL_TEMP_LOCK = Path(tempfile.gettempdir()) / "secumizator-temp-global.lock"


def _open_lock(path: Path):
    fh = open(path, "a+b")
    fh.seek(0, os.SEEK_END)
    if fh.tell() == 0:
        fh.write(b"1")
        fh.flush()
    fh.seek(0)
    return fh


def _lock_fh(fh, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while True:
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            if time.time() >= deadline:
                return False
            time.sleep(0.03)
        except Exception:
            return False


def _unlock_fh(fh) -> None:
    try:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass


@contextlib.contextmanager
def _global_temp_guard(timeout: float = 5.0):
    _GLOBAL_TEMP_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fh = _open_lock(_GLOBAL_TEMP_LOCK)
    if not _lock_fh(fh, timeout=timeout):
        fh.close()
        raise RuntimeError("Не удалось получить блокировку временной папки.")
    try:
        yield
    finally:
        _unlock_fh(fh)
        fh.close()


def _session_is_active(path: Path) -> bool:
    lock_path = path / ".lock"
    if lock_path.is_file():
        try:
            fh = _open_lock(lock_path)
        except Exception:
            return True
        active = not _lock_fh(fh, timeout=0.0)
        if not active:
            _unlock_fh(fh)
        fh.close()
        return active
    # Old/partially-created session without a lock: only remove if it is old.
    try:
        return (time.time() - path.stat().st_mtime) < 600.0
    except Exception:
        return True


def _clean_temp_dir_locked() -> None:
    for child in TEMP_DIR.iterdir():
        try:
            if child.is_dir():
                if _session_is_active(child):
                    continue
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except Exception:
            pass


def prepare_temp_dir() -> None:
    """Create temp/ and remove only sessions that are no longer active."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with _global_temp_guard(timeout=5.0):
            _clean_temp_dir_locked()
    except Exception:
        # A cleanup failure must not prevent the application from starting.
        pass


def clean_temp_dir() -> None:
    if not TEMP_DIR.exists():
        return
    try:
        with _global_temp_guard(timeout=5.0):
            _clean_temp_dir_locked()
    except Exception:
        pass


class TempWorkspace:
    def __init__(self, prefix: str = "run_"):
        self.path: Optional[Path] = None
        self.prefix = prefix
        self._lock_fh = None

    def __enter__(self) -> Path:
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        path: Optional[Path] = None
        with _global_temp_guard(timeout=10.0):
            try:
                path = Path(tempfile.mkdtemp(prefix=self.prefix, dir=TEMP_DIR))
                lock = _open_lock(path / ".lock")
                if not _lock_fh(lock, timeout=5.0):
                    lock.close()
                    raise RuntimeError("Не удалось заблокировать временную сессию.")
                self.path = path
                self._lock_fh = lock
            except Exception:
                if path is not None:
                    shutil.rmtree(path, ignore_errors=True)
                raise
        return self.path

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._lock_fh is not None:
            _unlock_fh(self._lock_fh)
            try:
                self._lock_fh.close()
            except Exception:
                pass
            self._lock_fh = None
        if self.path is not None:
            shutil.rmtree(self.path, ignore_errors=True)
            self.path = None


atexit.register(clean_temp_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _normalise_output_path(path: str) -> Path:
    p = Path(path).expanduser()
    if not p.suffix:
        p = p.with_suffix(".mp4")
    if p.suffix.lower() not in (".mp4", ".mkv", ".mov"):
        raise ValueError(
            "Поддерживаются контейнеры MP4, MKV и MOV. "
            "Итоговый файл должен быть уже сжатым."
        )
    return p.resolve()


def _install_final(src: Path, dest: Path) -> None:
    """Install the completed output without touching an existing result.

    The mux is written into the temporary session first.  We replace the
    destination only after a successful mux.  On a cross-device temp folder a
    copy to a hidden sibling file is used; the previous result is never
    unlinked on failure.
    """
    if not src.is_file() or src.stat().st_size == 0:
        raise RuntimeError("Временный итоговый файл пуст.")
    try:
        os.replace(src, dest)
        return
    except OSError:
        pass

    install_tmp = dest.parent / f".{dest.name}.{os.getpid()}.secum_tmp"
    try:
        shutil.copy2(src, install_tmp)
        os.replace(install_tmp, dest)
    finally:
        try:
            install_tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _ensure_probe(settings: RenderSettings) -> MediaInfo:
    info = probe(settings.input_path)
    settings.duration = float(info.duration)
    settings.has_audio = bool(info.has_audio)
    settings.source_width = int(info.width)
    settings.source_height = int(info.height)
    settings.source_fps = float(info.fps)
    return info


def _write_iq_chunk(fh, iq: np.ndarray, scale: float, bits: int) -> None:
    if bits == 16:
        i = np.clip(np.real(iq) * scale, -32768.0, 32767.0).astype("<i2")
        q = np.clip(np.imag(iq) * scale, -32768.0, 32767.0).astype("<i2")
        inter = np.empty(i.size * 2, dtype="<i2")
    else:
        i = np.clip(np.real(iq) * scale, -128.0, 127.0).astype(np.int8)
        q = np.clip(np.imag(iq) * scale, -128.0, 127.0).astype(np.int8)
        inter = np.empty(i.size * 2, dtype=np.int8)
    inter[0::2] = i
    inter[1::2] = q
    fh.write(inter.tobytes())


def _iq_scale(bits: int) -> float:
    if bits == 16:
        return 13636.0  # full scale ~2.4
    return 58.0        # full scale ~2.19


def _quantize_iq(iq: np.ndarray, scale: float, bits: int) -> np.ndarray:
    """Apply the same ADC word length as the file-based IQ path."""
    if bits == 16:
        lo, hi, dtype = -32768.0, 32767.0, np.int16
    else:
        lo, hi, dtype = -128.0, 127.0, np.int8
    i = np.clip(np.real(iq) * scale, lo, hi).astype(dtype)
    q = np.clip(np.imag(iq) * scale, lo, hi).astype(dtype)
    return (
        i.astype(np.float32) + 1j * q.astype(np.float32)
    ).astype(np.complex64) * np.float32(1.0 / scale)


def _quantize_iq_gpu(iq, scale: float, bits: int):
    """GPU version of :func:`_quantize_iq`; keeps the IQ on device."""
    cp = gpu.cupy()
    if bits == 16:
        lo, hi, dtype = cp.float32(-32768.0), cp.float32(32767.0), cp.int16
    else:
        lo, hi, dtype = cp.float32(-128.0), cp.float32(127.0), cp.int8
    scale_gpu = cp.float32(scale)
    i = cp.clip(iq.real * scale_gpu, lo, hi).astype(dtype)
    q = cp.clip(iq.imag * scale_gpu, lo, hi).astype(dtype)
    return (
        i.astype(cp.float32) + 1j * q.astype(cp.float32)
    ).astype(cp.complex64) * cp.float32(1.0 / scale)


def _read_iq_chunk(fh, count: int, dtype, scale: float) -> np.ndarray:
    data = np.fromfile(fh, dtype=dtype, count=count * 2)
    if data.size < 2:
        return np.zeros(0, dtype=np.complex64)
    if data.size & 1:
        data = data[:-1]
    data = data.reshape(-1, 2)
    i = data[:, 0].astype(np.float32) * (1.0 / scale)
    q = data[:, 1].astype(np.float32) * (1.0 / scale)
    return (i + 1j * q).astype(np.complex64)


def _put_iq(
    q: "queue.Queue",
    iq: np.ndarray,
    cancel: threading.Event,
    abort: threading.Event,
) -> None:
    """Blocking queue write with cancellation and bounded memory."""
    while True:
        if cancel.is_set() or abort.is_set():
            raise OperationCancelled()
        try:
            q.put(iq, timeout=0.2)
            return
        except queue.Full:
            continue


def _queued_iq(
    q: "queue.Queue",
    chunk_samples: int,
    cancel: threading.Event,
    abort: threading.Event,
) -> Iterable[np.ndarray]:
    """Collect transmitter frames into receiver-sized IQ chunks.

    With CUDA the transmitter leaves the quantised IQ frames on the GPU; the
    queue then never copies multi-megabyte frames through host memory.
    """
    parts: List[np.ndarray] = []
    have = 0
    xp = None
    while True:
        if cancel.is_set() or abort.is_set():
            raise OperationCancelled()
        try:
            item = q.get(timeout=0.2)
        except queue.Empty:
            continue
        if item is None:
            break
        if xp is None:
            cp = gpu.cupy() if gpu.available() else None
            xp = cp if cp is not None and isinstance(item, cp.ndarray) else np
        parts.append(item)
        have += item.size
        while have >= chunk_samples:
            buf = parts[0] if len(parts) == 1 else xp.concatenate(parts)
            yield buf[:chunk_samples]
            rest = buf[chunk_samples:]
            parts = [rest] if rest.size else []
            have = rest.size
    if have:
        yield parts[0] if len(parts) == 1 else xp.concatenate(parts)


class _FrameCallbackWriter:
    """Small encoder-compatible sink for live preview frames."""

    def __init__(self, callback: Callable[[np.ndarray], None]):
        self.callback = callback
        self.closed = False

    def write(self, frame: np.ndarray) -> None:
        if not self.closed:
            self.callback(frame)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False


def _source_frame_for_time(
    frames: Sequence[np.ndarray],
    frame_index0: int,
    time_s: float,
    tx_fps: float,
) -> np.ndarray:
    if not frames:
        raise RuntimeError("Не удалось декодировать исходный кадр.")
    idx = int(round(time_s * tx_fps)) - frame_index0
    idx = max(0, min(len(frames) - 1, idx))
    return frames[idx]


def _source_field_mode(settings: RenderSettings, tx_std) -> bool:
    """Read two source images per TX frame only for high-fps sources.

    25p/29.97p sources are normally transmitted as 2:2 fields (one image per
    frame); only 50p/60p sources need one image per field.  This avoids the
    expensive motion interpolator for ordinary film/video while preserving
    50p/60p temporal states.
    """
    return tx_std.interlaced and settings.source_fps > (tx_std.fps + 1.0)


# ---------------------------------------------------------------------------
# Transmit pass
# ---------------------------------------------------------------------------
def _transmit(
    settings: RenderSettings,
    iq_path: Path,
    log: Callable[[str], None],
    progress: Callable[[int, str], None],
    cancel: threading.Event,
    sink: Optional[Callable[[np.ndarray], None]] = None,
    on_meta: Optional[Callable[[dict], None]] = None,
) -> dict:
    tx_std = settings.tx_std_obj
    tx_color = settings.tx_color_obj
    fs = tx_sample_rate(tx_std, tx_color)
    width, height = tx_std.display_width, tx_std.active_lines
    n_est = max(1, int(round(settings.duration * tx_std.fps)))

    log(
        f"Передатчик: {tx_std.key}/{tx_color.system.value}, "
        f"{tx_std.lines} строк, {tx_std.fps:.3f} кадр/с / "
        f"{tx_std.field_rate:.3f} полей/с, IQ {fs/1e6:.3f} МГц"
    )

    audio_reader: Optional[AudioStreamReader] = None
    audio = None
    audio_source_ok = False
    if settings.has_audio and tx_std.has_sound:
        if tx_std.sound_in_iq:
            try:
                audio_reader = AudioStreamReader(
                    settings.input_path, AUDIO_RATE
                )
                audio = audio_reader.read_block(AUDIO_BLOCK_SECONDS)
            except Exception:
                audio = np.zeros(0, dtype=np.float32)
            if audio is not None and audio.size:
                audio_source_ok = True
                log(
                    f"Звук: потоково (блок {AUDIO_BLOCK_SECONDS:g} с), "
                    f"несущая +{tx_std.sound_offset_mhz:g} МГц"
                )
            else:
                audio = None
                if audio_reader is not None:
                    audio_reader.close()
                    audio_reader = None
                log("Звуковая дорожка не декодирована — передача без звука.")
        else:
            # The mechanical-TV sound service is decoded in the receiver.
            audio_source_ok = True
    elif not tx_std.has_sound:
        log("Этот исторический формат передаётся без звуковой несущей.")

    comp_gen = CompositeGenerator(
        tx_std,
        tx_color,
        fs,
        use_gpu=settings.use_cuda and gpu.available(),
        crosstalk=settings.secam_crosstalk,
    )
    vsb = VSBFilter(tx_std, fs, comp_gen.geom.frame_samples)
    audio_carrier = AudioCarrier(
        tx_std,
        fs,
        audio,
        has_audio=bool(audio_source_ok and tx_std.sound_in_iq),
        use_gpu=settings.use_cuda and gpu.available(),
        modulation=tx_std.sound_modulation,
        amplitude=tx_std.sound_amplitude,
        am_depth=tx_std.am_depth,
        sound_bandwidth_khz=tx_std.sound_bandwidth_khz,
    )
    audio_samples_read = int(audio.size) if audio is not None else 0
    audio_block_end = audio_samples_read / float(AUDIO_RATE)
    audio_eof = audio_reader is None

    def ensure_audio_for(t0: float, span: float) -> None:
        """Keep the carrier supplied with the current streamed audio block."""
        nonlocal audio_samples_read, audio_block_end, audio_eof
        if audio_reader is None or audio_eof:
            return
        while t0 + span > audio_block_end - 0.05:
            try:
                block = audio_reader.read_block(AUDIO_BLOCK_SECONDS)
            except Exception:
                block = np.zeros(0, dtype=np.float32)
            if block.size == 0:
                audio_eof = True
                break
            start_time = audio_samples_read / float(AUDIO_RATE)
            audio_carrier.set_audio_block(block, start_time)
            audio_samples_read += block.size
            audio_block_end = audio_samples_read / float(AUDIO_RATE)
    channel = ChannelSimulator(settings, fs, use_gpu=settings.use_cuda and gpu.available())
    scale = _iq_scale(settings.iq_bits)

    frame_samples = comp_gen.geom.frame_samples
    meta = {
        "sample_rate": fs,
        "iq_bits": settings.iq_bits,
        "scale": scale,
        "frames": 0,
        "estimated_frames": n_est,
        "frame_samples": frame_samples,
        "duration": n_est * tx_std.frame_time,
        "tx_standard": tx_std.key,
        "tx_color": tx_color.system.value,
        "lines": tx_std.lines,
        "has_audio": bool(
            settings.has_audio and tx_std.has_sound and audio_source_ok
        ),
        "sound_offset_mhz": tx_std.sound_offset_mhz,
        "sound_modulation": tx_std.sound_modulation,
        "sound_in_iq": bool(tx_std.sound_in_iq),
        "sound_bandwidth_khz": float(tx_std.sound_bandwidth_khz),
        "sound_amplitude": float(tx_std.sound_amplitude),
        "am_depth": float(tx_std.am_depth),
        "sample_format": "interleaved_iq",
        "streamed": sink is not None,
    }
    if on_meta is not None:
        # Let the receiver start while the transmitter is still working.
        on_meta(meta)

    frames_written = 0
    field_mode = _source_field_mode(settings, tx_std)
    # 25p/29.97p sources use 2:2 fields (one image per TX frame, duplicated
    # into both fields).  50p/60p sources use one source image per field.
    source_rate = tx_std.field_rate if field_mode else tx_std.fps
    source_fields_est = n_est * 2 if field_mode else n_est
    reader = VideoFrameReader(
        settings.input_path,
        width,
        height,
        source_rate,
        max_frames=source_fields_est,
        source_fps=settings.source_fps,
        frame_interp=settings.frame_interp,
    )
    source_iter = iter(reader)
    last_pair = None
    if tx_std.has_sound and not tx_std.sound_in_iq:
        log("Звук этого формата передаётся отдельным AM-радиоканалом.")
    audio_executor = (
        ThreadPoolExecutor(max_workers=1) if audio_carrier.has_audio else None
    )
    tx_gpu = bool(
        settings.use_cuda
        and gpu.available()
        and comp_gen.use_gpu
        and channel.use_gpu
    )
    tx_cp = gpu.cupy() if tx_gpu else None
    audio_on_gpu = bool(audio_carrier.use_gpu and tx_gpu)

    def emit_frame(fh, frame_idx: int, rgb1: np.ndarray, rgb2: np.ndarray) -> None:
        nonlocal frames_written
        t0 = frame_idx * tx_std.frame_time
        audio_future = None
        if audio_executor is not None:
            ensure_audio_for(t0, tx_std.frame_time)
            audio_future = audio_executor.submit(
                audio_carrier.generate,
                t0,
                frame_samples,
                audio_on_gpu,
            )
        if tx_gpu:
            comp = comp_gen.generate(
                rgb1,
                frame_idx,
                settings.overload,
                rgb_second=rgb2,
                return_gpu=True,
            )
            env = make_video_envelope_gpu(comp, tx_std.negative_modulation)
            iq_video = vsb.apply(
                env,
                use_gpu=True,
                gpu_input=True,
                return_gpu=True,
            )
        else:
            comp = comp_gen.generate(
                rgb1, frame_idx, settings.overload, rgb_second=rgb2
            )
            env = make_video_envelope(comp, tx_std.negative_modulation)
            iq_video = vsb.apply(
                env, use_gpu=settings.use_cuda and gpu.available()
            )
        if audio_future is not None:
            iq_audio = audio_future.result()
            if tx_gpu and not isinstance(iq_audio, tx_cp.ndarray):
                iq_audio = tx_cp.asarray(iq_audio)
        else:
            iq_audio = (
                tx_cp.zeros(frame_samples, dtype=tx_cp.complex64)
                if tx_gpu
                else np.zeros(frame_samples, dtype=np.complex64)
            )
        if tx_gpu:
            iq = iq_video + iq_audio
            iq = channel.process(
                iq, frame_idx, t0, gpu_input=True, return_gpu=True
            )
            iq_q = _quantize_iq_gpu(iq, scale, settings.iq_bits)
            iq_out = iq_q if sink is not None else tx_cp.asnumpy(iq_q)
        else:
            iq = iq_video + iq_audio
            iq = channel.process(iq, frame_idx, t0)
            iq_out = _quantize_iq(iq, scale, settings.iq_bits)
        if sink is not None:
            sink(iq_out)
        else:
            _write_iq_chunk(fh, iq_out, scale, settings.iq_bits)
        frames_written += 1
        if sink is None:
            # In streaming mode the receiver owns the progress bar; a second
            # writer would make it jump backwards between TX and RX messages.
            pct = 2 + int(43 * frames_written / n_est)
            progress(min(45, pct), f"Передача: кадр {frames_written}/{n_est}")

    fh = (
        open(iq_path, "wb", buffering=1024 * 1024)
        if sink is None
        else None
    )
    try:
        for frame_idx in range(n_est):
            if cancel.is_set():
                raise OperationCancelled()
            try:
                rgb1 = next(source_iter)
            except StopIteration:
                break
            if field_mode:
                try:
                    rgb2 = next(source_iter)
                except StopIteration:
                    rgb2 = rgb1
            else:
                rgb2 = rgb1
            last_pair = (rgb1, rgb2)
            emit_frame(fh, frame_idx, rgb1, rgb2)
        # Frame-rate filters may end one field pair early.  Freeze the
        # last state so the output keeps the nominal source duration.
        while frames_written < n_est and last_pair is not None:
            if cancel.is_set():
                raise OperationCancelled()
            emit_frame(fh, frames_written, last_pair[0], last_pair[1])
    finally:
        if audio_executor is not None:
            audio_executor.shutdown(wait=True)
        if audio_reader is not None:
            audio_reader.close()
        if fh is not None:
            fh.close()
        reader.close()

    if frames_written == 0:
        raise RuntimeError("Не удалось прочитать ни одного кадра из видео.")

    duration = frames_written * tx_std.frame_time
    meta["frames"] = frames_written
    meta["duration"] = duration
    if sink is None:
        with open(iq_path.with_suffix(".json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
    bits_text = "16 бит" if settings.iq_bits == 16 else "8 бит"
    if sink is None:
        log(f"Записано IQ: {frames_written} кадров, {duration:.3f} с, {bits_text}.")
    return meta


# ---------------------------------------------------------------------------
# Receive pass
# ---------------------------------------------------------------------------
def _receive(
    settings: RenderSettings,
    meta: dict,
    temp_dir: Path,
    log: Callable[[str], None],
    progress: Callable[[int, str], None],
    cancel: threading.Event,
    source: Optional[Iterable[np.ndarray]] = None,
    total_hint: Optional[int] = None,
    frame_sink: Optional[Callable[[np.ndarray], None]] = None,
    audio_sink: Optional[Callable[[np.ndarray, int], None]] = None,
) -> Tuple[Path, Path, str, int]:
    live = frame_sink is not None
    fs = int(meta["sample_rate"])
    bits = int(meta["iq_bits"])
    scale = float(meta["scale"])
    dtype = "<i2" if bits == 16 else np.int8
    frame_samples = int(meta["frame_samples"])
    frames_hint = int(meta.get("frames") or 0)
    if frames_hint <= 0:
        frames_hint = int(meta.get("estimated_frames") or 0)
    total_expected = frame_samples * max(1, frames_hint)
    if total_hint is not None:
        total_expected = int(total_hint)

    rx_std = settings.rx_std_obj
    rx_color = settings.rx_color_obj
    out_w, out_h = settings.output_size
    log(
        f"Приёмник: {rx_std.key}/{rx_color.system.value}, "
        f"{rx_std.lines} строк, выход {out_w}x{out_h} @ {settings.output_fps:.3f} FPS"
    )

    front = ReceiverFrontEnd(settings, fs)
    video = VideoDecoder(settings, fs, time_offset=0.0)
    vhs_profile = VHSProfile.from_settings(settings)
    vhs_video: Optional[VHSVideoStage] = None
    vhs_audio: Optional[VHSAudioStage] = None
    if vhs_profile is not None:
        vhs_video = VHSVideoStage(vhs_profile, fs, settings.tx_color_obj)
        log(f"VHS: {vhs_profile.label}, износ {settings.vhs_noise:.0f}%")
    audio_dec: Optional[AudioDecoder] = None
    audio_raw_path = temp_dir / "audio.f32"
    audio_fh = None
    has_audio = bool(meta.get("has_audio", False))
    sound_in_iq = bool(meta.get("sound_in_iq", True))
    has_iq_audio = has_audio and sound_in_iq
    # In live mode with no audio output device there is no reason to decode
    # or spool the sound track at all.
    need_audio_out = bool(audio_sink is not None or not live)
    radio_reader: Optional[AudioStreamReader] = None
    radio_proc: Optional[AMRadioProcessor] = None
    radio_pending = np.zeros(0, dtype=np.float32)
    radio_rate = AUDIO_RATE
    radio_generated = 0
    radio_delivered = 0
    radio_eof = True
    if settings.distort_audio and has_iq_audio and need_audio_out:
        audio_dec = AudioDecoder(
            settings,
            fs,
            modulation=str(meta.get("sound_modulation", "fm")),
            sound_amplitude=float(meta.get("sound_amplitude", 0.085)),
            am_depth=float(meta.get("am_depth", 0.8)),
            sound_bandwidth_khz=float(meta.get("sound_bandwidth_khz", 15.0)),
        )
        if vhs_profile is not None:
            vhs_audio = VHSAudioStage(vhs_profile, audio_dec.fs_dec)
        if audio_sink is None and not live:
            audio_fh = open(audio_raw_path, "wb", buffering=1024 * 1024)
    elif (
        settings.distort_audio
        and has_audio
        and not sound_in_iq
        and need_audio_out
    ):
        stream = None
        try:
            stream = AudioStreamReader(settings.input_path, AUDIO_RATE)
            first = stream.read_block(RADIO_BLOCK_SECONDS)
        except Exception:
            first = np.zeros(0, dtype=np.float32)
        if first is not None and first.size:
            radio_reader = stream
            radio_proc = AMRadioProcessor(
                AUDIO_RATE,
                bandwidth_khz=float(meta.get("sound_bandwidth_khz", 9.0)),
                depth=float(meta.get("am_depth", 0.8)),
            )
            out = radio_proc.process(first)
            radio_pending = out
            radio_generated = out.size
            radio_eof = False
            if audio_sink is None and not live:
                audio_fh = open(audio_raw_path, "wb", buffering=1024 * 1024)
            log("Звук: отдельный AM-радиоканал, 9 кГц.")
        else:
            if stream is not None:
                stream.close()
            log("Звуковая дорожка отсутствует.")
    elif not settings.distort_audio and (has_iq_audio or has_audio):
        log("Звук будет взят из исходника без эфирных искажений.")
    elif (
        live
        and audio_sink is None
        and settings.distort_audio
        and (has_iq_audio or has_audio)
    ):
        log("Звук в живом приёме отключён (нет аудиовыхода).")
    else:
        log("Звуковая дорожка отсутствует.")

    audio_executor = ThreadPoolExecutor(max_workers=1) if audio_dec is not None else None
    audio_futures = []

    def process_audio(iq_shift, start_sample: int) -> None:
        audio = audio_dec.process(iq_shift, start_sample)
        if vhs_audio is not None and audio.size:
            audio = vhs_audio.process(audio)
        if audio.size:
            if audio_sink is not None:
                audio_sink(audio, int(round(audio_dec.fs_dec)))
            elif audio_fh is not None:
                audio_fh.write(audio.astype("<f4").tobytes())

    def emit_radio_until(target: int) -> None:
        """Stream the separate AM-radio track up to the video position."""
        nonlocal radio_pending, radio_generated, radio_delivered, radio_eof
        if radio_reader is None or radio_proc is None:
            return
        while not radio_eof and radio_generated < target:
            try:
                block = radio_reader.read_block(RADIO_BLOCK_SECONDS)
            except Exception:
                block = np.zeros(0, dtype=np.float32)
            if block.size == 0:
                radio_eof = True
                break
            out = radio_proc.process(block)
            if out.size == 0:
                continue
            radio_pending = (
                out
                if radio_pending.size == 0
                else np.concatenate([radio_pending, out])
            )
            radio_generated += out.size
        if target <= radio_delivered or radio_pending.size == 0:
            return
        take = min(target - radio_delivered, radio_pending.size)
        chunk = radio_pending[:take]
        radio_pending = radio_pending[take:]
        radio_delivered += take
        if audio_sink is not None:
            audio_sink(chunk, radio_rate)
        elif audio_fh is not None:
            audio_fh.write(chunk.astype("<f4").tobytes())

    video_path = temp_dir / "video.mp4"
    chunk_samples = max(4096, int(fs * 0.20))
    # Streaming reception is the only progress writer, so the scale starts
    # right after "Подготовка" instead of waiting for a separate TX pass.
    rx_base = 2 if source is not None else 45
    processed = 0
    written_frames = 0
    iq_path = temp_dir / "iq.i16" if bits == 16 else temp_dir / "iq.i8"
    use_nvenc = nvenc_available() if not live else False
    if not live:
        log(f"Кодек промежуточного видео: {'NVENC' if use_nvenc else 'libx264'}")

    def chunk_source():
        if source is not None:
            yield from source
            return
        with open(iq_path, "rb", buffering=1024 * 1024) as iq_fh:
            while processed < total_expected:
                iq = _read_iq_chunk(iq_fh, chunk_samples, dtype, scale)
                if iq.size == 0:
                    break
                yield iq

    # Live preview is paced to the receiver's real output field rate.  Once
    # decoding is faster than real time, running flat out would fill the
    # bounded RGB queue and make it discard the oldest frames; pacing keeps
    # every field, smooth motion and audio/video sync while still dropping
    # frames gracefully if the receiver ever falls behind.
    frame_period = 1.0 / max(1.0, float(settings.output_fps))
    live_start: Optional[float] = None
    paced_frames = 0

    def write_frame(encoder, frame: np.ndarray) -> None:
        nonlocal live_start, paced_frames
        if not live:
            encoder.write(frame)
            return
        if live_start is None:
            live_start = time.monotonic()
            target = live_start
        else:
            target = live_start + paced_frames * frame_period
        delay = target - time.monotonic()
        if delay > 0:
            # time.sleep() uses Windows' high-resolution timer (unlike
            # threading.Event.wait, which can round 20 ms up to 31 ms).
            deadline = time.monotonic() + delay
            while True:
                if cancel.is_set():
                    raise OperationCancelled()
                left = deadline - time.monotonic()
                if left <= 0.0:
                    break
                time.sleep(min(left, 0.02))
        paced_frames += 1
        encoder.write(frame)

    if live:
        encoder_ctx = _FrameCallbackWriter(frame_sink)
    else:
        encoder_ctx = RawVideoEncoder(
            video_path,
            out_w,
            out_h,
            settings.output_fps,
            use_nvenc=use_nvenc,
            sar=settings.output_sar,
        )
    try:
        with encoder_ctx as encoder:
            for iq in chunk_source():
                if cancel.is_set():
                    raise OperationCancelled()
                start = processed
                comp_full, comp_luma, iq_shift = front.process_chunk(
                    iq, start, gpu_output=video.use_gpu_fields
                )
                if audio_executor is not None:
                    audio_futures.append(
                        audio_executor.submit(process_audio, iq_shift, start)
                    )
                if vhs_video is not None:
                    comp_full, comp_luma = vhs_video.process(comp_full, comp_luma)
                fields = video.feed(comp_full, comp_luma, start)
                for _field_idx, frame in fields:
                    write_frame(encoder, frame)
                    written_frames += 1
                while len(audio_futures) > 1:
                    audio_futures.pop(0).result()
                processed += iq.size
                if radio_proc is not None:
                    emit_radio_until(int(processed / fs * radio_rate))
                pct = rx_base + int(
                    (95 - rx_base) * processed / max(1, total_expected)
                )
                progress(min(95, pct), f"Приём: {processed/fs:.2f} / {total_expected/fs:.2f} с")
            # Flush the last partial field.
            for _field_idx, frame in video.flush(processed):
                write_frame(encoder, frame)
                written_frames += 1
    finally:
        if audio_executor is not None:
            for future in audio_futures:
                future.result()
            audio_executor.shutdown(wait=True)
        if radio_reader is not None:
            radio_reader.close()
        if audio_fh is not None:
            audio_fh.close()

    log(f"Декодировано полей: {written_frames}.")
    if written_frames == 0:
        raise RuntimeError("Приёмник не смог декодировать ни одного поля.")

    if live:
        return video_path, audio_raw_path, "none", 0

    # Mux audio and video.
    audio_mode = "none"
    audio_rate = 0
    if audio_fh is not None and audio_raw_path.stat().st_size > 0:
        audio_mode = "raw"
        audio_rate = (
            int(round(audio_dec.fs_dec)) if audio_dec is not None else radio_rate
        )
    elif has_audio and not settings.distort_audio:
        audio_mode = "source"
    return video_path, audio_raw_path, audio_mode, audio_rate


# ---------------------------------------------------------------------------
# Public render API
# ---------------------------------------------------------------------------
def render(
    settings: RenderSettings,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    frame_sink: Optional[Callable[[np.ndarray], None]] = None,
    audio_sink: Optional[Callable[[np.ndarray, int], None]] = None,
) -> str:
    """Run the complete transmit → IQ → receive pipeline.

    With ``frame_sink``/``audio_sink`` the decoded output is delivered live and
    no MP4 file is written.  Without sinks the normal MP4 render is unchanged.
    """
    live = frame_sink is not None
    progress = progress_cb or (lambda pct, text: None)
    log = log_cb or (lambda text: None)
    cancel = cancel_event or threading.Event()

    gpu.init()
    if settings.use_cuda and not gpu.available():
        log(f"CUDA недоступна: {gpu.error().splitlines()[0] if gpu.error() else 'нет устройства'}")
    elif settings.use_cuda:
        log(f"CUDA активна: {gpu.device_name()}")

    if settings.duration <= 0 or settings.source_width == 0:
        _ensure_probe(settings)
    settings.validate(require_output=not live)

    output = None
    if not live:
        output = _normalise_output_path(settings.output_path)
        if output == Path(settings.input_path).resolve():
            raise ValueError("Выходной файл не должен совпадать с исходным.")
        temp_root = TEMP_DIR.resolve()
        if output == temp_root or temp_root in output.parents:
            raise ValueError("Выходной файл не должен находиться в папке temp.")
        output.parent.mkdir(parents=True, exist_ok=True)

    prepare_temp_dir()
    progress(1, "Подготовка")
    log(settings.summary())
    log("Потоковая обработка: IQ не пишется на диск, передача и приём идут параллельно.")

    start_time = time.time()
    with TempWorkspace("secum_") as temp_dir:
        iq_path = temp_dir / ("iq.i16" if settings.iq_bits == 16 else "iq.i8")
        tx_std = settings.tx_std_obj
        fs = tx_sample_rate(tx_std, settings.tx_color_obj)
        chunk_samples = max(4096, int(fs * 0.20))
        n_est = max(1, int(round(settings.duration * tx_std.fps)))
        total_hint = n_est * int(round(tx_std.frame_time * fs))

        # ~1 second of TX frames decouples IQ generation from reception
        # without allowing unbounded latency/memory growth.  On high-width
        # formats cap queued GPU IQ frames by bytes so VRAM stays bounded.
        frame_samples_est = max(1, int(round(tx_std.frame_time * fs)))
        frame_bytes = frame_samples_est * 8
        max_queue_frames = max(
            4, min(30, (192 * 1024 * 1024) // frame_bytes)
        )
        tx_buffer = max(
            4, min(max_queue_frames, int(round(tx_std.fps)))
        )
        frame_queue: "queue.Queue" = queue.Queue(maxsize=tx_buffer)
        abort = threading.Event()
        meta_holder = {}
        meta_ready = threading.Event()
        producer_errors: List[BaseException] = []

        def publish_meta(header: dict) -> None:
            meta_holder["meta"] = header
            meta_ready.set()

        def producer() -> None:
            try:
                final_meta = _transmit(
                    settings,
                    iq_path,
                    log,
                    progress,
                    cancel,
                    sink=lambda iq: _put_iq(frame_queue, iq, cancel, abort),
                    on_meta=publish_meta,
                )
                meta_holder["final"] = final_meta
            except BaseException as exc:  # propagate to the render thread
                producer_errors.append(exc)
            finally:
                meta_ready.set()
                while not (abort.is_set() or cancel.is_set()):
                    try:
                        frame_queue.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue

        producer_thread = threading.Thread(
            target=producer, name="secum-tx", daemon=True
        )
        producer_thread.start()
        meta_ready.wait()
        if "meta" not in meta_holder:
            producer_thread.join()
            if producer_errors:
                raise producer_errors[0]
            raise RuntimeError("Передатчик не смог начать работу.")
        meta = meta_holder["meta"]

        receive_error: Optional[BaseException] = None
        result = None
        try:
            result = _receive(
                settings,
                meta,
                temp_dir,
                log,
                progress,
                cancel,
                source=_queued_iq(frame_queue, chunk_samples, cancel, abort),
                total_hint=total_hint,
                frame_sink=frame_sink,
                audio_sink=audio_sink,
            )
        except BaseException as exc:
            receive_error = exc
            abort.set()
        finally:
            producer_thread.join()

        if producer_errors:
            raise producer_errors[0]
        if receive_error is not None:
            raise receive_error
        assert result is not None
        video_path, audio_raw_path, audio_mode, audio_rate = result
        log(f"Тракт передатчика готов за {time.time() - start_time:.1f} с")
        if live:
            progress(100, "Готово")
            return ""
        progress(96, "Сборка итогового файла")
        final_tmp = temp_dir / f"final{output.suffix.lower()}"
        mux_final(
            str(video_path),
            str(final_tmp),
            audio_mode=audio_mode,
            audio_path=str(audio_raw_path) if audio_mode == "raw" else "",
            audio_rate=audio_rate,
            source_path=settings.input_path,
        )
        _install_final(final_tmp, output)
        progress(100, "Готово")
        log(f"Итоговый файл: {output}")
    return str(output)


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------
def preview_frame(
    settings: RenderSettings,
    time_s: Optional[float] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> PreviewResult:
    log = log_cb or (lambda text: None)
    gpu.init()
    if settings.duration <= 0 or settings.source_width == 0:
        _ensure_probe(settings)
    if not settings.input_path:
        raise ValueError("Не выбран входной файл.")

    tx_std = settings.tx_std_obj
    tx_color = settings.tx_color_obj
    rx_std = settings.rx_std_obj
    rx_color = settings.rx_color_obj
    fs = tx_sample_rate(tx_std, tx_color)
    width, height = tx_std.display_width, tx_std.active_lines

    t = float(settings.preview_time if time_s is None else time_s)
    t = max(0.0, min(t, max(0.0, settings.duration - 0.02)))
    field_rate = rx_std.field_rate
    target_field = int(math.floor(t * field_rate + 1e-9))
    target_field = max(0, target_field)
    target_time = target_field / field_rate
    if target_time >= settings.duration:
        target_field = max(0, int(math.floor((settings.duration - 0.02) * field_rate)))
        target_time = target_field / field_rate

    n_total_est = max(1, int(round(settings.duration * tx_std.fps)))
    target_tx_frame = max(0, int(math.floor(target_time * tx_std.fps)))
    frame_idx0 = max(0, target_tx_frame - 4)
    n_tx_frames = min(10, max(6, n_total_est - frame_idx0))
    frame_idx0 = min(frame_idx0, max(0, n_total_est - n_tx_frames))
    t0 = frame_idx0 * tx_std.frame_time
    n_tx_frames = min(n_tx_frames, max(4, n_total_est - frame_idx0))

    log(
        f"Превью: {tx_std.key}/{tx_color.system.value} → "
        f"{rx_std.key}/{rx_color.system.value}, поле {target_field} "
        f"({target_time:.3f} с)"
    )

    comp_gen = CompositeGenerator(
        tx_std,
        tx_color,
        fs,
        use_gpu=settings.use_cuda and gpu.available(),
        crosstalk=settings.secam_crosstalk,
    )
    vsb = VSBFilter(tx_std, fs, comp_gen.geom.frame_samples)
    channel = ChannelSimulator(settings, fs, use_gpu=settings.use_cuda and gpu.available())
    field_mode = _source_field_mode(settings, tx_std)
    source_rate = tx_std.field_rate if field_mode else tx_std.fps
    source_count = n_tx_frames * 2 if field_mode else n_tx_frames
    reader = VideoFrameReader(
        settings.input_path,
        width,
        height,
        source_rate,
        start_time=t0,
        max_frames=source_count,
        source_fps=settings.source_fps,
        frame_interp=settings.frame_interp,
    )
    source_frames: List[np.ndarray] = []
    iq_parts: List[np.ndarray] = []
    source_iter = iter(reader)
    try:
        for i in range(n_tx_frames):
            try:
                rgb1 = next(source_iter)
            except StopIteration:
                break
            if field_mode:
                try:
                    rgb2 = next(source_iter)
                except StopIteration:
                    rgb2 = rgb1
            else:
                rgb2 = rgb1
            source_frames.append(rgb1.copy())
            source_frames.append(rgb2.copy())
            frame_idx = frame_idx0 + i
            comp = comp_gen.generate(
                rgb1, frame_idx, settings.overload, rgb_second=rgb2
            )
            env = make_video_envelope(comp, tx_std.negative_modulation)
            iq_video = vsb.apply(env, use_gpu=settings.use_cuda and gpu.available())
            iq = channel.process(iq_video, frame_idx, frame_idx * tx_std.frame_time)
            iq_parts.append(iq)
    finally:
        reader.close()

    if not iq_parts:
        raise RuntimeError("Не удалось декодировать кадры для превью.")
    iq = np.concatenate(iq_parts)

    front = ReceiverFrontEnd(settings, fs)
    video_dec = VideoDecoder(settings, fs, time_offset=t0)
    comp_full, comp_luma, _iq_shift = front.process_chunk(iq, 0)
    vhs_profile = VHSProfile.from_settings(settings)
    if vhs_profile is not None:
        vhs_video = VHSVideoStage(vhs_profile, fs, tx_color)
        comp_full, comp_luma = vhs_video.process(comp_full, comp_luma)
    fields = video_dec.feed(comp_full, comp_luma, 0)
    fields += video_dec.flush(iq.size)
    if not fields:
        raise RuntimeError("Превью не удалось декодировать.")

    chosen = None
    for idx, frame in fields:
        if idx == target_field:
            chosen = (idx, frame)
            break
    if chosen is None:
        chosen = min(fields, key=lambda item: abs(item[0] - target_field))
    actual_field, received = chosen
    actual_time = actual_field / field_rate

    source = _source_frame_for_time(
        source_frames, frame_idx0 * 2, actual_time, tx_std.field_rate
    )
    return PreviewResult(
        source=source,
        received=received,
        time=actual_time,
        field_index=actual_field,
        tx_frame_index=frame_idx0,
        gpu_text=gpu.status_text(),
    )
