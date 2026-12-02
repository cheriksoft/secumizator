"""End-to-end transmit / receive simulation and preview."""
from __future__ import annotations

from dataclasses import dataclass
import atexit
import json
import math
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from . import gpu
from .composite import CompositeGenerator
from .decoder import AudioDecoder, ReceiverFrontEnd, VideoDecoder
from .ffmpeg_io import (
    MediaInfo,
    RawVideoEncoder,
    VideoFrameReader,
    mux_final,
    probe,
    read_audio,
)
from .rf import AUDIO_RATE, AudioCarrier, ChannelSimulator, VSBFilter
from .settings import RenderSettings, estimate_iq_bytes
from .standards import tx_sample_rate
from .vhs import VHSAudioStage, VHSProfile, VHSVideoStage

APP_DIR = Path(__file__).resolve().parent.parent
TEMP_DIR = APP_DIR / "temp"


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
# ---------------------------------------------------------------------------
def prepare_temp_dir() -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    for child in TEMP_DIR.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except Exception:
            pass


def clean_temp_dir() -> None:
    if not TEMP_DIR.exists():
        return
    for child in TEMP_DIR.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except Exception:
            pass


class TempWorkspace:
    def __init__(self, prefix: str = "run_"):
        self.path: Optional[Path] = None
        self.prefix = prefix

    def __enter__(self) -> Path:
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        self.path = Path(tempfile.mkdtemp(prefix=self.prefix, dir=TEMP_DIR))
        return self.path

    def __exit__(self, exc_type, exc, tb) -> None:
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


def _ensure_probe(settings: RenderSettings) -> MediaInfo:
    info = probe(settings.input_path)
    settings.duration = float(info.duration)
    settings.has_audio = bool(info.has_audio)
    settings.source_width = int(info.width)
    settings.source_height = int(info.height)
    settings.source_fps = float(info.fps)
    return info


def _check_space(settings: RenderSettings, log: Callable[[str], None]) -> None:
    need = estimate_iq_bytes(settings)
    if need <= 0:
        return
    free = shutil.disk_usage(TEMP_DIR).free
    log(
        f"Оценка временного IQ: {need / (1024**3):.2f} ГБ; "
        f"свободно на диске: {free / (1024**3):.2f} ГБ"
    )
    if need * 1.15 > free:
        raise RuntimeError(
            "Недостаточно места для временного IQ. "
            "Выберите 8-битный IQ или более короткий фрагмент."
        )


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


# ---------------------------------------------------------------------------
# Transmit pass
# ---------------------------------------------------------------------------
def _transmit(
    settings: RenderSettings,
    iq_path: Path,
    log: Callable[[str], None],
    progress: Callable[[int, str], None],
    cancel: threading.Event,
) -> dict:
    tx_std = settings.tx_std_obj
    tx_color = settings.tx_color_obj
    fs = tx_sample_rate(tx_std, tx_color)
    width, height = 720, tx_std.active_lines
    n_est = max(1, int(round(settings.duration * tx_std.fps)))

    log(
        f"Передатчик: {tx_std.key}/{tx_color.system.value}, "
        f"{tx_std.lines} строк, {tx_std.fps:.3f} кадр/с, "
        f"IQ {fs/1e6:.3f} МГц"
    )

    audio = None
    if settings.has_audio:
        audio = read_audio(settings.input_path, AUDIO_RATE)
        if audio is None:
            log("Звуковая дорожка не декодирована — передача без звука.")
        else:
            log(f"Звук: {audio.size/AUDIO_RATE:.2f} с, несущая +{tx_std.sound_offset_mhz:g} МГц")

    comp_gen = CompositeGenerator(tx_std, tx_color, fs)
    vsb = VSBFilter(tx_std, fs, comp_gen.geom.frame_samples)
    audio_carrier = AudioCarrier(
        tx_std, fs, audio, has_audio=bool(settings.has_audio and audio is not None)
    )
    channel = ChannelSimulator(settings, fs, use_gpu=settings.use_cuda and gpu.available())
    scale = _iq_scale(settings.iq_bits)

    frames_written = 0
    frame_samples = comp_gen.geom.frame_samples
    reader = VideoFrameReader(
        settings.input_path,
        width,
        height,
        tx_std.fps,
        max_frames=n_est,
        source_fps=settings.source_fps,
        frame_interp=settings.frame_interp,
    )
    try:
        with open(iq_path, "wb", buffering=1024 * 1024) as fh:
            for rgb in reader:
                if cancel.is_set():
                    raise OperationCancelled()
                frame_idx = frames_written
                t0 = frame_idx * tx_std.frame_time
                comp = comp_gen.generate(rgb, frame_idx, settings.overload)
                env = 0.15 + 0.85 * comp
                np.clip(env, 0.02, 1.35, out=env)
                iq_video = vsb.apply(env, use_gpu=settings.use_cuda and gpu.available())
                iq_audio = audio_carrier.generate(t0, frame_samples)
                iq = iq_video + iq_audio
                iq = channel.process(iq, frame_idx, t0)
                _write_iq_chunk(fh, iq, scale, settings.iq_bits)
                frames_written += 1
                pct = 2 + int(43 * frames_written / n_est)
                progress(min(45, pct), f"Передача: кадр {frames_written}/{n_est}")
    finally:
        reader.close()

    if frames_written == 0:
        raise RuntimeError("Не удалось прочитать ни одного кадра из видео.")

    duration = frames_written * tx_std.frame_time
    meta = {
        "sample_rate": fs,
        "iq_bits": settings.iq_bits,
        "scale": scale,
        "frames": frames_written,
        "frame_samples": frame_samples,
        "duration": duration,
        "tx_standard": tx_std.key,
        "tx_color": tx_color.system.value,
        "lines": tx_std.lines,
        "has_audio": bool(settings.has_audio and audio is not None),
        "sound_offset_mhz": tx_std.sound_offset_mhz,
        "sample_format": "interleaved_iq",
    }
    with open(iq_path.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    bits_text = "16 бит" if settings.iq_bits == 16 else "8 бит"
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
) -> Tuple[Path, Path, str, int]:
    fs = int(meta["sample_rate"])
    bits = int(meta["iq_bits"])
    scale = float(meta["scale"])
    dtype = "<i2" if bits == 16 else np.int8
    total_expected = int(meta["frames"]) * int(meta["frame_samples"])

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
    has_iq_audio = bool(meta.get("has_audio", False))
    if settings.distort_audio and has_iq_audio:
        audio_dec = AudioDecoder(settings, fs)
        if vhs_profile is not None:
            vhs_audio = VHSAudioStage(vhs_profile, audio_dec.fs_dec)
        audio_fh = open(audio_raw_path, "wb", buffering=1024 * 1024)
    elif not settings.distort_audio and settings.has_audio:
        log("Звук будет взят из исходника без эфирных искажений.")
    else:
        log("Звуковая дорожка отсутствует.")

    video_path = temp_dir / "video.mp4"
    chunk_samples = max(4096, int(fs * 0.20))
    processed = 0
    written_frames = 0
    iq_path = temp_dir / "iq.i16" if bits == 16 else temp_dir / "iq.i8"

    try:
        with open(iq_path, "rb", buffering=1024 * 1024) as iq_fh:
            with RawVideoEncoder(video_path, out_w, out_h, settings.output_fps) as encoder:
                while processed < total_expected:
                    if cancel.is_set():
                        raise OperationCancelled()
                    iq = _read_iq_chunk(iq_fh, chunk_samples, dtype, scale)
                    if iq.size == 0:
                        break
                    start = processed
                    comp_full, comp_luma, iq_shift = front.process_chunk(iq, start)
                    if vhs_video is not None:
                        comp_full, comp_luma = vhs_video.process(comp_full, comp_luma)
                    fields = video.feed(comp_full, comp_luma, start)
                    for _field_idx, frame in fields:
                        encoder.write(frame)
                        written_frames += 1
                    if audio_dec is not None and audio_fh is not None:
                        audio = audio_dec.process(iq_shift, start)
                        if vhs_audio is not None and audio.size:
                            audio = vhs_audio.process(audio)
                        if audio.size:
                            audio_fh.write(audio.astype("<f4").tobytes())
                    processed += iq.size
                    pct = 45 + int(50 * processed / max(1, total_expected))
                    progress(min(95, pct), f"Приём: {processed/fs:.2f} / {total_expected/fs:.2f} с")
                # Flush the last partial field.
                for _field_idx, frame in video.flush(processed):
                    encoder.write(frame)
                    written_frames += 1
    finally:
        if audio_fh is not None:
            audio_fh.close()

    log(f"Декодировано полей: {written_frames}.")
    if written_frames == 0:
        raise RuntimeError("Приёмник не смог декодировать ни одного поля.")

    # Mux audio and video.
    audio_mode = "none"
    audio_rate = 0
    if audio_dec is not None and audio_fh is not None and audio_raw_path.stat().st_size > 0:
        audio_mode = "raw"
        audio_rate = int(round(audio_dec.fs_dec))
    elif settings.has_audio and not settings.distort_audio:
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
) -> str:
    """Run the complete transmit → IQ → receive → MP4 pipeline."""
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
    settings.validate()

    output = _normalise_output_path(settings.output_path)
    if output == Path(settings.input_path).resolve():
        raise ValueError("Выходной файл не должен совпадать с исходным.")
    temp_root = TEMP_DIR.resolve()
    if output == temp_root or temp_root in output.parents:
        raise ValueError("Выходной файл не должен находиться в папке temp.")
    output.parent.mkdir(parents=True, exist_ok=True)

    prepare_temp_dir()
    _check_space(settings, log)
    progress(1, "Подготовка")
    log(settings.summary())

    start_time = time.time()
    with TempWorkspace("secum_") as temp_dir:
        iq_path = temp_dir / ("iq.i16" if settings.iq_bits == 16 else "iq.i8")
        meta = _transmit(settings, iq_path, log, progress, cancel)
        log(f"Тракт передатчика готов за {time.time() - start_time:.1f} с")
        progress(45, "IQ записан, начинаю приём")
        video_path, audio_raw_path, audio_mode, audio_rate = _receive(
            settings, meta, temp_dir, log, progress, cancel
        )
        progress(96, "Сборка итогового файла")
        try:
            mux_final(
                str(video_path),
                str(output),
                audio_mode=audio_mode,
                audio_path=str(audio_raw_path) if audio_mode == "raw" else "",
                audio_rate=audio_rate,
                source_path=settings.input_path,
            )
        except Exception:
            try:
                output.unlink(missing_ok=True)
            except Exception:
                pass
            raise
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
    width, height = 720, tx_std.active_lines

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
    frame_idx0 = max(0, int(math.floor(target_time * tx_std.fps)) - 4)
    n_frames = min(10, max(6, n_total_est - frame_idx0))
    frame_idx0 = min(frame_idx0, max(0, n_total_est - n_frames))
    t0 = frame_idx0 * tx_std.frame_time
    n_frames = min(n_frames, max(4, n_total_est - frame_idx0))

    log(
        f"Превью: {tx_std.key}/{tx_color.system.value} → "
        f"{rx_std.key}/{rx_color.system.value}, поле {target_field} "
        f"({target_time:.3f} с)"
    )

    comp_gen = CompositeGenerator(tx_std, tx_color, fs)
    vsb = VSBFilter(tx_std, fs, comp_gen.geom.frame_samples)
    channel = ChannelSimulator(settings, fs, use_gpu=settings.use_cuda and gpu.available())
    reader = VideoFrameReader(
        settings.input_path,
        width,
        height,
        tx_std.fps,
        start_time=t0,
        max_frames=n_frames,
        source_fps=settings.source_fps,
        frame_interp=settings.frame_interp,
    )
    source_frames: List[np.ndarray] = []
    iq_parts: List[np.ndarray] = []
    try:
        for i, rgb in enumerate(reader):
            source_frames.append(rgb.copy())
            frame_idx = frame_idx0 + i
            comp = comp_gen.generate(rgb, frame_idx, settings.overload)
            env = 0.15 + 0.85 * comp
            np.clip(env, 0.02, 1.35, out=env)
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

    source = _source_frame_for_time(source_frames, frame_idx0, actual_time, tx_std.fps)
    return PreviewResult(
        source=source,
        received=received,
        time=actual_time,
        field_index=actual_field,
        tx_frame_index=frame_idx0,
        gpu_text=gpu.status_text(),
    )
