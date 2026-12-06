"""User-facing settings and derived RF/channel parameters."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict

from .standards import (
    BroadcastStandard,
    ColorParams,
    ColorSystem,
    color_params,
    get_standard,
)


@dataclass
class RenderSettings:
    # Files
    input_path: str = ""
    output_path: str = ""

    # Transmitter / receiver standards.  The product default is SECAM D.
    tx_standard: str = "D"
    tx_color: str = "SECAM"
    rx_standard: str = "D"
    rx_color: str = "SECAM"

    # Analogue channel controls.  All "amount" controls are 0..100.
    distance_km: float = 20.0
    noise: float = 10.0
    ghosting: float = 10.0
    interference: float = 0.0
    impulse: float = 0.0
    hum: float = 0.0
    bandwidth: float = 100.0
    sync_jitter: float = 0.0
    freq_offset_khz: float = 0.0

    # Transmitter nonlinearity and tape stage.
    overload: float = 0.0
    vhs_mode: str = "off"          # off / sp / lp / ep / svhs
    vhs_noise: float = 25.0        # tape wear / noise, 0..100

    # SECAM decoder character: colour flares and Y/C cross-talk.
    secam_flare: float = 30.0      # 0..100, edge flare strength
    secam_crosstalk: float = 40.0  # 0..100, luma/chroma cross-talk

    # Frame-rate conversion when source fps != transmitter fps.
    # Blend is the fast, robust temporal interpolation used by default; mci
    # is available for difficult standards conversions but is much slower.
    frame_interp: str = "blend"    # blend / mci / off

    # Processing
    iq_bits: int = 16
    use_cuda: bool = True
    distort_audio: bool = True
    seed: int = 20261202

    # Preview
    preview_time: float = 0.0

    # Populated by probing; not part of the UI.
    duration: float = 0.0
    has_audio: bool = False
    source_width: int = 0
    source_height: int = 0
    source_fps: float = 0.0

    # ------------------------------------------------------------------
    # Validation / convenience
    # ------------------------------------------------------------------
    def validate(self, require_output: bool = True) -> None:
        if not self.input_path:
            raise ValueError("Не выбран входной видеофайл.")
        if not Path(self.input_path).is_file():
            raise ValueError(f"Входной файл не найден: {self.input_path}")
        if require_output and not self.output_path:
            raise ValueError("Не выбран выходной файл.")
        if self.iq_bits not in (8, 16):
            raise ValueError("Разрядность IQ должна быть 8 или 16 бит.")
        if not (0.0 <= self.noise <= 100.0):
            raise ValueError("Шум должен быть в диапазоне 0..100.")
        if not (0.0 <= self.ghosting <= 100.0):
            raise ValueError("Переотражения должны быть в диапазоне 0..100.")
        if not (0.0 <= self.interference <= 100.0):
            raise ValueError("Помехи должны быть в диапазоне 0..100.")
        if not (0.0 <= self.impulse <= 100.0):
            raise ValueError("Импульсные помехи должны быть в диапазоне 0..100.")
        if not (0.0 <= self.hum <= 100.0):
            raise ValueError("Сетевой фон должен быть в диапазоне 0..100.")
        if not (0.0 <= self.bandwidth <= 200.0):
            raise ValueError("Полоса приёмника должна быть в диапазоне 0..200%.")
        if not (0.0 <= self.sync_jitter <= 100.0):
            raise ValueError("Дрожание синхронизации должно быть в диапазоне 0..100.")
        if not (-5000.0 <= self.freq_offset_khz <= 5000.0):
            raise ValueError("Сдвиг частоты должен быть в диапазоне ±5000 кГц.")
        if not (0.0 <= float(self.overload) <= 100.0):
            raise ValueError("Перегрузка должна быть в диапазоне 0..100.")
        if not (0.0 <= float(self.vhs_noise) <= 100.0):
            raise ValueError("Износ/шум VHS должен быть в диапазоне 0..100.")
        if not (0.0 <= float(self.secam_flare) <= 100.0):
            raise ValueError("СЕКАМ-факелы должны быть в диапазоне 0..100.")
        if not (0.0 <= float(self.secam_crosstalk) <= 100.0):
            raise ValueError("СЕКАМ Y/C-помехи должны быть в диапазоне 0..100.")
        if self.vhs_mode not in ("off", "sp", "lp", "ep", "svhs"):
            raise ValueError("Неизвестный режим VHS.")
        if self.frame_interp not in ("blend", "mci", "off"):
            raise ValueError("Неизвестный режим интерполяции FPS.")
        if self.duration <= 0:
            raise ValueError("Не удалось определить длительность видео.")

    @property
    def tx_std_obj(self) -> BroadcastStandard:
        return get_standard(self.tx_standard)

    @property
    def rx_std_obj(self) -> BroadcastStandard:
        return get_standard(self.rx_standard)

    @property
    def tx_color_obj(self) -> ColorParams:
        return color_params(ColorSystem(self.tx_color), self.tx_std_obj)

    @property
    def rx_color_obj(self) -> ColorParams:
        return color_params(ColorSystem(self.rx_color), self.rx_std_obj)

    @property
    def snr_db(self) -> float:
        """Effective channel SNR shown to the user and used for noise."""
        # Distance loss and the manual "noise" control act together.
        snr = 55.0 - 0.30 * float(self.distance_km) - 0.40 * float(self.noise)
        return max(-15.0, min(58.0, snr))

    @property
    def freq_offset_hz(self) -> float:
        return float(self.freq_offset_khz) * 1000.0

    @property
    def output_fps(self) -> float:
        return float(self.rx_std_obj.output_fps)

    @property
    def output_size(self) -> tuple[int, int]:
        std = self.rx_std_obj
        return (int(std.display_width), int(std.active_lines))

    @property
    def output_sar(self) -> str:
        std = self.rx_std_obj
        width, height = self.output_size
        aspect = Fraction(std.aspect_ratio).limit_denominator(100)
        sar = (aspect * height / width).limit_denominator(1000)
        return f"{sar.numerator}/{sar.denominator}"

    @property
    def output_fps_arg(self) -> str:
        fps = self.output_fps
        for value, text in (
            (60000.0 / 1001.0, "60000/1001"),
            (30000.0 / 1001.0, "30000/1001"),
            (12.5, "25/2"),
            (25.0, "25"),
            (50.0, "50"),
            (60.0, "60"),
        ):
            if abs(fps - value) < 0.01:
                return text
        return f"{fps:.6f}".rstrip("0").rstrip(".")

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        tx = self.tx_std_obj
        rx = self.rx_std_obj
        tape = "" if self.vhs_mode == "off" else f" | VHS {self.vhs_mode.upper()}"
        flare = ""
        if self.rx_color_obj.is_secam and (
            self.secam_flare > 0 or self.secam_crosstalk > 0
        ):
            flare = (
                f" | SECAM-факелы {self.secam_flare:.0f}%"
                f" / Y/C {self.secam_crosstalk:.0f}%"
            )
        return (
            f"TX {tx.key}/{self.tx_color} {tx.lines}i -> "
            f"RX {rx.key}/{self.rx_color} {rx.lines}i | "
            f"SNR ~ {self.snr_db:.1f} дБ | "
            f"сдвиг {self.freq_offset_khz:+.0f} кГц | "
            f"шум {self.noise:.0f}% | эхо {self.ghosting:.0f}% | "
            f"перегрузка {self.overload:.0f}%{tape}{flare}"
        )


def estimate_iq_bytes(settings: RenderSettings) -> int:
    """Estimate the raw IQ temp-file size (informational)."""
    if settings.duration <= 0:
        return 0
    fs = 0
    try:
        from .standards import tx_sample_rate

        fs = tx_sample_rate(settings.tx_std_obj, settings.tx_color_obj)
    except Exception:
        return 0
    bytes_per_sample = 2 if settings.iq_bits == 8 else 4
    return int(settings.duration * fs * bytes_per_sample)
