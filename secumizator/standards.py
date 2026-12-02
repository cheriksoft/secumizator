"""Broadcast television standards used by Secumizator.

The numbers in this module follow the classic OIRT/CCIR/ITU analogue TV
tables: channel width, vision bandwidth, sound-carrier spacing, vestigial
sideband width, line count and field rate.  The simulation is deliberately
"physically flavoured" rather than a certified broadcast modulators, but the
timing and spectra are kept realistic enough that PAL/SECAM/NTSC decoders
behave like their analogue ancestors.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


class ColorSystem(str, Enum):
    PAL = "PAL"
    SECAM = "SECAM"
    NTSC = "NTSC"
    # MESECAM is the SECAM-on-VHS colour system: SECAM FM chroma with a
    # PAL-like burst/colour-under arrangement.  It is included as a selectable
    # image colour system and is most useful together with VHS playback.
    MESECAM = "MESECAM"

    @property
    def label(self) -> str:
        return {
            "PAL": "PAL",
            "SECAM": "SECAM",
            "NTSC": "NTSC",
            "MESECAM": "MESECAM",
        }[self.value]


@dataclass(frozen=True)
class BroadcastStandard:
    key: str
    channel_mhz: float
    video_bw_mhz: float
    sound_offset_mhz: float
    vestige_mhz: float
    lines: int
    band: str
    fps: float
    default_color: ColorSystem
    note: str = ""

    # ------------------------------------------------------------------
    # Derived timing
    # ------------------------------------------------------------------
    @property
    def frame_time(self) -> float:
        return 1.0 / self.fps

    @property
    def field_rate(self) -> float:
        return self.fps * 2.0

    @property
    def field_time(self) -> float:
        return 1.0 / self.field_rate

    @property
    def line_time(self) -> float:
        return 1.0 / (self.fps * self.lines)

    @property
    def active_lines(self) -> int:
        return 576 if self.lines == 625 else 480

    @property
    def field_active_lines(self) -> int:
        return self.active_lines // 2

    @property
    def vblank_lines(self) -> int:
        # Number of full lines between the field start and the first active
        # line.  Odd fields carry an additional half-line interlace offset.
        return 23 if self.lines == 625 else 20

    @property
    def field_start_lines(self) -> float:
        return self.lines / 2.0

    @property
    def sync_us(self) -> float:
        return 4.7

    @property
    def backporch_us(self) -> float:
        # Includes the colour burst.  The exact split is not important for
        # the simulation, but it keeps the active picture in the right place.
        return 5.7 if self.lines == 625 else 4.7

    @property
    def active_us(self) -> float:
        return 52.0 if self.lines == 625 else 52.6

    @property
    def frontporch_us(self) -> float:
        return self.line_time * 1e6 - self.sync_us - self.backporch_us - self.active_us

    @property
    def burst_start_us(self) -> float:
        return 0.6

    @property
    def burst_cycles(self) -> int:
        return 10 if self.lines == 625 else 9

    @property
    def sound_deviation_khz(self) -> float:
        return 50.0 if self.lines == 625 else 25.0

    @property
    def preemphasis_us(self) -> float:
        return 50.0 if self.lines == 625 else 75.0

    @property
    def frame_rate_text(self) -> str:
        return "25" if self.lines == 625 else "30000/1001"

    @property
    def negative_modulation(self) -> bool:
        """True for the normal negative vision modulation.

        System L (France) is the positive-modulation exception.  The sound
        carrier of L is also AM in reality; this project keeps FM sound for
        all systems as noted in the README.
        """
        return self.key != "L"

    def __str__(self) -> str:
        return (
            f"{self.key} · {self.channel_mhz:g} МГц · {self.lines} стр. · "
            f"{self.video_bw_mhz:g}/{self.sound_offset_mhz:g} МГц"
        )


# Channel data from the table supplied by the task.
# key, channel, video BW, sound offset, vestige, lines, band
_TABLE = [
    ("B", 7.0, 5.0, 5.5, 0.75, 625, "МВ", ColorSystem.PAL),
    # System D is the default choice of this build, with SECAM colour.
    ("D", 8.0, 6.0, 6.5, 0.75, 625, "МВ", ColorSystem.SECAM),
    ("G", 8.0, 5.0, 5.5, 0.75, 625, "ДМВ", ColorSystem.PAL),
    ("H", 8.0, 5.0, 5.5, 1.25, 625, "ДМВ", ColorSystem.PAL),
    ("I", 8.0, 5.5, 5.9996, 1.25, 625, "ДМВ", ColorSystem.PAL),
    ("K", 8.0, 6.0, 6.5, 0.75, 625, "ДМВ", ColorSystem.SECAM),
    ("K'", 8.0, 6.0, 6.5, 1.25, 625, "ДМВ", ColorSystem.SECAM),
    ("L", 8.0, 6.0, 6.5, 1.25, 625, "МВ/ДМВ", ColorSystem.SECAM),
    ("M", 6.0, 4.2, 4.5, 0.75, 525, "МВ/ДМВ", ColorSystem.NTSC),
    ("N", 6.0, 4.2, 4.5, 0.75, 525, "МВ/ДМВ", ColorSystem.PAL),
]

FPS_625 = 25.0
FPS_525 = 30000.0 / 1001.0

STANDARDS: Dict[str, BroadcastStandard] = {}
for _key, _ch, _vbw, _snd, _vest, _lines, _band, _color in _TABLE:
    STANDARDS[_key] = BroadcastStandard(
        key=_key,
        channel_mhz=_ch,
        video_bw_mhz=_vbw,
        sound_offset_mhz=_snd,
        vestige_mhz=_vest,
        lines=_lines,
        band=_band,
        fps=FPS_625 if _lines == 625 else FPS_525,
        default_color=_color,
        note="",
    )


def get_standard(key: str) -> BroadcastStandard:
    key = key.strip()
    # Accept the prime in several spellings.
    key = key.replace("’", "'").replace("`", "'")
    if key not in STANDARDS:
        raise KeyError(f"Unknown broadcast standard: {key!r}")
    return STANDARDS[key]


def standard_choices() -> List[BroadcastStandard]:
    return list(STANDARDS.values())


@dataclass(frozen=True)
class ColorParams:
    system: ColorSystem
    fsc: float                 # colour subcarrier / burst frequency
    burst_phase_deg: float     # nominal burst phase (for documentation)
    secam_db: float = 4.25e6   # SECAM Db centre
    secam_dr: float = 4.40625e6
    secam_dev_db: float = 230e3
    secam_dev_dr: float = 280e3

    @property
    def is_secam(self) -> bool:
        return self.system in (ColorSystem.SECAM, ColorSystem.MESECAM)

    @property
    def is_mesecam(self) -> bool:
        return self.system is ColorSystem.MESECAM


def color_params(system: ColorSystem | str, standard: BroadcastStandard) -> ColorParams:
    if isinstance(system, str):
        system = ColorSystem(system.upper())

    if system is ColorSystem.PAL:
        if standard.lines == 625:
            fsc = 4.43361875e6
        elif standard.key == "M":
            # PAL-M (Brazil)
            fsc = 3.57561149e6
        elif standard.key == "N":
            # PAL-N (Argentina, Paraguay, Uruguay)
            fsc = 3.58205625e6
        else:
            fsc = 3.5795454545e6
        return ColorParams(system, fsc, 135.0)

    if system is ColorSystem.NTSC:
        # "NTSC 4.43" is a real (mostly studio) variant; keep it available.
        fsc = 4.43361875e6 if standard.lines == 625 else 3.5795454545e6
        return ColorParams(system, fsc, 180.0)

    # SECAM is normally a 625-line system.  For 525-line experiments the
    # classic 4.25/4.40625 MHz pair is still used; the result is artistic.
    # MESECAM keeps the same FM chroma centres but uses a PAL-like burst.
    return ColorParams(
        system=system,
        fsc=4.43361875e6,
        burst_phase_deg=135.0 if system is ColorSystem.MESECAM else 0.0,
        secam_db=4.25e6,
        secam_dr=4.40625e6,
        secam_dev_db=230e3,
        secam_dev_dr=280e3,
    )


def tx_sample_rate(standard: BroadcastStandard, color: ColorParams) -> int:
    """Return the RF/IF sample rate used for composite generation.

    The carrier is centred at 0 Hz.  Four samples per colour subcarrier keep
    the quadrature demodulator comfortable.  The rate is rounded to an exact
    multiple of the field rate so that frame/field sample counts are integers.
    This is important for long videos: otherwise the 0.04/0.5-sample rounding
    residual accumulates and the receiver sampling window drifts into the
    right-hand blanking interval after tens of seconds.
    """
    base = 4.0 * color.fsc
    # Ensure enough bandwidth for the vision sideband and the sound carrier.
    min_rate = 2.0 * (max(standard.video_bw_mhz, standard.sound_offset_mhz) * 1e6 + 0.8e6)
    rate = max(base, min_rate)
    if standard.lines == 625:
        step = 50  # 625/50 field rate
    else:
        step = 60000  # 59.94 field rate = 60000/1001
    return int(round(rate / float(step)) * step)


def describe_standard(standard: BroadcastStandard, color: ColorParams) -> str:
    return (
        f"{standard.key}: канал {standard.channel_mhz:g} МГц, "
        f"видео {standard.video_bw_mhz:g} МГц, звук +{standard.sound_offset_mhz:g} МГц, "
        f"остаточная БП {standard.vestige_mhz:g} МГц; "
        f"{standard.lines} строк, {standard.fps:.3f} кадр/с; "
        f"цвет {color.system.value}, поднесущая {color.fsc/1e6:.5f} МГц"
    )
