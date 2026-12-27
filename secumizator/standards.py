"""Broadcast television standards used by Secumizator.

The numbers in this module follow the classic OIRT/CCIR/ITU analogue TV
tables: channel width, vision bandwidth, sound-carrier spacing, vestigial
sideband width, line count and field rate.  The simulation is deliberately
"physically flavoured" rather than a certified broadcast modulators, but the
timing and spectra are kept realistic enough that PAL/SECAM/NTSC decoders
behave like their analogue ancestors.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Dict, List, Optional


class ColorSystem(str, Enum):
    PAL = "PAL"
    SECAM = "SECAM"
    NTSC = "NTSC"
    # MESECAM is the SECAM-on-VHS colour system: SECAM FM chroma with a
    # PAL-like burst/colour-under arrangement.  It is included as a selectable
    # image colour system and is most useful together with VHS playback.
    MESECAM = "MESECAM"
    # Historical monochrome services (405, 819 mono, mechanical TV, analogue
    # HD) use no colour subcarrier at all.
    MONO = "MONO"

    @property
    def label(self) -> str:
        return {
            "PAL": "PAL",
            "SECAM": "SECAM",
            "NTSC": "NTSC",
            "MESECAM": "MESECAM",
            "MONO": "MONO",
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
    interlaced: bool = True
    active_lines_override: int = 0
    vblank_lines_override: int = 0
    sync_us_override: Optional[float] = None
    backporch_us_override: Optional[float] = None
    active_us_override: Optional[float] = None
    burst_cycles_override: Optional[int] = None
    sound_deviation_khz_override: Optional[float] = None
    preemphasis_us_override: Optional[float] = None
    negative_modulation_override: Optional[bool] = None
    aspect_ratio: float = 4.0 / 3.0
    display_width: int = 720
    has_sound: bool = True
    sound_modulation: str = "fm"       # fm / am
    sound_in_iq: bool = True           # False: separate AM radio sound
    sound_bandwidth_khz: float = 15.0
    sound_amplitude: float = 0.085
    am_depth: float = 0.8

    # ------------------------------------------------------------------
    # Derived timing
    # ------------------------------------------------------------------
    @property
    def frame_time(self) -> float:
        return 1.0 / self.fps

    @property
    def field_rate(self) -> float:
        return self.fps * (2.0 if self.interlaced else 1.0)

    @property
    def field_time(self) -> float:
        return 1.0 / self.field_rate

    @property
    def line_time(self) -> float:
        return 1.0 / (self.fps * self.lines)

    @property
    def active_lines(self) -> int:
        if self.active_lines_override:
            return int(self.active_lines_override)
        if self.lines == 625:
            return 576
        if self.lines == 525:
            return 480
        return max(2, self.lines - 2 * self.vblank_lines)

    @property
    def field_active_lines(self) -> int:
        if not self.interlaced:
            return self.active_lines
        return self.active_lines // 2

    @property
    def output_fps(self) -> float:
        return self.field_rate if self.interlaced else self.fps

    @property
    def vblank_lines(self) -> int:
        # Number of full lines between the field start and the first active
        # line.  Odd fields carry an additional half-line interlace offset.
        if self.vblank_lines_override:
            return int(self.vblank_lines_override)
        return 23 if self.lines == 625 else 20

    @property
    def field_start_lines(self) -> float:
        return self.lines / 2.0 if self.interlaced else float(self.lines)

    @property
    def sync_us(self) -> float:
        if self.sync_us_override is not None:
            return float(self.sync_us_override)
        return 4.7

    @property
    def backporch_us(self) -> float:
        # Includes the colour burst.  The exact split is not important for
        # the simulation, but it keeps the active picture in the right place.
        if self.backporch_us_override is not None:
            return float(self.backporch_us_override)
        return 5.7 if self.lines == 625 else 4.7

    @property
    def active_us(self) -> float:
        if self.active_us_override is not None:
            return float(self.active_us_override)
        return 52.0 if self.lines == 625 else 52.6

    @property
    def frontporch_us(self) -> float:
        return self.line_time * 1e6 - self.sync_us - self.backporch_us - self.active_us

    @property
    def burst_start_us(self) -> float:
        return 0.6

    @property
    def burst_cycles(self) -> int:
        if self.burst_cycles_override is not None:
            return int(self.burst_cycles_override)
        return 10 if self.lines == 625 else 9

    @property
    def sound_deviation_khz(self) -> float:
        if self.sound_deviation_khz_override is not None:
            return float(self.sound_deviation_khz_override)
        return 50.0 if self.lines == 625 else 25.0

    @property
    def preemphasis_us(self) -> float:
        if self.preemphasis_us_override is not None:
            return float(self.preemphasis_us_override)
        return 50.0 if self.lines == 625 else 75.0

    @property
    def frame_rate_text(self) -> str:
        if abs(self.fps - 25.0) < 1e-6:
            return "25"
        if abs(self.fps - 30000.0 / 1001.0) < 0.01:
            return "30000/1001"
        return f"{self.fps:.6g}"

    @property
    def negative_modulation(self) -> bool:
        """True for the normal negative vision modulation.

        System L (France) is the positive-modulation exception.  The sound
        carrier of L is also AM in reality; this project keeps FM sound for
        all systems as noted in the README.
        """
        if self.negative_modulation_override is not None:
            return bool(self.negative_modulation_override)
        return self.key != "L"

    @property
    def sample_rate_step(self) -> int:
        """Integer step used to keep frame/field sample counts exact."""
        fr = self.field_rate
        if (
            abs(fr - 60000.0 / 1001.0) < 0.01
            or abs(fr - 30000.0 / 1001.0) < 0.01
        ):
            return 60000
        return max(1, int(round(2.0 * fr)))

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

# ---------------------------------------------------------------------------
# Historical and experimental services.
#
# The timings are deliberately stored explicitly: 405, 819 and mechanical
# systems do not share the 625-line blanking intervals, and analogue HD uses
# much shorter lines.  The simulation keeps the same composite model; the
# numbers are chosen from the classic line/field standards and are close
# enough to exercise the physical artefacts of each system.
# ---------------------------------------------------------------------------
_HISTORICAL = [
    BroadcastStandard(
        key="A",
        channel_mhz=5.0,
        video_bw_mhz=3.0,
        sound_offset_mhz=3.5,
        vestige_mhz=0.75,
        lines=405,
        band="МВ",
        fps=25.0,
        default_color=ColorSystem.MONO,
        note="405 строк, Великобритания, System A (позитивная модуляция)",
        active_lines_override=376,
        vblank_lines_override=14,
        sync_us_override=4.7,
        backporch_us_override=5.7,
        active_us_override=82.0,
        burst_cycles_override=0,
        negative_modulation_override=False,
        sound_modulation="am",
        sound_bandwidth_khz=10.0,
    ),
    BroadcastStandard(
        key="E",
        channel_mhz=14.0,
        video_bw_mhz=10.0,
        sound_offset_mhz=11.15,
        vestige_mhz=2.0,
        lines=819,
        band="МВ/ДМВ",
        fps=25.0,
        default_color=ColorSystem.MONO,
        note="819 строк, Франция, System E (позитивная модуляция)",
        active_lines_override=738,
        vblank_lines_override=40,
        sync_us_override=4.0,
        backporch_us_override=4.0,
        active_us_override=40.0,
        burst_cycles_override=0,
        negative_modulation_override=False,
        sound_modulation="am",
        sound_bandwidth_khz=10.0,
    ),
    BroadcastStandard(
        key="F",
        channel_mhz=7.0,
        video_bw_mhz=5.0,
        sound_offset_mhz=5.5,
        vestige_mhz=0.75,
        lines=819,
        band="МВ",
        fps=25.0,
        default_color=ColorSystem.MONO,
        note="819 строк, Бельгия, System F (позитивная модуляция)",
        active_lines_override=738,
        vblank_lines_override=40,
        sync_us_override=4.7,
        backporch_us_override=5.7,
        active_us_override=38.0,
        burst_cycles_override=0,
        negative_modulation_override=False,
        sound_modulation="am",
        sound_bandwidth_khz=10.0,
    ),
    BroadcastStandard(
        key="MECH30",
        channel_mhz=0.1,
        video_bw_mhz=1.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        sound_modulation="am",
        sound_in_iq=False,
        sound_bandwidth_khz=9.0,
        lines=30,
        band="КВ",
        fps=12.5,
        default_color=ColorSystem.MONO,
        note="30 строк, механическое телевидение (Baird), progressive",
        interlaced=False,
        active_lines_override=24,
        vblank_lines_override=3,
        sync_us_override=160.0,
        backporch_us_override=240.0,
        active_us_override=2100.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        has_sound=True,
    ),
    BroadcastStandard(
        key="MECH60",
        channel_mhz=0.1,
        video_bw_mhz=2.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        sound_modulation="am",
        sound_in_iq=False,
        sound_bandwidth_khz=9.0,
        lines=60,
        band="КВ",
        fps=12.5,
        default_color=ColorSystem.MONO,
        note="60 строк, механическое телевидение, progressive",
        interlaced=False,
        active_lines_override=48,
        vblank_lines_override=6,
        sync_us_override=120.0,
        backporch_us_override=160.0,
        active_us_override=1000.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        has_sound=True,
    ),
    BroadcastStandard(
        key="MECH120",
        channel_mhz=0.1,
        video_bw_mhz=3.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        sound_modulation="am",
        sound_in_iq=False,
        sound_bandwidth_khz=9.0,
        lines=120,
        band="КВ",
        fps=25.0,
        default_color=ColorSystem.MONO,
        note="120 строк, механическое телевидение, progressive",
        interlaced=False,
        active_lines_override=96,
        vblank_lines_override=12,
        sync_us_override=30.0,
        backporch_us_override=50.0,
        active_us_override=240.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        has_sound=True,
    ),
    BroadcastStandard(
        key="MECH180",
        channel_mhz=0.1,
        video_bw_mhz=4.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        sound_modulation="am",
        sound_in_iq=False,
        sound_bandwidth_khz=9.0,
        lines=180,
        band="КВ",
        fps=25.0,
        default_color=ColorSystem.MONO,
        note="180 строк, механическое телевидение, progressive",
        interlaced=False,
        active_lines_override=144,
        vblank_lines_override=18,
        sync_us_override=20.0,
        backporch_us_override=30.0,
        active_us_override=160.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        has_sound=True,
    ),
    BroadcastStandard(
        key="HD1035",
        channel_mhz=20.0,
        video_bw_mhz=20.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        lines=1035,
        band="ДМВ",
        fps=30000.0 / 1001.0,
        default_color=ColorSystem.MONO,
        note="1035 строк, аналоговый HD (SMPTE 240M), 16:9",
        active_lines_override=966,
        vblank_lines_override=22,
        sync_us_override=2.0,
        backporch_us_override=3.0,
        active_us_override=26.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        aspect_ratio=16.0 / 9.0,
        display_width=960,
        has_sound=False,
    ),
    BroadcastStandard(
        key="HD1080",
        channel_mhz=20.0,
        video_bw_mhz=20.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        lines=1080,
        band="ДМВ",
        fps=25.0,
        default_color=ColorSystem.MONO,
        note="1080 строк, аналоговый HD 1080i50, 16:9",
        active_lines_override=1036,
        vblank_lines_override=22,
        sync_us_override=2.0,
        backporch_us_override=3.0,
        active_us_override=31.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        aspect_ratio=16.0 / 9.0,
        display_width=960,
        has_sound=False,
    ),
    BroadcastStandard(
        key="HD1080_60",
        channel_mhz=20.0,
        video_bw_mhz=20.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        lines=1080,
        band="ДМВ",
        fps=30000.0 / 1001.0,
        default_color=ColorSystem.MONO,
        note="1080 строк, аналоговый HD 1080i60, 16:9",
        active_lines_override=1036,
        vblank_lines_override=22,
        sync_us_override=2.0,
        backporch_us_override=3.0,
        active_us_override=25.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        aspect_ratio=16.0 / 9.0,
        display_width=960,
        has_sound=False,
    ),
    BroadcastStandard(
        key="HD1250",
        channel_mhz=20.0,
        video_bw_mhz=20.0,
        sound_offset_mhz=0.0,
        vestige_mhz=0.0,
        lines=1250,
        band="ДМВ",
        fps=25.0,
        default_color=ColorSystem.MONO,
        note="1250 строк, аналоговый HD (HD-MAC), 16:9",
        active_lines_override=1152,
        vblank_lines_override=49,
        sync_us_override=2.0,
        backporch_us_override=3.0,
        active_us_override=26.0,
        burst_cycles_override=0,
        sound_deviation_khz_override=0.0,
        preemphasis_us_override=0.0,
        aspect_ratio=16.0 / 9.0,
        display_width=960,
        has_sound=False,
    ),
]

for _std in _HISTORICAL:
    STANDARDS[_std.key] = _std

# System L (France, 625 lines) also used positive video modulation and AM
# sound in reality; keep it consistent with the historical services.
STANDARDS["L"] = replace(
    STANDARDS["L"],
    sound_modulation="am",
    sound_bandwidth_khz=10.0,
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

    if system is ColorSystem.MONO:
        return ColorParams(
            system=system,
            fsc=0.0,
            burst_phase_deg=0.0,
        )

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


def sound_compatible(
    tx_std: BroadcastStandard, rx_std: BroadcastStandard
) -> bool:
    """Whether a receiver set to ``rx_std`` can hear ``tx_std``'s sound.

    Both ends must have a sound service and use the same delivery path
    (in-vision IQ carrier vs. a separate AM radio channel), modulation,
    carrier spacing, deviation and pre-emphasis.  Video standards that share
    sound parameters (for example D and K) remain compatible; changing D
    (+6.5 MHz) to B (+5.5 MHz) loses the sound just like a real TV.
    """
    if not (tx_std.has_sound and rx_std.has_sound):
        return False
    if bool(tx_std.sound_in_iq) != bool(rx_std.sound_in_iq):
        return False
    if str(tx_std.sound_modulation).lower() != str(
        rx_std.sound_modulation
    ).lower():
        return False
    if abs(float(tx_std.sound_offset_mhz) - float(rx_std.sound_offset_mhz)) > 0.05:
        return False
    if abs(float(tx_std.sound_deviation_khz) - float(rx_std.sound_deviation_khz)) > 1.0:
        return False
    if abs(float(tx_std.preemphasis_us) - float(rx_std.preemphasis_us)) > 1.0:
        return False
    return True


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
    step = standard.sample_rate_step
    return int(round(rate / float(step)) * step)


def describe_standard(standard: BroadcastStandard, color: ColorParams) -> str:
    return (
        f"{standard.key}: канал {standard.channel_mhz:g} МГц, "
        f"видео {standard.video_bw_mhz:g} МГц, звук +{standard.sound_offset_mhz:g} МГц, "
        f"остаточная БП {standard.vestige_mhz:g} МГц; "
        f"{standard.lines} строк, {standard.fps:.3f} кадр/с; "
        f"цвет {color.system.value}, поднесущая {color.fsc/1e6:.5f} МГц"
    )
