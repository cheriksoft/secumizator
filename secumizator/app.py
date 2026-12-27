"""Secumizator GUI and command-line entry point."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import threading
import time
from typing import List, Optional

import numpy as np

from . import __version__, gpu
from .ffmpeg_io import MediaInfo, ffmpeg_version, probe
from .pipeline import (
    OperationCancelled,
    PreviewResult,
    TEMP_DIR,
    clean_temp_dir,
    prepare_temp_dir,
    preview_frame,
    render,
)
from .settings import RenderSettings
from .standards import ColorSystem, STANDARDS, get_standard, standard_choices


# ---------------------------------------------------------------------------
# Qt imports are kept here so that the headless CLI can still be imported on
# systems without a display.  PySide6 itself does not require a display until
# QApplication is created.
# ---------------------------------------------------------------------------
from PySide6.QtCore import QThread, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


QSS = """
QMainWindow, QWidget {
    background-color: #17191e;
    color: #e4e7ec;
    font-family: "Segoe UI", "Noto Sans", sans-serif;
    font-size: 13px;
}
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QGroupBox {
    border: 1px solid #2c313a;
    border-radius: 9px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #8fc7ff;
}
QLineEdit, QComboBox {
    background: #20232a;
    border: 1px solid #363c47;
    border-radius: 5px;
    padding: 4px 6px;
    selection-background-color: #3468a8;
}
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background: #20232a;
    border: 1px solid #363c47;
    selection-background-color: #3468a8;
}
QPushButton {
    background: #262b34;
    border: 1px solid #3b4350;
    border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover { background: #303744; }
QPushButton:pressed { background: #1d2229; }
QPushButton:disabled { color: #68707d; background: #1d2026; }
QPushButton#renderButton {
    background: #24533a;
    border-color: #3c7e58;
    font-weight: 700;
    font-size: 14px;
    padding: 9px 12px;
}
QPushButton#renderButton:hover { background: #2d6647; }
QPushButton#cancelButton {
    background: #4a2628;
    border-color: #7b3b3f;
}
QPushButton#cancelButton:hover { background: #5c2e31; }
QSlider::groove:horizontal {
    height: 5px;
    background: #2b3039;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #4f8fe8;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #d8e8ff;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QProgressBar {
    background: #1b1e24;
    border: 1px solid #333944;
    border-radius: 5px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background: #3c7e58;
    border-radius: 4px;
}
QPlainTextEdit {
    background: #0f1115;
    border: 1px solid #2a2f38;
    border-radius: 6px;
    color: #b9c1cc;
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 12px;
}
QLabel#titleLabel {
    font-size: 24px;
    font-weight: 800;
    color: #e8f2ff;
    letter-spacing: 2px;
}
QLabel#subtitleLabel { color: #7f8a99; }
QLabel#smallHint { color: #7f8a99; font-size: 11px; }
QLabel#warnLabel { color: #ff9d7a; font-size: 11px; }
QLabel#valueLabel { color: #8fc7ff; font-weight: 600; }
QCheckBox { spacing: 6px; }
QStatusBar { background: #111317; color: #7f8a99; }
QSplitter::handle { background: #22262e; }
"""


# ---------------------------------------------------------------------------
# Small widgets
# ---------------------------------------------------------------------------
class LabeledSlider(QWidget):
    valueChangedFloat = Signal(float)

    def __init__(
        self,
        title: str,
        minimum: float,
        maximum: float,
        value: float,
        unit: str = "",
        decimals: int = 0,
        scale: int = 1,
        signed: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.unit = unit
        self.decimals = decimals
        self.scale = scale
        self.signed = signed
        self._min = minimum
        self._max = maximum

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)
        top = QHBoxLayout()
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("color: #c7d0dc;")
        self.value_label = QLabel()
        self.value_label.setObjectName("valueLabel")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value_label.setMinimumWidth(92)
        top.addWidget(self.title_label, 1)
        top.addWidget(self.value_label, 0)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(round(minimum * scale)), int(round(maximum * scale)))
        self.slider.setValue(int(round(value * scale)))
        self.slider.setTracking(True)
        layout.addWidget(self.slider)
        self.slider.valueChanged.connect(self._on_slider)
        self._on_slider(self.slider.value())

    def _on_slider(self, raw: int) -> None:
        v = raw / float(self.scale)
        self._update_label(v)
        self.valueChangedFloat.emit(v)

    def _update_label(self, v: float) -> None:
        sign = "+" if self.signed and v > 0 else ""
        self.value_label.setText(f"{sign}{v:.{self.decimals}f} {self.unit}".strip())

    def value(self) -> float:
        return self.slider.value() / float(self.scale)

    def set_value(self, v: float) -> None:
        self.slider.setValue(int(round(v * self.scale)))

    def set_slider_enabled(self, enabled: bool) -> None:
        self.slider.setEnabled(enabled)
        self.title_label.setEnabled(enabled)
        self.value_label.setEnabled(enabled)


class ScaledImageLabel(QLabel):
    def __init__(self, placeholder: str = "Нет кадра", parent=None):
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self._placeholder = placeholder
        self.setText(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(280, 210)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet(
            "background: #0d0f13; border: 1px solid #2a2f38; "
            "border-radius: 7px; color: #596271;"
        )

    def set_image(self, image: QImage) -> None:
        self._image = image
        self.setText("")
        self._update_pixmap()

    def clear_image(self) -> None:
        self._image = None
        self.setPixmap(QPixmap())
        self.setText(self._placeholder)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self) -> None:
        if self._image is None:
            return
        pm = QPixmap.fromImage(self._image)
        if pm.isNull():
            return
        scaled = pm.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)


def numpy_to_qimage(rgb: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(rgb)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return qimg.copy()


def fmt_time(t: float) -> str:
    if not math.isfinite(t):
        return "--:--.---"
    m = int(t // 60)
    s = t - m * 60
    return f"{m:02d}:{s:06.3f}"


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------
class PreviewThread(QThread):
    ok = Signal(object)
    failed = Signal(str)

    def __init__(self, settings: RenderSettings):
        super().__init__()
        self.settings = settings

    def run(self) -> None:
        try:
            result = preview_frame(self.settings)
            self.ok.emit(result)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class RenderThread(QThread):
    progress = Signal(int, str)
    log = Signal(str)
    done = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, settings: RenderSettings):
        super().__init__()
        self.settings = settings
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            out = render(
                self.settings,
                progress_cb=lambda pct, text: self.progress.emit(pct, text),
                log_cb=lambda text: self.log.emit(text),
                cancel_event=self.cancel_event,
            )
            self.done.emit(out)
        except OperationCancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, initial_input: str = ""):
        super().__init__()
        self.setWindowTitle("Secumizator — аналоговый телевизионный полигон")
        self.setMinimumSize(1200, 700)
        self.resize(1480, 920)

        self.media_info: Optional[MediaInfo] = None
        self.preview_thread: Optional[PreviewThread] = None
        self.render_thread: Optional[RenderThread] = None
        self.live_window = None
        self.live_worker = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(450)
        self.preview_timer.timeout.connect(self.start_preview)
        self.last_received_qimage: Optional[QImage] = None
        self.last_source_qimage: Optional[QImage] = None
        self.last_output: str = ""
        self._busy = False
        self._preview_pending = False

        self._build_ui()
        self._connect_signals()
        self._load_initial(initial_input)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)
        main.setContentsMargins(10, 10, 10, 8)
        main.setSpacing(10)

        # ---------------- left column ----------------
        self.left_scroll = QScrollArea()
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setFixedWidth(600)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left_widget = QWidget()
        left = QVBoxLayout(self.left_widget)
        left.setContentsMargins(2, 0, 8, 0)
        left.setSpacing(6)

        title = QLabel("SECUMIZATOR")
        title.setObjectName("titleLabel")
        subtitle = QLabel("композит → IQ → эфир → АЦП → декодер")
        subtitle.setObjectName("subtitleLabel")
        left.addWidget(title)
        left.addWidget(subtitle)

        # Files
        files = QGroupBox("Файлы")
        fl = QVBoxLayout(files)
        fl.setSpacing(5)
        in_row = QHBoxLayout()
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("входной видеофайл")
        self.input_browse = QPushButton("Обзор…")
        in_row.addWidget(self.input_edit, 1)
        in_row.addWidget(self.input_browse)
        fl.addLayout(in_row)
        out_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("итоговый MP4 (уже сжатый)")
        self.output_browse = QPushButton("Обзор…")
        out_row.addWidget(self.output_edit, 1)
        out_row.addWidget(self.output_browse)
        fl.addLayout(out_row)
        self.file_info = QLabel("Файл не выбран")
        self.file_info.setObjectName("smallHint")
        self.file_info.setWordWrap(True)
        fl.addWidget(self.file_info)
        left.addWidget(files)

        # Transmitter
        tx_group = QGroupBox("Передатчик (эфир)")
        tx = QGridLayout(tx_group)
        tx.setHorizontalSpacing(6)
        tx.setVerticalSpacing(5)
        tx.addWidget(QLabel("Стандарт"), 0, 0)
        self.tx_std_combo = QComboBox()
        for std in standard_choices():
            self.tx_std_combo.addItem(
                f"{std.key} · {std.channel_mhz:g} МГц · {std.lines} стр.",
                std.key,
            )
        tx.addWidget(self.tx_std_combo, 0, 1)
        tx.addWidget(QLabel("Цветность"), 1, 0)
        self.tx_color_combo = QComboBox()
        for c in ColorSystem:
            self.tx_color_combo.addItem(c.value, c.value)
        tx.addWidget(self.tx_color_combo, 1, 1)
        tx.addWidget(QLabel("Интерполяция FPS"), 2, 0)
        self.fps_interp_combo = QComboBox()
        self.fps_interp_combo.addItem("Плавная (blend) · быстро", "blend")
        self.fps_interp_combo.addItem("Motion-compensated (mci) · медленно", "mci")
        self.fps_interp_combo.addItem("Выкл · повторы/пропуски", "off")
        self.fps_interp_combo.setCurrentIndex(0)
        tx.addWidget(self.fps_interp_combo, 2, 1)
        self.tx_info = QLabel("")
        self.tx_info.setObjectName("smallHint")
        self.tx_info.setWordWrap(True)
        tx.addWidget(self.tx_info, 3, 0, 1, 2)
        # Product default: SECAM D.
        self.tx_std_combo.setCurrentIndex(self.tx_std_combo.findData("D"))
        self.tx_color_combo.setCurrentIndex(self.tx_color_combo.findData("SECAM"))
        left.addWidget(tx_group)

        # Receiver
        rx_group = QGroupBox("Приёмник (декодер)")
        rx = QGridLayout(rx_group)
        rx.setHorizontalSpacing(6)
        rx.setVerticalSpacing(5)
        rx.addWidget(QLabel("Стандарт"), 0, 0)
        self.rx_std_combo = QComboBox()
        for std in standard_choices():
            self.rx_std_combo.addItem(
                f"{std.key} · {std.channel_mhz:g} МГц · {std.lines} стр.",
                std.key,
            )
        rx.addWidget(self.rx_std_combo, 0, 1)
        rx.addWidget(QLabel("Цветность"), 1, 0)
        self.rx_color_combo = QComboBox()
        for c in ColorSystem:
            self.rx_color_combo.addItem(c.value, c.value)
        rx.addWidget(self.rx_color_combo, 1, 1)
        self.rx_std_combo.setCurrentIndex(self.rx_std_combo.findData("D"))
        self.rx_color_combo.setCurrentIndex(self.rx_color_combo.findData("SECAM"))
        self.rx_info = QLabel("")
        self.rx_info.setObjectName("smallHint")
        self.rx_info.setWordWrap(True)
        rx.addWidget(self.rx_info, 2, 0, 1, 2)
        self.rx_warn = QLabel("")
        self.rx_warn.setObjectName("warnLabel")
        self.rx_warn.setWordWrap(True)
        rx.addWidget(self.rx_warn, 3, 0, 1, 2)
        left.addWidget(rx_group)

        # Distortions
        dist = QGroupBox("Эфир и аналоговые искажения")
        dl = QVBoxLayout(dist)
        dl.setSpacing(1)
        self.s_distance = LabeledSlider(
            "Расстояние до передатчика", 0, 150, 20, "км", decimals=0
        )
        self.s_noise = LabeledSlider("Шум приёмника", 0, 100, 10, "%", decimals=0)
        self.s_ghost = LabeledSlider("Переотражения (эхо)", 0, 100, 10, "%", decimals=0)
        self.s_interf = LabeledSlider("Помехи / соседний канал", 0, 100, 0, "%", decimals=0)
        self.s_impulse = LabeledSlider("Импульсные помехи", 0, 100, 0, "%", decimals=0)
        self.s_hum = LabeledSlider("Сетевой фон 50 Гц", 0, 100, 0, "%", decimals=0)
        self.s_bandwidth = LabeledSlider("Полоса приёмника", 20, 200, 100, "%", decimals=0)
        self.s_offset = LabeledSlider(
            "Сдвиг декодера по частоте", -1000, 1000, 0, "кГц", decimals=0, signed=True
        )
        self.s_jitter = LabeledSlider("Дрожание синхронизации", 0, 100, 0, "%", decimals=0)
        self.s_secam_flare = LabeledSlider(
            "СЕКАМ-факелы (цветовые)", 0, 100, 30, "%", decimals=0
        )
        self.s_secam_flare.setToolTip(
            "Цветные шлейфы и перерегулирование на вертикальных переходах "
            "SECAM. 0 — выключено, больше — заметнее факелы."
        )
        self.s_secam_crosstalk = LabeledSlider(
            "СЕКАМ Y/C-помехи (детали)", 0, 100, 40, "%", decimals=0
        )
        self.s_secam_crosstalk.setToolTip(
            "Перекрёстные помехи яркость↔цветность: ложные цветные штрихи "
            "на мелких деталях, ореолы и мерцание на малоконтрастных участках."
        )
        for s in (
            self.s_distance,
            self.s_noise,
            self.s_ghost,
            self.s_interf,
            self.s_impulse,
            self.s_hum,
            self.s_bandwidth,
            self.s_offset,
            self.s_jitter,
            self.s_secam_flare,
            self.s_secam_crosstalk,
        ):
            dl.addWidget(s)

        derived_row = QHBoxLayout()
        self.snr_label = QLabel("")
        self.snr_label.setObjectName("smallHint")
        self.size_label = QLabel("")
        self.size_label.setObjectName("smallHint")
        self.size_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        derived_row.addWidget(self.snr_label, 1)
        derived_row.addWidget(self.size_label, 1)
        dl.addLayout(derived_row)

        opt_row = QHBoxLayout()
        self.cuda_check = QCheckBox("CUDA")
        self.cuda_check.setToolTip("Использовать CuPy/CUDA для VSB-фильтра и канала")
        self.cuda_check.setChecked(gpu.available())
        self.cuda_check.setEnabled(gpu.available())
        self.audio_check = QCheckBox("Искажать звук через эфир")
        self.audio_check.setChecked(True)
        opt_row.addWidget(self.cuda_check)
        opt_row.addWidget(self.audio_check, 1)
        dl.addLayout(opt_row)

        iq_row = QHBoxLayout()
        iq_row.addWidget(QLabel("IQ"))
        self.iq_combo = QComboBox()
        self.iq_combo.addItem("16 бит — качество", 16)
        self.iq_combo.addItem("8 бит — компактно", 8)
        iq_row.addWidget(self.iq_combo, 1)
        self.reset_btn = QPushButton("Сброс")
        iq_row.addWidget(self.reset_btn)
        dl.addLayout(iq_row)

        # Preview
        preview_group = QGroupBox("Превью")
        pl = QVBoxLayout(preview_group)
        pl.setSpacing(5)
        time_row = QHBoxLayout()
        time_row.addWidget(QLabel("Позиция"))
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, 1000)
        self.time_label = QLabel("00:00.000")
        self.time_label.setObjectName("valueLabel")
        self.time_label.setMinimumWidth(86)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        time_row.addWidget(self.time_slider, 1)
        time_row.addWidget(self.time_label)
        pl.addLayout(time_row)
        prow = QHBoxLayout()
        self.auto_preview = QCheckBox("Авто-превью")
        self.auto_preview.setChecked(True)
        self.preview_btn = QPushButton("Показать кадр")
        self.preview_btn.setEnabled(False)
        prow.addWidget(self.auto_preview)
        prow.addStretch(1)
        prow.addWidget(self.preview_btn)
        pl.addLayout(prow)
        self.preview_info = QLabel("Загрузите видео и нажмите «Показать кадр».")
        self.preview_info.setObjectName("smallHint")
        self.preview_info.setWordWrap(True)
        pl.addWidget(self.preview_info)

        # Overload and VHS tape stage
        vhs_group = QGroupBox("Перегрузка и запись VHS")
        vl = QVBoxLayout(vhs_group)
        vl.setSpacing(3)
        vhs_row = QHBoxLayout()
        vhs_row.addWidget(QLabel("Режим VHS"))
        self.vhs_mode_combo = QComboBox()
        for label, key in (
            ("Выкл", "off"),
            ("VHS SP", "sp"),
            ("VHS LP", "lp"),
            ("VHS EP", "ep"),
            ("S-VHS", "svhs"),
        ):
            self.vhs_mode_combo.addItem(label, key)
        vhs_row.addWidget(self.vhs_mode_combo, 1)
        vl.addLayout(vhs_row)
        self.s_overload = LabeledSlider("Перегрузка / нелинейность", 0, 100, 0, "%", decimals=0)
        self.s_vhs_noise = LabeledSlider("Износ ленты / шум VHS", 0, 100, 25, "%", decimals=0)
        vl.addWidget(self.s_overload)
        vl.addWidget(self.s_vhs_noise)
        vhs_hint = QLabel(
            "VHS стоит между приёмником и цветовым декодером: полоса, шум, "
            "выпадения, головка и wow; звук — узкая дорожка с шипением."
        )
        vhs_hint.setObjectName("smallHint")
        vhs_hint.setWordWrap(True)
        vl.addWidget(vhs_hint)

        left.addWidget(preview_group)
        left.addWidget(vhs_group)
        left.addWidget(dist)
        left.addStretch(1)

        self.left_scroll.setWidget(self.left_widget)
        main.addWidget(self.left_scroll, 0)

        # ---------------- right column ----------------
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(6)

        top_line = QHBoxLayout()
        self.gpu_label = QLabel(gpu.status_text())
        self.gpu_label.setObjectName("smallHint")
        version = ffmpeg_version()
        parts = version.split()
        if len(parts) >= 3 and parts[0].lower().startswith("ffmpeg"):
            date_parts = parts[2].split("-")
            short_version = "FFmpeg " + "-".join(date_parts[:3])
        else:
            short_version = version.split("Copyright", 1)[0].strip()
            if len(short_version) > 50:
                short_version = short_version[:47] + "…"
        self.ffmpeg_label = QLabel(short_version)
        self.ffmpeg_label.setToolTip(version)
        self.ffmpeg_label.setObjectName("smallHint")
        self.ffmpeg_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        top_line.addWidget(self.gpu_label, 1)
        top_line.addWidget(self.ffmpeg_label, 0)
        rv.addLayout(top_line)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(8)
        src_box = QVBoxLayout()
        src_title = QLabel("Источник (до эфира)")
        src_title.setStyleSheet("font-weight: 600; color: #c7d0dc;")
        self.src_sub = QLabel("")
        self.src_sub.setObjectName("smallHint")
        self.source_view = ScaledImageLabel("Исходный кадр появится здесь")
        src_box.addWidget(src_title)
        src_box.addWidget(self.src_sub)
        src_box.addWidget(self.source_view, 1)

        rx_box = QVBoxLayout()
        rx_title = QLabel("Эфир (после АЦП и декодера)")
        rx_title.setStyleSheet("font-weight: 600; color: #9fe0bd;")
        self.rx_sub = QLabel("")
        self.rx_sub.setObjectName("smallHint")
        self.received_view = ScaledImageLabel("Результат приёма появится здесь")
        rx_box.addWidget(rx_title)
        rx_box.addWidget(self.rx_sub)
        rx_box.addWidget(self.received_view, 1)
        self.save_preview_btn = QPushButton("Сохранить принятый кадр…")
        self.save_preview_btn.setEnabled(False)
        rx_box.addWidget(self.save_preview_btn)

        preview_row.addLayout(src_box, 1)
        preview_row.addLayout(rx_box, 1)
        rv.addLayout(preview_row, 1)

        log_group = QGroupBox("Журнал")
        ll = QVBoxLayout(log_group)
        ll.setContentsMargins(6, 6, 6, 6)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        self.log.setMinimumHeight(120)
        self.log.setMaximumHeight(170)
        ll.addWidget(self.log)
        rv.addWidget(log_group, 0)

        # Render controls stay visible at the bottom of the right column.
        render_group = QGroupBox("Запись эфира")
        rl = QVBoxLayout(render_group)
        rl.setSpacing(6)
        self.render_btn = QPushButton("ЗАПУСТИТЬ ЭФИР")
        self.render_btn.setObjectName("renderButton")
        self.render_btn.setEnabled(False)
        rl.addWidget(self.render_btn)
        self.live_btn = QPushButton("ЖИВОЙ ПРИЁМ (без MP4)")
        self.live_btn.setEnabled(False)
        rl.addWidget(self.live_btn)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        rl.addWidget(self.progress_bar)
        self.status_label = QLabel("Готов")
        self.status_label.setObjectName("smallHint")
        self.status_label.setWordWrap(True)
        rl.addWidget(self.status_label)
        bottom_row = QHBoxLayout()
        self.cancel_btn = QPushButton("Отмена")
        self.cancel_btn.setObjectName("cancelButton")
        self.cancel_btn.setEnabled(False)
        self.open_output_btn = QPushButton("Открыть результат")
        self.open_output_btn.setEnabled(False)
        bottom_row.addWidget(self.cancel_btn)
        bottom_row.addWidget(self.open_output_btn)
        rl.addLayout(bottom_row)
        rv.addWidget(render_group, 0)

        main.addWidget(right, 1)

        # Status bar
        self.statusBar().showMessage("Готов")
        temp_label = QLabel(f"temp: {TEMP_DIR}")
        temp_label.setToolTip("Временные IQ/аудиофайлы удаляются после прогона")
        self.statusBar().addPermanentWidget(temp_label)

        self.log.appendPlainText(f"Secumizator {__version__}")
        self.log.appendPlainText(f"GPU: {gpu.status_text()}")
        self.log.appendPlainText(f"FFmpeg: {short_version}")
        self.log.appendPlainText(f"Временная папка: {TEMP_DIR}")
        self.log.appendPlainText("Готов к работе.")

    # ------------------------------------------------------------------
    # Signals / state
    # ------------------------------------------------------------------
    def _connect_signals(self) -> None:
        self.input_browse.clicked.connect(self.browse_input)
        self.output_browse.clicked.connect(self.browse_output)
        self.input_edit.editingFinished.connect(self._on_input_changed)
        self.tx_std_combo.currentIndexChanged.connect(self._on_tx_std_changed)
        self.rx_std_combo.currentIndexChanged.connect(self._on_rx_std_changed)
        self.tx_color_combo.currentIndexChanged.connect(self._update_standard_info)
        self.rx_color_combo.currentIndexChanged.connect(self._update_standard_info)
        self.fps_interp_combo.currentIndexChanged.connect(self._update_derived)
        self.fps_interp_combo.currentIndexChanged.connect(self._maybe_auto_preview)
        self.vhs_mode_combo.currentIndexChanged.connect(self._update_derived)
        self.vhs_mode_combo.currentIndexChanged.connect(self._maybe_auto_preview)
        self.iq_combo.currentIndexChanged.connect(self._update_derived)
        self.audio_check.stateChanged.connect(self._update_derived)
        self.cuda_check.stateChanged.connect(self._update_derived)
        for s in (
            self.s_distance,
            self.s_noise,
            self.s_ghost,
            self.s_interf,
            self.s_impulse,
            self.s_hum,
            self.s_bandwidth,
            self.s_offset,
            self.s_jitter,
            self.s_secam_flare,
            self.s_secam_crosstalk,
            self.s_overload,
            self.s_vhs_noise,
        ):
            s.valueChangedFloat.connect(self._update_derived)
        for s in (
            self.s_distance,
            self.s_noise,
            self.s_ghost,
            self.s_interf,
            self.s_impulse,
            self.s_hum,
            self.s_bandwidth,
            self.s_offset,
            self.s_jitter,
            self.s_secam_flare,
            self.s_secam_crosstalk,
            self.s_overload,
            self.s_vhs_noise,
        ):
            s.slider.sliderReleased.connect(self._maybe_auto_preview)
        self.time_slider.valueChanged.connect(self._on_time_changed)
        self.time_slider.sliderReleased.connect(self._maybe_auto_preview)
        self.auto_preview.stateChanged.connect(lambda _=0: self._maybe_auto_preview())
        self.preview_btn.clicked.connect(self.start_preview)
        self.reset_btn.clicked.connect(self.reset_distortions)
        self.render_btn.clicked.connect(self.start_render)
        self.live_btn.clicked.connect(self.start_live)
        self.cancel_btn.clicked.connect(self.cancel_render)
        self.open_output_btn.clicked.connect(self.open_output)
        self.save_preview_btn.clicked.connect(self.save_preview)

    def _load_initial(self, path: str) -> None:
        if path:
            self.input_edit.setText(path)
            self._on_input_changed()
        self._update_standard_info()
        self._update_derived()

    def _set_busy(self, busy: bool, render_active: bool = False) -> None:
        self._busy = busy
        widgets = [
            self.input_edit,
            self.input_browse,
            self.output_edit,
            self.output_browse,
            self.tx_std_combo,
            self.tx_color_combo,
            self.fps_interp_combo,
            self.rx_std_combo,
            self.rx_color_combo,
            self.vhs_mode_combo,
            self.iq_combo,
            self.cuda_check,
            self.audio_check,
            self.reset_btn,
            self.preview_btn,
            self.live_btn,
            self.time_slider,
            self.auto_preview,
        ]
        for w in widgets:
            w.setEnabled(not busy)
        for s in (
            self.s_distance,
            self.s_noise,
            self.s_ghost,
            self.s_interf,
            self.s_impulse,
            self.s_hum,
            self.s_bandwidth,
            self.s_offset,
            self.s_jitter,
            self.s_secam_flare,
            self.s_secam_crosstalk,
            self.s_overload,
            self.s_vhs_noise,
        ):
            s.set_slider_enabled(not busy)
        self.render_btn.setEnabled((not busy) and bool(self.media_info))
        self.cancel_btn.setEnabled(busy and render_active)
        if not busy:
            self._refresh_action_buttons()

    def _refresh_action_buttons(self) -> None:
        has_media = self.media_info is not None
        self.preview_btn.setEnabled(has_media and not self._busy)
        self.render_btn.setEnabled(has_media and not self._busy)
        self.live_btn.setEnabled(has_media and not self._busy)
        self.save_preview_btn.setEnabled(self.last_received_qimage is not None and not self._busy)
        self.open_output_btn.setEnabled(bool(self.last_output) and not self._busy)

    # ------------------------------------------------------------------
    # File handling
    # ------------------------------------------------------------------
    def browse_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выбрать видеофайл",
            str(Path(self.input_edit.text()).parent) if self.input_edit.text() else "",
            "Видео (*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.ts *.m2ts);;Все файлы (*.*)",
        )
        if path:
            self.input_edit.setText(path)
            self._on_input_changed()

    def browse_output(self) -> None:
        current = self.output_edit.text().strip()
        default = current if current else self._default_output_path()
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Куда записать эфир",
            default,
            "MP4 (*.mp4);;Matroska (*.mkv);;QuickTime (*.mov)",
        )
        if path:
            self.output_edit.setText(path)

    def _default_output_path(self) -> str:
        if not self.input_edit.text().strip():
            return ""
        p = Path(self.input_edit.text().strip())
        return str(p.with_name(p.stem + "_secum.mp4"))

    def _on_input_changed(self) -> None:
        path = self.input_edit.text().strip()
        if not path:
            self.media_info = None
            self.file_info.setText("Файл не выбран")
            self.preview_btn.setEnabled(False)
            self.render_btn.setEnabled(False)
            return
        if not Path(path).is_file():
            self.media_info = None
            self.file_info.setText("Файл не найден")
            self.preview_btn.setEnabled(False)
            self.render_btn.setEnabled(False)
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            info = probe(path)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.media_info = None
            self.file_info.setText(f"Ошибка чтения: {exc}")
            QMessageBox.critical(self, "Ошибка", str(exc))
            return
        QApplication.restoreOverrideCursor()
        self.media_info = info
        self.file_info.setText(
            f"{info.width}×{info.height}, {info.fps:.3f} к/с, "
            f"{fmt_time(info.duration)}, "
            f"{'звук есть' if info.has_audio else 'без звука'} "
            f"({Path(path).name})"
        )
        if not self.output_edit.text().strip():
            self.output_edit.setText(self._default_output_path())
        self.time_slider.setRange(0, max(1, int(round(info.duration * 1000))))
        t = min(max(info.duration * 0.3, 0.0), max(0.0, info.duration - 0.05))
        self.time_slider.setValue(int(round(t * 1000)))
        self._update_standard_info()
        self._update_derived()
        self._refresh_action_buttons()
        self.preview_info.setText(
            f"Файл: {fmt_time(info.duration)}. Выберите позицию и нажмите «Показать кадр»."
        )
        self.log.appendPlainText(
            f"Источник: {path} — {info.width}×{info.height}, "
            f"{info.fps:.3f} FPS, {fmt_time(info.duration)}"
        )

    # ------------------------------------------------------------------
    # Settings / labels
    # ------------------------------------------------------------------
    def _current_tx_std(self):
        key = self.tx_std_combo.currentData()
        return get_standard(key)

    def _current_rx_std(self):
        key = self.rx_std_combo.currentData()
        return get_standard(key)

    def _on_tx_std_changed(self) -> None:
        if self.tx_std_combo.currentData() is None:
            return
        std = self._current_tx_std()
        idx = self.tx_color_combo.findData(std.default_color.value)
        if idx >= 0:
            self.tx_color_combo.setCurrentIndex(idx)
        self._update_standard_info()
        self._update_derived()

    def _on_rx_std_changed(self) -> None:
        if self.rx_std_combo.currentData() is None:
            return
        std = self._current_rx_std()
        idx = self.rx_color_combo.findData(std.default_color.value)
        if idx >= 0:
            self.rx_color_combo.setCurrentIndex(idx)
        self._update_standard_info()
        self._update_derived()

    def _update_standard_info(self) -> None:
        if self.tx_std_combo.currentData() is None:
            return
        tx = self._current_tx_std()
        rx = self._current_rx_std()
        tx_col = self.tx_color_combo.currentData() or tx.default_color.value
        rx_col = self.rx_color_combo.currentData() or rx.default_color.value
        if not tx.has_sound:
            sound = "без звука"
        elif not tx.sound_in_iq:
            sound = "AM-радио 9 кГц"
        else:
            sound = (
                f"{tx.sound_modulation.upper()} "
                f"+{tx.sound_offset_mhz:g} МГц"
            )
        self.tx_info.setText(
            f"канал {tx.channel_mhz:g} МГц · видео {tx.video_bw_mhz:g} МГц · "
            f"звук {sound} · остаточная БП {tx.vestige_mhz:g} МГц\n"
            f"{tx.lines} строк, {tx.fps:.3f} кадр/с; {tx_col}"
        )
        out_w, out_h = rx.display_width, rx.active_lines
        out_fps = rx.output_fps
        scan = "деинтерлейс с удвоением" if rx.interlaced else "progressive"
        self.rx_info.setText(
            f"{rx.lines} строк → {out_w}×{out_h} @ {out_fps:.3f} FPS "
            f"({scan})\n"
            f"цветность {rx_col}; полоса видео {rx.video_bw_mhz:g} МГц"
        )
        if tx.lines != rx.lines:
            self.rx_warn.setText(
                "Внимание: число строк передатчика и приёмника различается — "
                "декодер будет терять синхронизацию развёртки (эффект «срыва»)."
            )
        else:
            self.rx_warn.setText("")
        self._update_derived()

    def _update_derived(self, *_args) -> None:
        if self.tx_std_combo.currentData() is None:
            return
        tx = self._current_tx_std()
        # Effective SNR uses the same formula as RenderSettings.
        distance = self.s_distance.value()
        noise = self.s_noise.value()
        snr = max(-15.0, min(58.0, 55.0 - 0.30 * distance - 0.40 * noise))
        tape = ""
        if (self.vhs_mode_combo.currentData() or "off") != "off":
            tape = f" · VHS {self.vhs_mode_combo.currentData().upper()}"
        self.snr_label.setText(
            f"SNR ≈ {snr:.1f} дБ · эфир: {tx.key}/{self.tx_color_combo.currentData()}{tape}"
        )
        free = 0
        try:
            import shutil

            free = shutil.disk_usage(TEMP_DIR).free
        except Exception:
            pass
        suffix = f" · свободно {free/1024**3:.1f} ГБ" if free else ""
        self.size_label.setText(f"поток · IQ на диск не пишется{suffix}")

    def reset_distortions(self) -> None:
        self.s_distance.set_value(20)
        self.s_noise.set_value(10)
        self.s_ghost.set_value(10)
        self.s_interf.set_value(0)
        self.s_impulse.set_value(0)
        self.s_hum.set_value(0)
        self.s_bandwidth.set_value(100)
        self.s_offset.set_value(0)
        self.s_jitter.set_value(0)
        self.s_secam_flare.set_value(30)
        self.s_secam_crosstalk.set_value(40)
        self.s_overload.set_value(0)
        self.s_vhs_noise.set_value(25)
        self.vhs_mode_combo.setCurrentIndex(0)
        self._update_derived()
        self._maybe_auto_preview()

    def settings_from_ui(self) -> RenderSettings:
        info = self.media_info
        return RenderSettings(
            input_path=self.input_edit.text().strip(),
            output_path=self.output_edit.text().strip(),
            tx_standard=self.tx_std_combo.currentData() or "D",
            tx_color=self.tx_color_combo.currentData() or "SECAM",
            rx_standard=self.rx_std_combo.currentData() or "D",
            rx_color=self.rx_color_combo.currentData() or "SECAM",
            distance_km=self.s_distance.value(),
            noise=self.s_noise.value(),
            ghosting=self.s_ghost.value(),
            interference=self.s_interf.value(),
            impulse=self.s_impulse.value(),
            hum=self.s_hum.value(),
            bandwidth=self.s_bandwidth.value(),
            sync_jitter=self.s_jitter.value(),
            freq_offset_khz=self.s_offset.value(),
            secam_flare=self.s_secam_flare.value(),
            secam_crosstalk=self.s_secam_crosstalk.value(),
            overload=self.s_overload.value(),
            vhs_mode=self.vhs_mode_combo.currentData() or "off",
            vhs_noise=self.s_vhs_noise.value(),
            frame_interp=self.fps_interp_combo.currentData() or "blend",
            iq_bits=int(self.iq_combo.currentData() or 16),
            use_cuda=bool(self.cuda_check.isChecked() and gpu.available()),
            distort_audio=bool(self.audio_check.isChecked()),
            preview_time=self.time_slider.value() / 1000.0,
            duration=info.duration if info else 0.0,
            has_audio=info.has_audio if info else False,
            source_width=info.width if info else 0,
            source_height=info.height if info else 0,
            source_fps=info.fps if info else 0.0,
        )

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------
    def _on_time_changed(self, value: int) -> None:
        self.time_label.setText(fmt_time(value / 1000.0))

    def _maybe_auto_preview(self, *_args) -> None:
        if not self.auto_preview.isChecked():
            return
        if self._busy or self.media_info is None:
            return
        self.preview_timer.start()

    def start_preview(self) -> None:
        if self._busy or self.media_info is None:
            return
        if self.preview_thread is not None and self.preview_thread.isRunning():
            self._preview_pending = True
            return
        try:
            settings = self.settings_from_ui()
            if not settings.input_path:
                raise ValueError("Не выбран входной файл.")
            settings.preview_time = self.time_slider.value() / 1000.0
        except Exception as exc:
            QMessageBox.warning(self, "Превью", str(exc))
            return
        self.preview_timer.stop()
        self._busy = True
        self.input_edit.setEnabled(False)
        self.input_browse.setEnabled(False)
        self.preview_btn.setEnabled(False)
        self.render_btn.setEnabled(False)
        self.statusBar().showMessage("Генерация превью…")
        self.preview_info.setText("Генерация кадра через эфирный тракт…")
        self.preview_thread = PreviewThread(settings)
        self.preview_thread.ok.connect(self._on_preview_ok)
        self.preview_thread.failed.connect(self._on_preview_failed)
        self.preview_thread.finished.connect(self._on_preview_finished)
        self.preview_thread.start()

    def _on_preview_ok(self, result: PreviewResult) -> None:
        self.last_source_qimage = numpy_to_qimage(result.source)
        self.last_received_qimage = numpy_to_qimage(result.received)
        self.source_view.set_image(self.last_source_qimage)
        self.received_view.set_image(self.last_received_qimage)
        sh, sw = result.source.shape[:2]
        rh, rw = result.received.shape[:2]
        self.src_sub.setText(f"{sw}×{sh}")
        self.rx_sub.setText(
            f"{rw}×{rh} · поле {result.field_index} · {fmt_time(result.time)}"
        )
        self.preview_info.setText(
            f"Превью готово: {fmt_time(result.time)}, поле {result.field_index}. "
            f"{result.gpu_text}"
        )
        self.log.appendPlainText(
            f"Превью: {fmt_time(result.time)}, поле {result.field_index}, "
            f"{rw}×{rh}, {result.gpu_text}"
        )
        self.statusBar().showMessage("Превью готово")
        self.save_preview_btn.setEnabled(True)

    def _on_preview_failed(self, message: str) -> None:
        self.preview_info.setText("Превью не удалось.")
        self.log.appendPlainText(f"Ошибка превью: {message}")
        self.statusBar().showMessage("Ошибка превью")
        QMessageBox.critical(self, "Ошибка превью", message)

    def _on_preview_finished(self) -> None:
        self._busy = False
        self.input_edit.setEnabled(True)
        self.input_browse.setEnabled(True)
        if self.preview_thread is not None:
            self.preview_thread.deleteLater()
            self.preview_thread = None
        self._refresh_action_buttons()
        if self._preview_pending:
            self._preview_pending = False
            QTimer.singleShot(50, self.start_preview)

    def save_preview(self) -> None:
        if self.last_received_qimage is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить принятый кадр",
            str(Path.home() / "secumizator_frame.png"),
            "PNG (*.png);;JPEG (*.jpg *.jpeg)",
        )
        if not path:
            return
        if not self.last_received_qimage.save(path):
            QMessageBox.critical(self, "Ошибка", "Не удалось сохранить изображение.")

    # ------------------------------------------------------------------
    # Live preview (no MP4)
    # ------------------------------------------------------------------
    def start_live(self) -> None:
        if self._busy or self.media_info is None:
            return
        settings = self.settings_from_ui()
        if not settings.input_path:
            QMessageBox.warning(self, "Живой приём", "Не выбран входной файл.")
            return
        from .live import LiveWindow, LiveWorker

        # Make sure a previous live worker is fully stopped before dropping
        # its reference: destroying a running QThread is fatal in Qt.
        if self.live_worker is not None:
            if self.live_worker.isRunning():
                self.live_worker.cancel.set()
                if self.live_window is not None:
                    self.live_window.close()
                if not self.live_worker.wait(10000):
                    return
            self.live_worker.deleteLater()
            self.live_worker = None
        if self.live_window is not None:
            self.live_window.close()
            self.live_window = None
        self._busy = True
        self._set_busy(True, render_active=True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Живой приём…")
        self.statusBar().showMessage("Живой приём без записи MP4…")
        self.log.appendPlainText("")
        self.log.appendPlainText(
            f"=== ЖИВОЙ ПРИЁМ: {time.strftime('%H:%M:%S')} ==="
        )
        window = LiveWindow(fps=settings.output_fps)
        worker = LiveWorker(settings, window)
        worker.progress.connect(self._on_live_progress)
        worker.log.connect(self._append_log)
        worker.done.connect(window.on_worker_finished)
        worker.done.connect(self._on_live_done)
        window.closed.connect(worker.cancel.set)
        self.live_window = window
        self.live_worker = worker
        window.show()
        worker.start()

    def _on_live_progress(self, pct: int, text: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.status_label.setText(text)
        self.statusBar().showMessage(text)

    def _on_live_done(self, ok: bool, error: str) -> None:
        if not ok and error:
            self.log.appendPlainText(f"Живой приём: {error}")
        else:
            self.log.appendPlainText("Живой приём завершён.")
        self._busy = False
        self._set_busy(False)
        worker = self.live_worker
        if worker is not None:
            if worker.isRunning():
                worker.wait(5000)
            worker.deleteLater()
            self.live_worker = None

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------
    def start_render(self) -> None:
        if self._busy or self.media_info is None:
            return
        if self.live_window is not None:
            self.live_window.close()
            self.live_window = None
        settings = self.settings_from_ui()
        if not settings.input_path:
            QMessageBox.warning(self, "Эфир", "Не выбран входной файл.")
            return
        if not settings.output_path:
            QMessageBox.warning(self, "Эфир", "Не выбран итоговый файл.")
            return
        out = Path(settings.output_path)
        if out.exists():
            res = QMessageBox.question(
                self,
                "Перезаписать файл?",
                f"Файл уже существует:\n{out}\n\nПерезаписать?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if res != QMessageBox.StandardButton.Yes:
                return
        self._busy = True
        self._set_busy(True, render_active=True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Подготовка…")
        self.statusBar().showMessage("Рендер…")
        self.preview_info.setText("Идёт запись эфира. Это может занять время.")
        self.log.appendPlainText("")
        self.log.appendPlainText(f"=== ЭФИР: {time.strftime('%H:%M:%S')} ===")
        self.render_thread = RenderThread(settings)
        self.render_thread.progress.connect(self._on_render_progress)
        self.render_thread.log.connect(self._append_log)
        self.render_thread.done.connect(self._on_render_done)
        self.render_thread.failed.connect(self._on_render_failed)
        self.render_thread.cancelled.connect(self._on_render_cancelled)
        self.render_thread.finished.connect(self._on_render_finished)
        self.render_thread.start()

    def cancel_render(self) -> None:
        if self.live_window is not None and not self.live_window._closed:
            self.live_window.close()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("Остановка живого приёма…")
            self.statusBar().showMessage("Остановка живого приёма…")
            return
        if self.render_thread is not None and self.render_thread.isRunning():
            self.render_thread.cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("Остановка…")
            self.statusBar().showMessage("Остановка рендера…")

    def _on_render_progress(self, pct: int, text: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self.status_label.setText(text)
        self.statusBar().showMessage(text)

    def _append_log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _on_render_done(self, output: str) -> None:
        self.last_output = output
        self.progress_bar.setValue(100)
        self.status_label.setText("Готово")
        self.statusBar().showMessage(f"Готово: {output}")
        self.log.appendPlainText(f"Итоговый файл: {output}")
        self.preview_info.setText("Эфир записан. Итоговый файл сжат и готов.")
        self.open_output_btn.setEnabled(True)
        QMessageBox.information(
            self,
            "Эфир записан",
            f"Итоговый файл:\n{output}\n\nВременные файлы удалены.",
        )

    def _on_render_failed(self, message: str) -> None:
        self.log.appendPlainText(f"Ошибка рендера: {message}")
        self.status_label.setText("Ошибка")
        self.statusBar().showMessage("Ошибка рендера")
        QMessageBox.critical(self, "Ошибка эфира", message)

    def _on_render_cancelled(self) -> None:
        self.log.appendPlainText("Рендер отменён. Временные файлы удалены.")
        self.status_label.setText("Отменено")
        self.statusBar().showMessage("Отменено")
        self.progress_bar.setValue(0)

    def _on_render_finished(self) -> None:
        self._busy = False
        if self.render_thread is not None:
            self.render_thread.deleteLater()
            self.render_thread = None
        self._set_busy(False)
        self.cancel_btn.setEnabled(False)
        self._refresh_action_buttons()

    def open_output(self) -> None:
        if self.last_output and Path(self.last_output).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_output))

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:  # noqa: N802
        if self.live_worker is not None and self.live_worker.isRunning():
            self.live_worker.cancel.set()
            if self.live_window is not None:
                self.live_window.close()
            if not self.live_worker.wait(15000):
                event.ignore()
                return
            self.live_worker = None
            self.live_window = None
        elif self.live_window is not None:
            self.live_window.close()
            self.live_window = None
        if self.render_thread is not None and self.render_thread.isRunning():
            res = QMessageBox.question(
                self,
                "Идёт рендер",
                "Остановить рендер, удалить временные файлы и выйти?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if res != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.render_thread.cancel()
            self.statusBar().showMessage("Остановка и очистка…")
            if not self.render_thread.wait(20000):
                QMessageBox.information(
                    self,
                    "Подождите",
                    "Рендер ещё завершается. Попробуйте закрыть окно через несколько секунд.",
                )
                event.ignore()
                return
        if self.preview_thread is not None and self.preview_thread.isRunning():
            self.preview_thread.wait(15000)
        clean_temp_dir()
        event.accept()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="secumizator",
        description="Аналоговый ТВ-тракт: видео → композит → IQ → эфир → декодер → MP4.",
    )
    p.add_argument("--input", "-i", default="", help="входной видеофайл")
    p.add_argument("--output", "-o", default="", help="итоговый сжатый файл")
    p.add_argument(
        "--tx",
        default="D",
        help="стандарт передатчика (B,D,G,H,I,K,K',L,M,N,A,E,F,"
        "MECH30,MECH60,MECH120,MECH180,HD1035,HD1080,HD1080_60,HD1250)",
    )
    p.add_argument(
        "--tx-color",
        default="",
        help="PAL, SECAM, MESECAM, NTSC или MONO (по умолчанию для стандарта)",
    )
    p.add_argument("--rx", default="D", help="стандарт приёмника (те же ключи)")
    p.add_argument(
        "--rx-color",
        default="",
        help="PAL, SECAM, MESECAM, NTSC или MONO (по умолчанию для стандарта)",
    )
    p.add_argument("--distance", type=float, default=20.0, help="км до передатчика")
    p.add_argument("--noise", type=float, default=10.0, help="шум, 0..100")
    p.add_argument("--ghosting", type=float, default=10.0, help="переотражения, 0..100")
    p.add_argument("--interference", type=float, default=0.0, help="помехи, 0..100")
    p.add_argument("--impulse", type=float, default=0.0, help="импульсные помехи, 0..100")
    p.add_argument("--hum", type=float, default=0.0, help="сетевой фон, 0..100")
    p.add_argument("--bandwidth", type=float, default=100.0, help="полоса приёмника, процентов")
    p.add_argument("--sync-jitter", type=float, default=0.0, help="дрожание синхронизации, 0..100")
    p.add_argument("--freq-offset", type=float, default=0.0, help="сдвиг декодера, кГц")
    p.add_argument("--secam-flare", type=float, default=30.0,
                   help="цветовые СЕКАМ-факелы на переходах, 0..100")
    p.add_argument("--secam-crosstalk", type=float, default=40.0,
                   help="СЕКАМ Y/C-перекрёстные помехи, 0..100")
    p.add_argument("--overload", type=float, default=0.0, help="перегрузка/нелинейность, 0..100")
    p.add_argument("--vhs", choices=("off", "sp", "lp", "ep", "svhs"), default="off",
                   help="имитация VHS: off/sp/lp/ep/svhs")
    p.add_argument("--vhs-noise", type=float, default=25.0, help="износ/шум VHS, 0..100")
    p.add_argument("--fps-interp", choices=("blend", "mci", "off"), default="blend",
                   help="интерполяция при несовпадении FPS")
    p.add_argument("--iq-bits", type=int, choices=(8, 16), default=16)
    p.add_argument("--no-cuda", action="store_true", help="не использовать CUDA")
    p.add_argument("--no-audio-distortion", action="store_true", help="взять чистый звук из исходника")
    p.add_argument("--preview", action="store_true", help="только превью (без GUI)")
    p.add_argument("--preview-time", type=float, default=1.0, help="позиция превью, с")
    p.add_argument("--preview-out", default="preview.png", help="PNG принятого кадра")
    p.add_argument("--source-out", default="", help="PNG исходного кадра (необязательно)")
    p.add_argument(
        "--live",
        action="store_true",
        help="живой приём в отдельном окне без записи MP4",
    )
    p.add_argument("--render", action="store_true", help="рендер без GUI")
    return p


def _settings_from_args(args) -> RenderSettings:
    if not args.input:
        raise ValueError("Укажите --input.")
    info = probe(args.input)
    tx_color = args.tx_color or get_standard(args.tx).default_color.value
    rx_color = args.rx_color or get_standard(args.rx).default_color.value
    s = RenderSettings(
        input_path=args.input,
        output_path=args.output,
        tx_standard=args.tx,
        tx_color=tx_color,
        rx_standard=args.rx,
        rx_color=rx_color,
        distance_km=args.distance,
        noise=args.noise,
        ghosting=args.ghosting,
        interference=args.interference,
        impulse=args.impulse,
        hum=args.hum,
        bandwidth=args.bandwidth,
        sync_jitter=args.sync_jitter,
        freq_offset_khz=args.freq_offset,
        secam_flare=args.secam_flare,
        secam_crosstalk=args.secam_crosstalk,
        overload=args.overload,
        vhs_mode=args.vhs,
        vhs_noise=args.vhs_noise,
        frame_interp=args.fps_interp,
        iq_bits=args.iq_bits,
        use_cuda=not args.no_cuda,
        distort_audio=not args.no_audio_distortion,
        preview_time=args.preview_time,
        duration=info.duration,
        has_audio=info.has_audio,
        source_width=info.width,
        source_height=info.height,
        source_fps=info.fps,
    )
    return s


def run_live_cli(args) -> int:
    prepare_temp_dir()
    try:
        settings = _settings_from_args(args)
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    from .live import run_live

    try:
        return run_live(settings)
    except Exception as exc:
        print(f"Ошибка живого приёма: {exc}", file=sys.stderr)
        return 1


def run_cli(args) -> int:
    prepare_temp_dir()
    try:
        settings = _settings_from_args(args)
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    if args.preview:
        settings.output_path = settings.output_path or "preview_job.mp4"
        try:
            res = preview_frame(settings)
        except Exception as exc:
            print(f"Ошибка превью: {exc}", file=sys.stderr)
            return 1
        from PIL import Image

        Image.fromarray(res.received).save(args.preview_out)
        if args.source_out:
            Image.fromarray(res.source).save(args.source_out)
        print(
            f"Превью: {res.time:.3f} с, поле {res.field_index}, "
            f"{res.received.shape[1]}x{res.received.shape[0]} -> {args.preview_out}"
        )
        return 0

    if not args.output:
        print("Ошибка: для --render нужен --output.", file=sys.stderr)
        return 2
    last = {"pct": -1}

    def progress(pct: int, text: str) -> None:
        if pct != last["pct"]:
            last["pct"] = pct
            print(f"[{pct:3d}%] {text}", flush=True)

    try:
        out = render(
            settings,
            progress_cb=progress,
            log_cb=lambda t: print(t, flush=True),
        )
    except Exception as exc:
        print(f"Ошибка рендера: {exc}", file=sys.stderr)
        return 1
    print(f"Готово: {out}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.live:
        return run_live_cli(args)
    if args.render or args.preview:
        return run_cli(args)

    prepare_temp_dir()
    gpu.init()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Secumizator")
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    win = MainWindow(initial_input=args.input)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
