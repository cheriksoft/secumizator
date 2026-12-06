"""Live receiver preview window.

This module is intentionally separate from the file render path: decoded RGB
frames are pushed into a bounded queue and drawn immediately, with no H.264 or
MP4 muxing.  Audio, when available, is resampled and played through Qt's audio
sink.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

try:
    from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

    QT_AUDIO = True
except Exception:
    QAudioFormat = QAudioSink = QMediaDevices = None
    QT_AUDIO = False


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
class LinearResampler:
    """Continuity-preserving linear resampler for small streaming chunks."""

    def __init__(self, rate_in: int, rate_out: int = 48000):
        self.rate_in = int(rate_in)
        self.rate_out = int(rate_out)
        self.step = self.rate_in / float(self.rate_out)
        self.pos = 0.0
        self.buf = np.zeros(0, dtype=np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self.buf.size:
            x = np.concatenate([self.buf, x])
        if x.size < 2:
            self.buf = x
            return np.zeros(0, dtype=np.float32)

        max_pos = x.size - 1
        if self.pos > max_pos:
            self.buf = x
            return np.zeros(0, dtype=np.float32)
        count = int((max_pos - self.pos) / self.step) + 1
        if count <= 0:
            self.buf = x
            return np.zeros(0, dtype=np.float32)

        idx = self.pos + np.arange(count, dtype=np.float64) * self.step
        i0 = idx.astype(np.int64)
        i0 = np.clip(i0, 0, x.size - 2)
        frac = np.clip(idx - i0, 0.0, 1.0).astype(np.float32)
        out = x[i0] * (1.0 - frac) + x[i0 + 1] * frac

        consumed = int(np.floor(self.pos + count * self.step))
        consumed = max(0, min(consumed, x.size - 1))
        self.pos = self.pos + count * self.step - consumed
        self.buf = x[consumed:].copy()
        return out.astype(np.float32)


class LiveAudio:
    """Push decoded mono float audio into a 48 kHz stereo QAudioSink."""

    def __init__(self, parent=None):
        self.enabled = False
        self.closed = False
        self._lock = threading.Lock()
        self._buffer = bytearray()
        self._sink = None
        self._io = None
        self._resampler: Optional[LinearResampler] = None
        self._timer = QTimer(parent)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._pump)
        if not QT_AUDIO:
            return
        try:
            fmt = QAudioFormat()
            fmt.setSampleRate(48000)
            fmt.setChannelCount(2)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            device = QMediaDevices.defaultAudioOutput()
            self._sink = QAudioSink(device, fmt)
            try:
                self._sink.setBufferSize(48000 * 2 * 2 // 2)
            except Exception:
                pass
            self._io = self._sink.start()
            self.enabled = self._io is not None
            if self.enabled:
                self._timer.start()
        except Exception:
            self._sink = None
            self._io = None
            self.enabled = False

    def feed(self, audio: np.ndarray, rate_in: int) -> None:
        if not self.enabled or self.closed or audio.size == 0:
            return
        with self._lock:
            if self._resampler is None or self._resampler.rate_in != int(rate_in):
                self._resampler = LinearResampler(int(rate_in), 48000)
            mono = self._resampler.process(audio)
            if mono.size:
                pcm = np.clip(mono, -1.0, 1.0)
                pcm = (pcm * 32767.0).astype("<i2")
                stereo = np.repeat(pcm, 2)
                self._buffer.extend(stereo.tobytes())
                # Keep latency bounded; discard the oldest audio if the
                # receiver briefly runs faster than the sound card.
                max_bytes = 48000 * 2 * 2 // 2
                if len(self._buffer) > max_bytes:
                    del self._buffer[:len(self._buffer) - max_bytes]

    def _pump(self) -> None:
        if not self.enabled or self.closed or self._io is None:
            return
        try:
            free = self._sink.bytesFree()
        except Exception:
            return
        if free <= 0:
            return
        with self._lock:
            if not self._buffer:
                return
            n = min(free, len(self._buffer))
            data = bytes(self._buffer[:n])
            del self._buffer[:n]
        try:
            self._io.write(data)
        except Exception:
            pass

    def close(self) -> None:
        self.closed = True
        self._timer.stop()
        try:
            if self._sink is not None:
                self._sink.stop()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Live window
# ---------------------------------------------------------------------------
class LiveWindow(QWidget):
    closed = Signal()

    def __init__(self, title: str = "Secumizator — живой приём"):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(720, 576)
        self.setMinimumSize(320, 240)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setStyleSheet("background: black;")
        self._frame_queue: "queue.Queue" = queue.Queue(maxsize=8)
        self._image: Optional[QImage] = None
        self._frame_ref: Optional[np.ndarray] = None
        self._dropped = 0
        self._shown = 0
        self._last_fps_t = time.monotonic()
        self._last_fps_n = 0
        self._fps = 0.0
        self._progress = 0
        self._status = "Подготовка…"
        self._closed = False
        self._sync_cancel: Optional[threading.Event] = None

        self.audio = LiveAudio(self)
        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def offer_frame(self, frame: np.ndarray) -> None:
        """Thread-safe frame sink called from the receiver thread."""
        if self._closed:
            return
        try:
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                    self._dropped += 1
                except queue.Empty:
                    pass
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            self._dropped += 1

    def present_frame(self, frame: np.ndarray) -> None:
        """Display one frame immediately (must be called in the GUI thread)."""
        if self._closed:
            return
        try:
            frame = np.ascontiguousarray(frame)
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            h, w = frame.shape[:2]
            # Keep the numpy frame alive for the lifetime of the QImage;
            # this avoids a 1.2 MB copy on every displayed frame.
            self._frame_ref = frame
            self._image = QImage(
                frame.data,
                w,
                h,
                3 * w,
                QImage.Format.Format_RGB888,
            )
            self._shown += 1
            now = time.monotonic()
            if now - self._last_fps_t >= 0.5:
                self._fps = (
                    self._shown - self._last_fps_n
                ) / (now - self._last_fps_t)
                self._last_fps_n = self._shown
                self._last_fps_t = now
        except Exception:
            pass

    def _tick(self) -> None:
        frame = None
        # Drain to the newest frame; the display must not build latency.
        while True:
            try:
                frame = self._frame_queue.get_nowait()
            except queue.Empty:
                break
        if frame is not None:
            self.present_frame(frame)
        self.update()

    def run_sync(self, settings, progress_cb=None, log_cb=None) -> None:
        """Run the receiver in the GUI thread, yielding between frames.

        This avoids Python GIL starvation between a decode QThread and the GUI
        paint timer: each decoded frame is painted immediately, then Qt
        processes pending window/audio events.
        """
        from .pipeline import OperationCancelled, render

        self._sync_cancel = threading.Event()
        self._timer.stop()
        self._status = "Живой приём…"
        self.update()
        QApplication.processEvents()

        def frame_sink(frame: np.ndarray) -> None:
            if self._sync_cancel is not None and self._sync_cancel.is_set():
                raise OperationCancelled()
            self.present_frame(frame)
            QApplication.processEvents()

        progress_cb = progress_cb or self.set_progress
        log_cb = log_cb or self.set_log
        try:
            render(
                settings,
                progress_cb=progress_cb,
                log_cb=log_cb,
                cancel_event=self._sync_cancel,
                frame_sink=frame_sink,
                audio_sink=(
                    self.audio.feed if self.audio.enabled else None
                ),
            )
            self._status = "Поток завершён. Можно закрыть окно."
        except OperationCancelled:
            self._status = "Остановлено."
        except Exception as exc:
            self._status = f"Ошибка: {type(exc).__name__}: {exc}"
        finally:
            self.audio.close()
            self.update()
            QApplication.processEvents()

    def set_progress(self, pct: int, text: str) -> None:
        self._progress = int(pct)
        self._status = text or self._status
        self.update()

    def set_log(self, text: str) -> None:
        self._status = text
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        r = self.rect()
        img = self._image
        if img is not None and not img.isNull():
            iw, ih = img.width(), img.height()
            scale = min(r.width() / iw, r.height() / ih)
            tw, th = max(1, int(iw * scale)), max(1, int(ih * scale))
            x = (r.width() - tw) // 2
            y = (r.height() - th) // 2
            p.drawImage(
                QRect(x, y, tw, th),
                img,
                QRect(0, 0, iw, ih),
            )

        # Compact HUD; it is intentionally small so it does not cover the
        # picture.  F11 makes the window fullscreen, Esc closes it.
        p.fillRect(8, 8, min(r.width() - 16, 520), 72, QColor(0, 0, 0, 170))
        p.setPen(QColor(230, 230, 230))
        f = QFont("Segoe UI", max(10, r.width() // 75))
        f.setBold(True)
        p.setFont(f)
        p.drawText(
            18, 30, f"{self._progress:3d}%  {self._status[:90]}"
        )
        p.setFont(QFont("Segoe UI", max(8, r.width() // 95)))
        p.setPen(QColor(180, 220, 255))
        p.drawText(
            18,
            55,
            f"дисплей {self._fps:4.1f} fps · кадров {self._shown} "
            f"· пропущено {self._dropped} · Esc/F11",
        )
        p.end()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif event.key() == Qt.Key.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._closed = True
        self._timer.stop()
        if self._sync_cancel is not None:
            self._sync_cancel.set()
        self.audio.close()
        self.closed.emit()
        super().closeEvent(event)


def run_live(settings) -> int:
    """Start a standalone live preview.  Used by the CLI."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    window = LiveWindow()
    window.show()
    window.run_sync(settings)
    if not window._closed:
        return app.exec()
    return 0
