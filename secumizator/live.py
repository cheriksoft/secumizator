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
from collections import deque
from typing import Optional

import numpy as np
from PySide6.QtCore import QRect, QThread, Qt, QTimer, Signal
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

    def __init__(
        self,
        title: str = "Secumizator — живой приём",
        fps: float = 50.0,
    ):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(720, 576)
        self.setMinimumSize(320, 240)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setStyleSheet("background: black;")
        self._fps_target = max(1.0, float(fps))
        self._frame_period = 1.0 / self._fps_target
        # Small jitter buffer.  The receiver blocks on this queue when it is
        # full, so production is naturally throttled to the steady display
        # clock instead of overflowing or dropping frames.
        buffer_frames = max(3, min(12, int(round(self._fps_target * 0.16))))
        self._frame_queue: "queue.Queue" = queue.Queue(maxsize=buffer_frames)
        self._image: Optional[QImage] = None
        self._frame_ref: Optional[np.ndarray] = None
        self._dropped = 0
        self._shown = 0
        self._present_times: "deque[float]" = deque(
            maxlen=max(10, int(round(self._fps_target * 1.5)))
        )
        self._last_fps_t = 0.0
        self._fps = 0.0
        self._progress = 0
        self._status = "Подготовка…"
        self._closed = False
        self._source_done = False
        self._next_frame_t: Optional[float] = None
        self._ideal_t: Optional[float] = None
        self._max_correction = min(0.002, self._frame_period * 0.05)
        self._worker = None
        self._fonts = {}

        self.audio = LiveAudio(self)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        self._timer.start(0)

    def offer_frame(self, frame: np.ndarray) -> None:
        """Thread-safe frame sink called from the receiver thread.

        Blocks (with a short timeout so closing stays responsive) while the
        GUI queue is full.  That applies backpressure to the receiver and
        keeps frame pacing smooth without discarding frames.
        """
        while not self._closed:
            try:
                self._frame_queue.put(frame, timeout=0.05)
                return
            except queue.Full:
                continue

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
            now = time.monotonic()
            self._present_times.append(now)
            self._shown += 1
            if len(self._present_times) >= 2:
                span = self._present_times[-1] - self._present_times[0]
                if span >= 0.4 and now - self._last_fps_t >= 0.25:
                    self._fps = (len(self._present_times) - 1) / span
                    self._last_fps_t = now
        except Exception:
            pass

    def _schedule_tick(self, delay_s: float) -> None:
        if self._closed:
            return
        ms = int(math.ceil(max(0.0, delay_s) * 1000.0))
        self._timer.start(max(0, min(1000, ms)))

    def _tick(self) -> None:
        if self._closed:
            return
        now = time.monotonic()
        if self._next_frame_t is not None and now + 0.001 < self._next_frame_t:
            self._schedule_tick(self._next_frame_t - now)
            return
        try:
            frame = self._frame_queue.get_nowait()
        except queue.Empty:
            frame = None
        if frame is None:
            if self._source_done:
                return
            # No frame yet (startup or underrun).  Drop the phase anchor and
            # poll briefly; when a frame arrives the clock starts from now.
            self._next_frame_t = None
            self._ideal_t = None
            self._schedule_tick(0.005)
            return
        self.present_frame(frame)
        # Force the paint now so the image changes at the scheduled instant
        # rather than whenever the event loop next gets round to it.
        self.repaint()
        if self._ideal_t is None:
            self._ideal_t = now
        late = max(0.0, now - self._ideal_t)
        # Advance the ideal grid by one frame, but recover any lateness
        # gradually (at most ~5% per frame) instead of presenting a burst of
        # two frames a few milliseconds apart after a timer hiccup.
        self._ideal_t += self._frame_period
        correction = min(late, self._max_correction)
        next_t = now + self._frame_period - correction
        self._next_frame_t = next_t
        self._schedule_tick(next_t - time.monotonic())

    def on_worker_finished(self, ok: bool, error: str) -> None:
        if ok:
            self._status = "Поток завершён. Можно закрыть окно."
        else:
            self._status = f"Ошибка: {error}"
        self._worker = None
        self._source_done = True
        self.update()

    def set_progress(self, pct: int, text: str) -> None:
        self._progress = int(pct)
        self._status = text or self._status
        self.update()

    def set_log(self, text: str) -> None:
        self._status = text
        self.update()

    def _font(self, points: int, bold: bool = False) -> QFont:
        key = (points, bold)
        font = self._fonts.get(key)
        if font is None:
            font = QFont("Segoe UI", points)
            if bold:
                font.setBold(True)
            self._fonts[key] = font
        return font

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        r = self.rect()
        img = self._image
        if img is not None and not img.isNull():
            iw, ih = img.width(), img.height()
            if iw == r.width() and ih == r.height():
                # Common 1:1 case: avoid QPainter scaling work entirely.
                p.drawImage(0, 0, img)
            else:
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
        p.setFont(self._font(max(10, r.width() // 75), bold=True))
        p.drawText(
            18, 30, f"{self._progress:3d}%  {self._status[:90]}"
        )
        p.setFont(self._font(max(8, r.width() // 95)))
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
        self.audio.close()
        self.closed.emit()
        super().closeEvent(event)


class LiveWorker(QThread):
    """Run IQ generation (inside render) and receiver decoding off the GUI."""

    progress = Signal(int, str)
    log = Signal(str)
    done = Signal(bool, str)

    def __init__(self, settings, window: LiveWindow):
        super().__init__()
        self.settings = settings
        self.window = window
        self.cancel = threading.Event()
        window._worker = self

    def run(self) -> None:
        from .pipeline import OperationCancelled, render

        try:
            render(
                self.settings,
                progress_cb=self.progress.emit,
                log_cb=self.log.emit,
                cancel_event=self.cancel,
                frame_sink=self.window.offer_frame,
                audio_sink=(
                    self.window.audio.feed
                    if self.window.audio.enabled
                    else None
                ),
            )
            self.done.emit(True, "")
        except OperationCancelled:
            self.done.emit(False, "остановлено пользователем")
        except Exception as exc:
            self.done.emit(False, f"{type(exc).__name__}: {exc}")


def run_live(settings) -> int:
    """Start a standalone live preview.  Used by the CLI."""
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    window = LiveWindow(fps=settings.output_fps)
    worker = LiveWorker(settings, window)
    worker.progress.connect(window.set_progress)
    worker.log.connect(window.set_log)
    worker.done.connect(window.on_worker_finished)
    window.closed.connect(worker.cancel.set)
    window.show()
    worker.start()
    try:
        return app.exec()
    finally:
        worker.cancel.set()
        worker.wait(15000)
