"""Thin, robust wrappers around the bundled FFmpeg/FFprobe."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterator, Optional

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent


def _find_tool(name: str) -> Optional[str]:
    # The repository may contain Windows .exe files inside ffmpeg/.  Do not
    # try to execute those on Linux; prefer the native no-extension binary and
    # then the system PATH.
    if os.name == "nt":
        local_exe = APP_DIR / "ffmpeg" / f"{name}.exe"
        if local_exe.is_file():
            return str(local_exe)
    local_noext = APP_DIR / "ffmpeg" / name
    if local_noext.is_file():
        return str(local_noext)
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        # Common fallback on the development machine.
        alt = Path("E:/ffmpeg/bin") / f"{name}.exe"
        if alt.is_file():
            return str(alt)
    return None


FFMPEG = _find_tool("ffmpeg")
FFPROBE = _find_tool("ffprobe")


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    has_video: bool
    has_audio: bool
    audio_rate: int = 0
    audio_channels: int = 0
    codec: str = ""

    @property
    def fps_arg(self) -> str:
        return format_rate(self.fps)


_NVENC_CACHE: Optional[bool] = None


def nvenc_available() -> bool:
    """Probe whether this FFmpeg build/GPU can actually run h264_nvenc."""
    global _NVENC_CACHE
    if _NVENC_CACHE is not None:
        return _NVENC_CACHE
    if not FFMPEG:
        _NVENC_CACHE = False
        return False
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:r=25:d=0.1",
        "-an", "-c:v", "h264_nvenc", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15
        )
        _NVENC_CACHE = proc.returncode == 0
    except Exception:
        _NVENC_CACHE = False
    return bool(_NVENC_CACHE)


def format_rate(rate: float) -> str:
    """Return a compact FFmpeg-friendly frame rate string."""
    # Exact NTSC values get the classic rational form.
    if abs(rate - 30000.0 / 1001.0) < 0.01:
        return "30000/1001"
    if abs(rate - 60000.0 / 1001.0) < 0.01:
        return "60000/1001"
    if abs(rate - 24000.0 / 1001.0) < 0.01:
        return "24000/1001"
    return f"{rate:.6f}".rstrip("0").rstrip(".")


def _parse_fraction(text: str) -> float:
    try:
        if not text or text == "0/0":
            return 0.0
        if "/" in text:
            a, b = text.split("/", 1)
            return float(a) / float(b)
        return float(text)
    except Exception:
        return 0.0


def probe(path: str) -> MediaInfo:
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    if not FFPROBE:
        raise RuntimeError("ffprobe не найден. Положите ffmpeg/ffprobe в каталог ffmpeg.")

    cmd = [
        FFPROBE,
        "-v", "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,width,height,"
        "r_frame_rate,avg_frame_rate,sample_rate,channels,duration",
        "-of", "json",
        str(path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe не смог открыть файл:\n{proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format", {}) or {}
    duration = 0.0
    try:
        duration = float(fmt.get("duration") or 0.0)
    except Exception:
        duration = 0.0

    width = height = 0
    fps = 0.0
    has_video = has_audio = False
    audio_rate = audio_channels = 0
    codec = ""
    for st in data.get("streams", []) or []:
        typ = st.get("codec_type")
        if typ == "video" and not has_video:
            has_video = True
            width = int(st.get("width") or 0)
            height = int(st.get("height") or 0)
            fps = _parse_fraction(st.get("avg_frame_rate") or st.get("r_frame_rate") or "0")
            codec = str(st.get("codec_name") or "")
            if not duration:
                try:
                    duration = float(st.get("duration") or 0.0)
                except Exception:
                    pass
        elif typ == "audio" and not has_audio:
            has_audio = True
            try:
                audio_rate = int(st.get("sample_rate") or 0)
            except Exception:
                audio_rate = 0
            try:
                audio_channels = int(st.get("channels") or 0)
            except Exception:
                audio_channels = 0

    if not has_video:
        raise RuntimeError("Во входном файле нет видеодорожки.")
    if duration <= 0:
        raise RuntimeError("Не удалось определить длительность видео.")
    return MediaInfo(
        path=str(path),
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        has_video=has_video,
        has_audio=has_audio,
        audio_rate=audio_rate,
        audio_channels=audio_channels,
        codec=codec,
    )


def _stderr_file():
    """A real file avoids the classic PIPE deadlock on long FFmpeg runs."""
    return tempfile.TemporaryFile(mode="w+b")


def _read_text(fh) -> str:
    try:
        fh.seek(0)
        data = fh.read()
        if isinstance(data, bytes):
            return data.decode("utf-8", "replace")
        return str(data)
    except Exception:
        return ""


class VideoFrameReader:
    """Decode RGB24 frames at a forced size and target fps.

    ``frame_interp="blend"`` performs a temporal cross-fade between the two
    nearest source frames.  This is the classic "standards converter" look:
    smooth motion without the judder of simple frame duplication/dropping.
    ``frame_interp="mci"`` delegates to FFmpeg's motion-compensated
    ``minterpolate`` filter (slower, but less double-exposure).
    """

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        fps: float,
        start_time: float = 0.0,
        max_frames: Optional[int] = None,
        extra_filter: str = "",
        source_fps: float = 0.0,
        frame_interp: str = "off",
    ):
        if not FFMPEG:
            raise RuntimeError("ffmpeg не найден.")
        self.width = int(width)
        self.height = int(height)
        self.frame_bytes = self.width * self.height * 3
        self.max_frames = max_frames
        self.frames_read = 0
        self.target_fps = float(fps)
        self.source_fps = float(source_fps) if source_fps and source_fps > 0 else float(fps)
        self.frame_interp = frame_interp
        self._err = _stderr_file()

        # Treat 29.97/30 and 59.94/60 as the same cadence: a 0.03/0.06 fps
        # difference is not worth running the very expensive motion filter.
        mismatch = abs(self.source_fps - self.target_fps) > 0.1
        self.blend = frame_interp == "blend" and mismatch
        self.mci = frame_interp == "mci" and mismatch

        scale = f"scale={self.width}:{self.height}:flags=lanczos,setsar=1"
        if self.blend:
            # Keep native source frames; Python blends them to the target grid.
            vf = scale
        elif self.mci:
            vf = (
                scale
                + ",minterpolate="
                + f"fps={format_rate(self.target_fps)}"
                + ":mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
            )
        else:
            vf = f"fps={format_rate(self.target_fps)}," + scale
        if extra_filter:
            vf = vf + "," + extra_filter

        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if start_time and start_time > 0:
            cmd += ["-ss", f"{start_time:.6f}"]
        cmd += [
            "-i", str(path),
            "-vf", vf,
            "-an",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
        ]
        if self.blend:
            # Do not let FFmpeg silently drop/duplicate native frames.
            cmd += ["-fps_mode", "passthrough"]
        cmd += ["-"]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=self._err,
            bufsize=1024 * 1024,
        )

    def __iter__(self) -> Iterator[np.ndarray]:
        return self.frames()

    def frames(self) -> Iterator[np.ndarray]:
        if self.blend:
            yield from self._blended_frames()
        else:
            yield from self._plain_frames()

    def _plain_frames(self) -> Iterator[np.ndarray]:
        while True:
            if self.max_frames is not None and self.frames_read >= self.max_frames:
                break
            frame = self._read_frame()
            if frame is None:
                break
            self.frames_read += 1
            yield frame

    def _blended_frames(self) -> Iterator[np.ndarray]:
        source_iter = self._source_frames()
        cache = {}
        next_source = 0
        target_idx = 0
        while True:
            if self.max_frames is not None and self.frames_read >= self.max_frames:
                break
            t = target_idx / self.target_fps
            pos = t * self.source_fps
            i0 = int(math.floor(pos + 1e-9))
            frac = pos - i0
            if frac > 0.999999:
                i0 += 1
                frac = 0.0
            need = i0 + (1 if frac > 1e-6 else 0)
            while next_source <= need:
                try:
                    frame = next(source_iter)
                except StopIteration:
                    break
                cache[next_source] = frame
                next_source += 1
            if i0 not in cache:
                break
            f0 = cache[i0]
            if frac > 1e-6 and (i0 + 1) in cache:
                f1 = cache[i0 + 1]
                mixed = (
                    f0.astype(np.float32) * (1.0 - frac)
                    + f1.astype(np.float32) * frac
                )
                out = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
            else:
                out = f0
            self.frames_read += 1
            target_idx += 1
            yield out
            for key in [k for k in cache if k < i0]:
                del cache[key]

    def _source_frames(self) -> Iterator[np.ndarray]:
        while True:
            frame = self._read_frame()
            if frame is None:
                break
            yield frame

    def _read_frame(self) -> Optional[np.ndarray]:
        buf = self._read_exact(self.frame_bytes)
        if buf is None:
            return None
        return np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3)

    def _read_exact(self, size: int) -> Optional[bytes]:
        assert self.proc.stdout is not None
        data = self.proc.stdout.read(size)
        if not data:
            return None
        if len(data) == size:
            return data
        chunks = [data]
        got = len(data)
        while got < size:
            more = self.proc.stdout.read(size - got)
            if not more:
                break
            chunks.append(more)
            got += len(more)
        if got < size:
            return None
        return b"".join(chunks)

    def close(self) -> None:
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        err = _read_text(self._err)
        self._err.close()
        if self.proc.returncode not in (0, None) and self.frames_read > 0:
            # Truncated input is common; only complain if FFmpeg reported a
            # real error and we did not get any frames at all.
            pass
        if self.proc.returncode not in (0, None) and self.frames_read == 0:
            raise RuntimeError(f"FFmpeg не смог декодировать видео:\n{err.strip()}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def read_audio(path: str, sample_rate: int = 96000, mono: bool = True) -> Optional[np.ndarray]:
    """Decode the first audio stream to float32 in memory."""
    if not FFMPEG:
        return None
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(path), "-vn",
        "-ac", "1" if mono else "2",
        "-ar", str(int(sample_rate)),
        "-f", "f32le",
        "-",
    ]
    with _stderr_file() as err:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err)
        err.seek(0)
        msg = err.read().decode("utf-8", "replace")
    if proc.returncode != 0:
        # No audio is not an error for the caller.
        return None
    if not proc.stdout:
        return None
    data = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)
    if data.size == 0:
        return None
    return data


class AudioStreamReader:
    """Decode a source audio track in bounded blocks instead of all at once."""

    def __init__(self, path: str, sample_rate: int = 96000):
        if not FFMPEG:
            raise RuntimeError("ffmpeg не найден.")
        self.rate = int(sample_rate)
        self._err = _stderr_file()
        cmd = [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(path), "-vn", "-ac", "1", "-ar", str(self.rate),
            "-f", "f32le", "-",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=self._err,
            bufsize=256 * 1024,
        )
        self.closed = False

    def read_block(self, seconds: float = 5.0) -> np.ndarray:
        if self.closed or self.proc.stdout is None:
            return np.zeros(0, dtype=np.float32)
        want = max(1, int(self.rate * float(seconds))) * 4
        chunks = []
        remaining = want
        while remaining > 0:
            data = self.proc.stdout.read(remaining)
            if not data:
                break
            chunks.append(data)
            remaining -= len(data)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        raw = b"".join(chunks)
        n = len(raw) // 4
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(raw[:n * 4], dtype="<f4").astype(
            np.float32, copy=True
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.kill()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            pass
        self._err.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def extract_audio_raw(path: str, out_path: str, sample_rate: int = 48000) -> bool:
    """Extract mono float32 audio to a raw file for muxing."""
    if not FFMPEG:
        return False
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-nostdin",
        "-i", str(path), "-vn", "-ac", "1", "-ar", str(int(sample_rate)),
        "-f", "f32le", str(out_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return proc.returncode == 0 and Path(out_path).is_file() and Path(out_path).stat().st_size > 0


class RawVideoEncoder:
    """Encode RGB24 frames from stdin into a compressed temporary MP4."""

    def __init__(
        self,
        out_path: str,
        width: int,
        height: int,
        fps: float,
        crf: int = 18,
        use_nvenc: bool = False,
        sar: Optional[str] = None,
    ):
        if not FFMPEG:
            raise RuntimeError("ffmpeg не найден.")
        self.out_path = str(out_path)
        self.width = int(width)
        self.height = int(height)
        self.use_nvenc = bool(use_nvenc)
        self._err = _stderr_file()
        fps_arg = format_rate(fps)
        sar = sar or ("16/15" if self.height == 576 else "8/9")
        if self.use_nvenc:
            video_codec = [
                "-c:v", "h264_nvenc",
                "-preset", "p4",
                "-tune", "hq",
                "-rc", "vbr",
                "-cq", str(int(crf)),
                "-b:v", "0",
                "-pix_fmt", "yuv420p",
            ]
        else:
            video_codec = [
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", str(int(crf)),
                "-pix_fmt", "yuv420p",
            ]
        cmd = [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", fps_arg,
            "-i", "pipe:0",
            "-vf", f"setsar={sar}",
            "-an",
        ] + video_codec + [
            "-movflags", "+faststart",
            self.out_path,
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err,
            bufsize=1024 * 1024,
        )
        self.closed = False

    def write(self, frame: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("Video encoder already closed.")
        assert self.proc.stdin is not None
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"Frame shape {frame.shape[:2]} does not match "
                f"{self.width}x{self.height}"
            )
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as exc:
            err = _read_text(self._err)
            raise RuntimeError(f"FFmpeg encoder error:\n{err.strip()}") from exc

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        err = _read_text(self._err)
        self._err.close()
        if self.proc.returncode != 0:
            raise RuntimeError(f"FFmpeg не смог закодировать видео:\n{err.strip()}")
        if not Path(self.out_path).is_file() or Path(self.out_path).stat().st_size == 0:
            raise RuntimeError("FFmpeg создал пустой видеофайл.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            # Close the pipe explicitly: leaving it to garbage collection can
            # flush into a dead process and print an "Exception ignored" noise
            # at interpreter shutdown (for example after user cancellation).
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=30)
            except Exception:
                pass
            self._err.close()
            self.closed = True
            return
        self.close()


def mux_final(
    video_path: str,
    output_path: str,
    audio_mode: str = "none",
    audio_path: str = "",
    audio_rate: int = 48000,
    source_path: str = "",
) -> None:
    """Mux the temporary video with either decoded, clean or no audio."""
    if not FFMPEG:
        raise RuntimeError("ffmpeg не найден.")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-nostdin", "-i", video_path]
    has_audio = False
    if audio_mode == "raw" and audio_path:
        cmd += ["-f", "f32le", "-ar", str(int(audio_rate)), "-ac", "1", "-i", audio_path]
        has_audio = True
    elif audio_mode == "source" and source_path:
        cmd += ["-i", source_path]
        has_audio = True

    cmd += ["-map", "0:v:0"]
    if has_audio:
        cmd += ["-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-ar", "48000", "-ac", "2", "-af", "apad", "-shortest"]
    else:
        cmd += ["-c:v", "copy", "-an"]
    if output_path.lower().endswith(".mp4"):
        cmd += ["-movflags", "+faststart"]
    cmd += [output_path]

    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            "FFmpeg не смог собрать итоговый файл:\n"
            + proc.stderr.decode("utf-8", "replace").strip()
        )
    if not Path(output_path).is_file() or Path(output_path).stat().st_size == 0:
        raise RuntimeError("Итоговый файл не создан.")


def ffmpeg_version() -> str:
    if not FFMPEG:
        return "не найден"
    try:
        proc = subprocess.run(
            [FFMPEG, "-hide_banner", "-version"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=10,
        )
        first = (proc.stdout or "").splitlines()
        return first[0].strip() if first else "unknown"
    except Exception as exc:
        return f"ошибка: {exc}"
