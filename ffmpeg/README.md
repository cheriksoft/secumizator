# FFmpeg binaries

The FFmpeg executables are **not tracked in git**. The application searches
this folder first, then the system `PATH`.

## Windows

Put these two files here:

- `ffmpeg.exe`
- `ffprobe.exe`

A fresh Windows build can be downloaded from:

- https://www.gyan.dev/ffmpeg/builds/
- https://github.com/BtbN/FFmpeg-Builds/releases

## Linux / macOS

Put native `ffmpeg` and `ffprobe` binaries here and make them executable:

```bash
chmod +x ffmpeg/ffmpeg ffmpeg/ffprobe
```

Alternatively install FFmpeg system-wide, for example:

```bash
sudo apt install ffmpeg
```

Windows `.exe` files in this folder are ignored on Linux.
