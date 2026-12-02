#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -x "venv/bin/python" ]; then
    PY="venv/bin/python"
elif [ -f "venv/Scripts/python.exe" ]; then
    echo "[Secumizator] Found a Windows venv, but this is Linux/Mac."
    echo "Delete venv and run ./recreate_venv.sh."
    exit 1
else
    echo "[Secumizator] venv not found."
    echo "Run ./recreate_venv.sh to create it and install dependencies."
    exit 1
fi

if [ -f "ffmpeg/ffmpeg" ]; then
    chmod +x "ffmpeg/ffmpeg" "ffmpeg/ffprobe" 2>/dev/null || true
    if [ ! -f "ffmpeg/ffprobe" ]; then
        echo "[Secumizator] ffmpeg/ffmpeg found, but ffmpeg/ffprobe is missing."
        echo "Put both Linux binaries into ffmpeg/ or install FFmpeg system-wide."
        exit 1
    fi
elif ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "[Secumizator] FFmpeg/FFprobe not found."
    echo "Install FFmpeg (for example: sudo apt install ffmpeg) or put"
    echo "Linux ffmpeg/ffprobe binaries into the ffmpeg/ folder."
    exit 1
fi

exec "$PY" -m secumizator.app "$@"
