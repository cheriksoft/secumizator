#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

YES=0
NOCUDA=0
for arg in "$@"; do
    case "$arg" in
        -y|--yes) YES=1 ;;
        --no-cuda) NOCUDA=1 ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage: ./recreate_venv.sh [--yes] [--no-cuda]"
            exit 2
            ;;
    esac
done

if [ "$YES" -ne 1 ]; then
    printf "Recreate venv and reinstall dependencies? [y/N] "
    read -r answer || answer=""
    case "$answer" in
        y|Y|yes|YES) ;;
        *) echo "Cancelled."; exit 1 ;;
    esac
fi

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python not found: $PYTHON"
    echo "Install Python 3.11+ (3.13 recommended) or set PYTHON=/path/to/python3.13."
    exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "Python 3.11+ is required (3.13 recommended)."
    exit 1
fi

echo "[1/5] Removing old venv..."
rm -rf venv

echo "[2/5] Creating venv..."
"$PYTHON" -m venv venv

echo "[3/5] Upgrading pip..."
venv/bin/python -m pip install --upgrade pip setuptools wheel

echo "[4/5] Installing core dependencies..."
venv/bin/python -m pip install -r requirements.txt

echo "[5/5] CUDA dependencies..."
if [ "$NOCUDA" -eq 1 ]; then
    echo "Skipped by --no-cuda."
elif command -v nvidia-smi >/dev/null 2>&1; then
    if ! venv/bin/python -m pip install -r requirements-cuda.txt; then
        echo
        echo "WARNING: CUDA dependencies failed to install."
        echo "The application will still work on CPU."
    fi
else
    echo "NVIDIA GPU not detected; core/CPU installation is enough."
fi

if [ -f "ffmpeg/ffmpeg" ]; then
    chmod +x "ffmpeg/ffmpeg" "ffmpeg/ffprobe" 2>/dev/null || true
fi

echo
echo "Done. Launch with: ./run.sh"
