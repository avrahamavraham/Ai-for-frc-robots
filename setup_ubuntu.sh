#!/usr/bin/env bash
# ==============================================================================
# Ubuntu Server ARM64 (aarch64) Automated Setup Script
# Tested for Oracle Cloud Always Free VM.Standard.A1.Flex (4 OCPU, 24 GB RAM)
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/venv"
ARCH="$(uname -m)"

echo "============================================================"
echo " FRC Swerve RL Training & Deployment Environment Setup"
echo " Architecture : ${ARCH}"
echo " Project Dir  : ${PROJECT_DIR}"
echo "============================================================"

if [[ "${ARCH}" != "aarch64" && "${ARCH}" != "arm64" ]]; then
    echo "[WARN] Detected architecture '${ARCH}' (expected 'aarch64' for Oracle Cloud A1)."
    echo "       Continuing anyway with CPU-optimized packages..."
fi

echo "[1/6] Updating apt repositories and installing system packages..."
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    pkg-config \
    git \
    tmux \
    htop \
    swig \
    libopenblas-dev \
    libgomp1 \
    libffi-dev \
    libssl-dev \
    libsdl2-dev

echo "[2/6] Creating Python virtual environment at ${VENV_DIR}..."
python3 -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "[3/6] Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel

echo "[4/6] Installing CPU-optimized PyTorch for ${ARCH}..."
if ! pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; then
    echo "[WARN] PyTorch CPU index wheel unavailable for this Python/arch; falling back to default PyPI..."
    pip install --no-cache-dir torch
fi

echo "[5/6] Installing RL training, ONNX, YAML, and NetworkTables 4 dependencies..."
pip install --no-cache-dir \
    "numpy>=1.26.0" \
    "pyyaml>=6.0" \
    "gymnasium>=0.29.0" \
    "stable-baselines3[extra]>=2.3.0" \
    "onnx>=1.15.0" \
    "onnxruntime>=1.17.0" \
    "onnxscript>=0.1.0" \
    "tensorboard>=2.15.0" \
    "matplotlib>=3.8.0"

# Install pyntcore (RobotPy WPILib NT4 bindings)
if ! pip install --no-cache-dir "pyntcore>=2025.0.0"; then
    echo "[WARN] Default pyntcore install failed; trying RobotPy PyPI index..."
    pip install --no-cache-dir --extra-index-url https://wpilib.jfrog.io/artifactory/api/pypi/wpilib-python-release-2026/simple pyntcore \
        || echo "[WARN] Could not install pyntcore on this host. Training still works; install pyntcore on deployment device."
fi

# Pygame is optional on headless training servers
pip install --no-cache-dir "pygame>=2.5.0" || echo "[INFO] Skipping pygame on headless server."

echo "[6/6] Verifying installed packages..."
python - <<'PYEOF'
import importlib
for mod in ["numpy", "yaml", "gymnasium", "stable_baselines3", "torch", "onnx", "onnxruntime"]:
    m = importlib.import_module(mod)
    ver = getattr(m, "__version__", "ok")
    print(f"  [OK] {mod:20s} {ver}")

for opt in ["ntcore", "pygame"]:
    try:
        m = importlib.import_module(opt)
        print(f"  [OK] {opt:20s} {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"  [--] {opt:20s} (not installed / optional for headless training)")
PYEOF

echo ""
echo "============================================================"
echo " Setup Complete!"
echo " Next steps:"
echo "   1. Activate venv:   source venv/bin/activate"
echo "   2. Benchmark sim:   python3 frc_sim.py"
echo "   3. Train on 4 OCPU: OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 train_ai.py --n-envs 4"
echo "============================================================"
