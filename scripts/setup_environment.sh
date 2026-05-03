#!/bin/bash
# ============================================================
# TAPS-VLM Environment Setup Script
# ============================================================
set -e

echo "============================================"
echo "TAPS-VLM Environment Setup"
echo "============================================"

# Enable proxy if available (AutoDL)
if [ -f /etc/network_turbo ]; then
    source /etc/network_turbo
    echo "[INFO] Proxy enabled"
fi

# Create conda environment
echo "[1/5] Setting up Python environment..."
if ! conda env list | grep -q "taps-vlm"; then
    conda create -n taps-vlm python=3.10 -y
    echo "[INFO] Created conda environment: taps-vlm"
else
    echo "[INFO] Conda environment 'taps-vlm' already exists"
fi

eval "$(conda shell.bash hook)"
conda activate taps-vlm

# Install PyTorch
echo "[2/5] Installing PyTorch..."
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# Install core dependencies
echo "[3/5] Installing core dependencies..."
pip install -r requirements.txt

# Install LLaVA
echo "[4/5] Installing LLaVA..."
pip install git+https://github.com/haotian-liu/LLaVA.git

# Verify installation
echo "[5/5] Verifying installation..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
    mem = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f'GPU memory: {mem:.1f} GB')
"

echo ""
echo "============================================"
echo "Setup complete!"
echo "Activate with: conda activate taps-vlm"
echo "============================================"
