#!/bin/bash
# ============================================================
# Download pretrained models for TAPS-VLM
# ============================================================
set -e

# Enable proxy
if [ -f /etc/network_turbo ]; then
    source /etc/network_turbo
    echo "[INFO] Proxy enabled"
fi

MODEL_DIR="./models"
mkdir -p ${MODEL_DIR}

# Parse arguments
DOWNLOAD_ALL=false
MODEL_NAME=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --all) DOWNLOAD_ALL=true; shift;;
        --model) MODEL_NAME="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

download_model() {
    local repo_id=$1
    local local_dir=$2
    local desc=$3

    if [ -d "${local_dir}" ] && [ "$(ls -A ${local_dir} 2>/dev/null)" ]; then
        echo "[SKIP] ${desc} already exists at ${local_dir}"
        return
    fi

    echo "[DOWNLOAD] ${desc}: ${repo_id}"
    python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${repo_id}',
    local_dir='${local_dir}',
    resume_download=True,
)
print('Download complete: ${local_dir}')
"
}

# Required: LLaVA-1.5-7B
echo "============================================"
echo "Downloading required models..."
echo "============================================"
download_model "liuhaotian/llava-v1.5-7b" \
    "${MODEL_DIR}/llava-v1.5-7b" \
    "LLaVA-1.5-7B (required)"

# Optional models
if [ "$DOWNLOAD_ALL" = true ]; then
    echo ""
    echo "============================================"
    echo "Downloading optional models..."
    echo "============================================"

    download_model "liuhaotian/llava-v1.5-13b" \
        "${MODEL_DIR}/llava-v1.5-13b" \
        "LLaVA-1.5-13B"

    download_model "liuhaotian/llava-v1.6-vicuna-7b" \
        "${MODEL_DIR}/llava-v1.6-vicuna-7b" \
        "LLaVA-NeXT-7B"

    download_model "Qwen/Qwen-VL-Chat" \
        "${MODEL_DIR}/Qwen-VL-Chat" \
        "Qwen-VL-Chat"
fi

# Specific model
if [ -n "$MODEL_NAME" ]; then
    case $MODEL_NAME in
        llava-13b)
            download_model "liuhaotian/llava-v1.5-13b" "${MODEL_DIR}/llava-v1.5-13b" "LLaVA-1.5-13B";;
        llava-next)
            download_model "liuhaotian/llava-v1.6-vicuna-7b" "${MODEL_DIR}/llava-v1.6-vicuna-7b" "LLaVA-NeXT-7B";;
        qwen-vl)
            download_model "Qwen/Qwen-VL-Chat" "${MODEL_DIR}/Qwen-VL-Chat" "Qwen-VL-Chat";;
        *)
            echo "Unknown model: $MODEL_NAME";;
    esac
fi

echo ""
echo "============================================"
echo "Model download complete!"
echo "Models saved to: ${MODEL_DIR}/"
ls -la ${MODEL_DIR}/
echo "============================================"
