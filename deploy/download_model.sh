#!/usr/bin/env bash
# Download the Qwen4 GSQ-RCO build and its n-gram table (about 15 GB + 41 GB) into ./models.
# Usage: deploy/download_model.sh [QUANT] [NGRAM]     defaults: IQ3_XXS BF16
set -euo pipefail
QUANT="${1:-IQ3_XXS}"
NGRAM="${2:-BF16}"
DEST="${MODEL_DIR:-./models}"
command -v hf >/dev/null || { echo 'Install the Hugging Face CLI first: pip install -U "huggingface_hub[cli]"' >&2; exit 1; }
mkdir -p "$DEST"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  --include "*${QUANT}*.gguf" "ngram/*${NGRAM}*" --local-dir "$DEST"
ls -lh "$DEST" "$DEST/ngram"
