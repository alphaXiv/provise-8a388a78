#!/usr/bin/env bash
set -euo pipefail

python -m pip install --no-cache-dir -e . \
  "transformers>=4.57,<5" \
  "accelerate>=1.2" \
  "qwen-vl-utils>=0.0.14" \
  "huggingface-hub>=0.34" \
  "hf-transfer>=0.1.9" \
  "safetensors>=0.5"

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PROVISE_CONCISE_OUTPUT=1

python scripts/reproduce_claims.py
