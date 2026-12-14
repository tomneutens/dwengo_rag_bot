#!/usr/bin/env bash
# Start llama-server for a Qwen4 GSQ-RCO build.
#
# The model is two GGUF shards; the second one is the n-gram embedding table, which lives in
# ngram/. Builds that have --ple load the table directly. Builds without it expect the table
# next to the model under the name of shard 2, so we create that link.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models}"
QUANT="${LLM_QUANT:-IQ3_XXS}"
NGRAM="${LLM_NGRAM:-BF16}"
MODEL="${MODEL_DIR}/Qwen4-35B-A3B-GSQ-RCO-${QUANT}-00001-of-00002.gguf"
SHARD2="${MODEL_DIR}/Qwen4-35B-A3B-GSQ-RCO-${QUANT}-00002-of-00002.gguf"
TABLE="${MODEL_DIR}/ngram/Qwen4-35B-A3B-ngram-${NGRAM}.gguf"

for file in "$MODEL" "$TABLE"; do
  [[ -f "$file" ]] || { echo "Missing $file. Run deploy/download_model.sh first." >&2; exit 1; }
done

args=(-m "$MODEL" --host 0.0.0.0 --port 8080 --alias "${LLM_ALIAS:-qwen4}" -ngl 99 --jinja
      -c "${LLM_CTX:-65536}" -np "${LLM_PARALLEL:-4}")

if llama-server --help 2>&1 | grep -q -- '--ple'; then
  echo "n-gram table: --ple $TABLE"
  args+=(--ple "$TABLE")
else
  echo "This llama.cpp build has no --ple; linking the n-gram table as shard 2."
  [[ -e "$SHARD2" ]] || ln -s "ngram/$(basename "$TABLE")" "$SHARD2"
fi

# Speculative decoding with the model's own MTP layer: the model card measured 0.9x to 1.5x.
# Benchmark before enabling (LLM_MTP=1); it needs --ple.
if [[ "${LLM_MTP:-0}" == "1" ]]; then
  args+=(--spec-type draft-mtp --spec-draft-n-max 3)
fi

echo "llama-server ${args[*]} $*"
exec llama-server "${args[@]}" "$@"
