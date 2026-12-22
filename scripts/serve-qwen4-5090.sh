#!/usr/bin/env bash
# Qwen4-35B-A3B NVFP4 (nvidia/Qwen4-35B-A3B-NVFP4) on one RTX 5090 (SM120, 32 GB) in WSL2 — vLLM.
#
# Run inside OMEN's WSL (Ubuntu-24.04, golden7):
#   ./serve-qwen4-5090.sh [PROFILE]
# PROFILE: tuned (default, MTP 1) | throughput (MTP off) | recipe (MTP 3)
#
# Port 8000 is already port-proxied from Windows by netsh portproxy (172.30.98.221:8000),
# so the Mac reaches it at http://192.168.8.30:8000.
set -euo pipefail
PROFILE=${PROFILE:-tuned}
NAME=${NAME:-qwen4-5090}
PORT=${PORT:-8000}
MAXLEN=${MAXLEN:-104448}
GMU=${GMU:-0.945}
MAXSEQS=${MAXSEQS:-16}
MODELDIR=${MODELDIR:-$HOME/models/Qwen4-35B-A3B-NVFP4}
IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
SERVED=${SERVED:-Qwen4-35B-A3B}

mtp() { echo "{\"method\":\"mtp\",\"num_speculative_tokens\":$1,\"index_share_for_mtp_iteration\":true}"; }

case "$PROFILE" in
  tuned)      EXTRA=(--speculative-config "$(mtp 1)") ;;
  throughput) EXTRA=() ;;
  recipe)     EXTRA=(--speculative-config "$(mtp 3)") ;;
  *) echo "PROFILE must be tuned|throughput|recipe" >&2; exit 1 ;;
esac

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --ipc=host --network host --ulimit memlock=-1 \
  -v "$MODELDIR:/model:ro" \
  -v "$HOME/.cache/vllm-qwen4-5090:/root/.cache/vllm" \
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  "$IMAGE" /model \
  --served-model-name "$SERVED" --host 0.0.0.0 --port "$PORT" \
  --trust-remote-code --enable-prefix-caching -tp 1 \
  --max-num-seqs "$MAXSEQS" \
  --max-model-len "$MAXLEN" \
  --gpu-memory-utilization "$GMU" \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --engram-config '{"disk_offload":true}' --moe-backend marlin \
  --async-scheduling-depth 3 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  "${EXTRA[@]}"

echo "waiting for :$PORT ..."
for i in $(seq 1 180); do
  if curl -sf "localhost:$PORT/v1/models" >/dev/null; then break; fi
  docker ps -q -f name="^$NAME$" | grep -q . || { docker logs --tail 50 "$NAME"; exit 1; }
  sleep 10
done
curl -sf "localhost:$PORT/v1/models" | head -c 300; echo
docker logs "$NAME" 2>&1 | grep -E "GPU KV cache size|Maximum concurrency|Application startup complete|error|Error" | tail -5
echo "ready: PROFILE=$PROFILE on :$PORT"
