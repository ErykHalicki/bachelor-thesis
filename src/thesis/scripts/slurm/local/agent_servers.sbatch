#!/bin/bash
# The eryk-pc side of a real-arm agent session (run=agent_real on zima-brain): llama-server with
# Qwen4-35B-A3B on the V100, and scripts/serve.py on the RTX 2060 for the harness's stereo matcher
# (arm.depth/arm.points) and SAM3 segmenter (arm.segment/arm.locate; ~2 GB, loaded on the harness's
# first segment session). Both bind to eryk-pc's Tailscale address only, so zima and the Mac
# reach them over the tailnet and nothing else does. Runs until cancelled or TIME.
#
#   sbatch src/thesis/scripts/slurm/local/agent_servers.sbatch
#   # model:   http://100.102.68.50:8093/v1 (alias qwen4)    matcher and segmenter: 100.102.68.50:8080
#
# Env knobs: HOST, PORT (8093), SERVE_PORT (8080), BUDGET (context tokens, 65536), THINK (reasoning
# tokens per reply, 1024; the reasoning effort is always low), LORA (a GGUF adapter; unset serves the base model), PY, LLAMA, GGUF, MMPROJ.
#SBATCH --partition=main
#SBATCH --gres=gpu:v100:1,gpu:rtx2060:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=26000
#SBATCH --time=12:00:00
#SBATCH --job-name=agent-servers
#SBATCH --output=agent-servers-%j.out

set -uo pipefail
export PYTHONUNBUFFERED=1
REPO=${REPO:-$PWD}
PY=${PY:-$REPO/.venv/bin/python}
[ -x "$PY" ] || PY=$HOME/School/thesis/bachelor-thesis/.venv/bin/python
HOST=${HOST:-100.102.68.50}
PORT=${PORT:-8093}
SERVE_PORT=${SERVE_PORT:-8080}
BUDGET=${BUDGET:-65536}
THINK=${THINK:-1024}
LLAMA=${LLAMA:-$HOME/projects/DeformGuava/.cache/llama.cpp/build/bin/llama-server}
SNAP=$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad
GGUF=${GGUF:-$SNAP/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
MMPROJ=${MMPROJ:-$HOME/projects/DeformGuava/.cache/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-Q8_0.gguf}
[ -f "$MMPROJ" ] || MMPROJ=$SNAP/mmproj-F16.gguf
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}

V100=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '/V100/{print $1}')
RTX=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '!/V100/{print $1}')
echo "job ${SLURM_JOB_ID:-} on $(hostname): V100=$V100 RTX=$RTX model http://$HOST:$PORT/v1 matcher $HOST:$SERVE_PORT"

TAGS=$("$PY" "$REPO/src/thesis/scripts/weight_tags.py" --gguf "$GGUF" --mmproj "$MMPROJ" ${LORA:+--lora "$LORA"} --think "$THINK") \
    || { echo "hashing the weights failed"; exit 1; }
echo "weights: $TAGS"
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null; wait' EXIT

CUDA_VISIBLE_DEVICES=$V100 "$LLAMA" -m "$GGUF" --mmproj "$MMPROJ" ${LORA:+--lora "$LORA"} --alias qwen4 --tags "$TAGS" --jinja \
    -fa on -c "$BUDGET" -np 1 -ctk q8_0 -ctv q8_0 \
    -rea on --reasoning-budget "$THINK" \
    --reasoning-budget-message "Thinking budget reached. Now act: call execute_code." \
    -cram 2048 -t 6 --host "$HOST" --port "$PORT" &
PIDS+=($!)
CUDA_VISIBLE_DEVICES=$RTX "$PY" "$REPO/src/thesis/scripts/serve.py" --host "$HOST" --port "$SERVE_PORT" --device cuda &
PIDS+=($!)

until curl -sf "http://$HOST:$PORT/health" > /dev/null; do
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || { echo "a server died"; exit 1; }; done
    sleep 5
done
echo "llama-server healthy"
wait -n "${PIDS[@]}"
echo "a server exited; stopping the other"
