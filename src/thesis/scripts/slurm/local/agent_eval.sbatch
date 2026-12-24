#!/bin/bash
# The base Qwen4-35B-A3B driving the agent harness on the Genesis pick-and-place benchmark
# (run=agent_genesis) on eryk-pc: llama-server on the V100 (layers that don't fit in
# RAM), one Genesis harness per task on the RTX 2060, and one runner per task
# (experiments/agent/runner.py), PAR tasks at a time (default 2: each Genesis takes ~3.3 GB of
# the RAM that otherwise caches the model's CPU-side weights) on separate llama.cpp slots.
#
#   OUT=<dir> sbatch src/thesis/scripts/slurm/local/agent_eval.sbatch
#   TASKS="place" SEEDS="1000" OUT=<dir> sbatch ...            # one episode, as a timing check
#
# Env knobs: TASKS (place bin stack color), PAR (tasks at once), SEEDS (1000..1009), BUDGET (context tokens per
# episode), MAX_TURNS, THINK (reasoning tokens per reply), PY (a python with Genesis and
# lerobot), LLAMA (llama-server), GGUF, MMPROJ, LORA (a GGUF adapter from the fine-tune's export, applied at scale 1;
# unset serves the base model), STREAM (1 by default: the runners stream replies to the harnesses' live view; 0 off),
# JUDGE (1: the model also judges each episode, experiments/agent/judge.py; off by default),
# DIRECTIVE (the task in words the model gets with the sim's goal render).
# Watch it live from the Mac: python -m thesis.experiments.agent.gui --ssh pc --out $OUT (reads $OUT/logs/harness_ports).
# Each task records a LeRobot dataset $OUT/<task> (the harness's HF_LEROBOT_HOME is $OUT, the repo id the task): the transcript, every image the
# model got (views/) and the sim's verdict as next.success on each episode's last frame.
# The success rates at the end are read from the finalized datasets (scripts/agent_outcomes.py).
#SBATCH --partition=main
#SBATCH --gres=gpu:v100:1,gpu:rtx2060:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=27500
#SBATCH --time=12:00:00
#SBATCH --job-name=agent-eval
#SBATCH --output=agent-eval-%j.out

set -uo pipefail
export PYTHONUNBUFFERED=1 PYOPENGL_PLATFORM=egl
REPO=${REPO:-$PWD}
OUT=${OUT:?set OUT to the output directory}
TASKS=${TASKS:-place bin stack color}
SEEDS=${SEEDS:-1000 1001 1002 1003 1004 1005 1006 1007 1008 1009}
# context tokens per episode; llama-server gets PAR x this as one shared KV cache (~11 KB a token at
# q8: only every 4th layer has full attention), and auto-fit moves experts to RAM to make room
BUDGET=${BUDGET:-131072}
DIRECTIVE=${DIRECTIVE:-"Make the scene look like the goal image, which shows zed_left's view of the scene as it should be when you are done."}
MAX_TURNS=${MAX_TURNS:-40}
THINK=${THINK:-16384}
PY=${PY:-$REPO/.venv/bin/python}
# llama.cpp built from source against the CUDA 12.8 in ~/opt/cuda-12.8 (CUDA 13 dropped the V100)
LLAMA=${LLAMA:-$HOME/opt/llama.cpp/src/build/bin/llama-server}
SNAP=$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad
GGUF=${GGUF:-$SNAP/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
MMPROJ=${MMPROJ:-$HOME/.cache/huggingface/hub/models--ggml-org--Qwen4-35B-A3B-GGUF/snapshots/3491e7cd686ae33d406931faf76db98fc6cb9c06/mmproj-Qwen4-35B-A3B-Q8_0.gguf}
# a missing file stops the job: falling back to another would serve different weights under a new weights id
for f in "$LLAMA" "$GGUF" "$MMPROJ"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
PORT=8093
PAR=${PAR:-2}
STREAM=${STREAM:-1}
JUDGE=${JUDGE:-0}
NP=$(( $(echo $TASKS | wc -w) < PAR ? $(echo $TASKS | wc -w) : PAR ))
mkdir -p "$OUT/logs"
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}

# the job sees its two cards in PCI order; llama.cpp gets the V100, Genesis the 2060
V100=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '/V100/{print $1}')
RTX=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' '!/V100/{print $1}')
echo "job ${SLURM_JOB_ID:-} on $(hostname): V100=$V100 RTX=$RTX tasks=[$TASKS] seeds=[$SEEDS] budget=$BUDGET think=$THINK"

PIDS=()
stop_harnesses() {
    # SIGTERM makes each harness save and finalize its dataset; give it two minutes
    for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
    for _ in $(seq 120); do
        alive=0
        for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ $alive = 0 ] && break
        sleep 1
    done
    for p in "${PIDS[@]}"; do kill -KILL "$p" 2>/dev/null && echo "harness $p killed before finalizing"; done
    PIDS=()
}
cleanup() {
    stop_harnesses
    [ -n "${LLAMA_PID:-}" ] && kill "$LLAMA_PID" 2>/dev/null
}
trap cleanup EXIT

TAGS=$("$PY" "$REPO/src/thesis/scripts/weight_tags.py" --gguf "$GGUF" --mmproj "$MMPROJ" ${LORA:+--lora "$LORA"} --think "$THINK") \
    || { echo "hashing the weights failed"; exit 1; }
echo "weights: $TAGS"
T0=$(date +%s)
CUDA_VISIBLE_DEVICES=$V100 "$LLAMA" -m "$GGUF" --mmproj "$MMPROJ" ${LORA:+--lora "$LORA"} --alias qwen4 --tags "$TAGS" --jinja \
    -fa on -c $((NP * BUDGET)) -kvu -np "$NP" -ctk q8_0 -ctv q8_0 \
    -rea on --reasoning-budget "$THINK" \
    --reasoning-budget-message "Thinking budget reached. Now act: call execute_code." \
    -cram 2048 -t 6 --host 127.0.0.1 --port $PORT > "$OUT/logs/llama-server.log" 2>&1 &
LLAMA_PID=$!
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 $LLAMA_PID 2>/dev/null || { echo "llama-server died"; tail -50 "$OUT/logs/llama-server.log"; exit 1; }
    sleep 5
done
echo "llama-server healthy after $(( $(date +%s) - T0 )) s"
[ -n "${LORA:-}" ] && echo "adapters: $(curl -s "http://127.0.0.1:$PORT/lora-adapters")"

free_port() {
    "$PY" -c "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])"
}

run_group() {
    local i=0 t
    local ports=()
    for t in "$@"; do
        ports+=($(free_port))
        HF_LEROBOT_HOME="$OUT" CUDA_VISIBLE_DEVICES=$RTX "$PY" "$REPO/main.py" run=agent_genesis eval.robot.scene.task=$t \
            agent.port=${ports[$i]} agent.host=127.0.0.1 \
            hydra.run.dir="$OUT/logs/hydra_$t" > "$OUT/logs/harness_$t.log" 2>&1 &
        PIDS+=($!)
        i=$((i + 1))
    done
    i=0
    for t in "$@"; do
        # up means it answers `status` over the wire, not just that it logged its address
        until "$PY" -c "from thesis.utils.wire import Session; print(Session('127.0.0.1:${ports[$i]}', 'agent', {'client': 'probe'}, timeout=30).call('status'))" \
                > /dev/null 2>&1; do
            if ! kill -0 "${PIDS[$i]}" 2>/dev/null || grep -qE "^Traceback|Error executing job" "$OUT/logs/harness_$t.log"; then
                echo "harness $t failed"; tail -40 "$OUT/logs/harness_$t.log"; return 1
            fi
            sleep 5
        done
        echo "harness $t answers on port ${ports[$i]}"
        i=$((i + 1))
    done
    echo "harnesses [$*] up after $(( $(date +%s) - T0 )) s"
    i=0
    : > "$OUT/logs/harness_ports"
    for t in "$@"; do echo "$t ${ports[$i]}" >> "$OUT/logs/harness_ports"; i=$((i + 1)); done
    local runners=()
    i=0
    for t in "$@"; do
        "$PY" -m thesis.experiments.agent.runner --harness 127.0.0.1:${ports[$i]} --repo-id "$t" \
            --endpoint http://127.0.0.1:$PORT/v1 --model qwen4 --seeds $SEEDS --directive "$DIRECTIVE" \
            --goal "render:zed_left=the solved scene, rendered from zed_left" \
            --token-budget "$BUDGET" --max-turns "$MAX_TURNS" $([ "$STREAM" = 1 ] && echo --stream) \
            $([ "$JUDGE" = 1 ] || echo --no-judge) \
            > "$OUT/logs/runner_$t.log" 2>&1 &
        runners+=($!)
        i=$((i + 1))
    done
    while :; do
        local alive=0 p
        for p in "${runners[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ $alive = 0 ] && break
        sleep 60
        echo "$(( ($(date +%s) - T0) / 60 )) min: $(cat "$OUT"/*/meta/info.json 2>/dev/null | grep -o '"total_episodes": *[0-9]*' | awk '{s += $NF} END {print s + 0}') episodes saved;" \
            "$(free -m | awk '/Mem/{print $3 " MB used, " $6 " MB cache"}');" \
            "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
    done
    stop_harnesses
}

set -- $TASKS
while [ $# -gt 0 ]; do
    group=("${@:1:$PAR}")
    shift $(( $# < PAR ? $# : PAR ))
    run_group "${group[@]}" || exit 1
done
grep -h "prompt eval time\|       eval time" "$OUT/logs/llama-server.log" | tail -4
echo "all tasks finished after $(( $(date +%s) - T0 )) s"
"$PY" -m thesis.scripts.agent_outcomes $(for t in $TASKS; do echo "$OUT/$t"; done)
