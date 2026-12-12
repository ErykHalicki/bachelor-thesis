#!/usr/bin/env bash
# Build the Unsloth GGUF LoRA environment (the `agent-train` extra) in one command, idempotently.
#
#   src/thesis/scripts/agent_train/setup_env.sh [VENV_PATH]
#
# VENV_PATH (or $AGENT_TRAIN_VENV) defaults to <repo>/.venv-agent-train. Run from anywhere; needs uv
# (~/.local/bin/uv or on PATH) and network access. On a Slurm cluster, run it inside a CPU job on a node
# that can see a GPU of the kind you will train on, or set AGENT_TRAIN_TORCH_INDEX yourself.
#
# What it does:
#   1. creates the venv (python 3.12, uv-managed so Python.h is there for Triton's launcher build) if missing;
#   2. picks the torch build: any GPU below compute capability 8.0 (V100 sm_70, T4 / RTX 20xx sm_75) gets the
#      cu126 wheels (torch's CUDA 12.8+ builds dropped sm_70); otherwise the default PyPI build. Override with
#      AGENT_TRAIN_TORCH_INDEX=cu126|default;
#   3. installs torch/torchvision, then `-e <repo>[agent-train]` (unsloth, transformers 5.18, lerobot from
#      external/lerobot, hydra, ...) pinned by constraints.txt (the versions measured on eryk-pc, 2026-12-11);
#   4. post-install fixes: torchvision whose ops do not load against torch is reinstalled from the torch index;
#      mslk (pulled by xformers) is removed when it breaks `import torchao.quantization`;
#   5. runs every patch in patches/ (each idempotent);
#   6. checks that unsloth, thesis and the LeRobot dataset reader import.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
VENV="${1:-${AGENT_TRAIN_VENV:-$REPO/.venv-agent-train}}"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
PY="$VENV/bin/python"
TORCH_VERSION=2.14.1
TORCHVISION_VERSION=0.29.1

if [[ ! -x "$PY" ]]; then
    "$UV" venv --python 3.12 --managed-python "$VENV"
fi
if [[ ! -f "$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')/Python.h" ]]; then
    echo "setup_env: $VENV has no Python.h, so Triton cannot build its CUDA launcher; delete the venv and rerun (it is recreated on a uv-managed python)" >&2
    exit 1
fi

INDEX="${AGENT_TRAIN_TORCH_INDEX:-}"
if [[ -z "$INDEX" ]]; then
    INDEX=default
    if command -v nvidia-smi >/dev/null 2>&1; then
        min_cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -n | head -1 || true)"
        if [[ -n "$min_cc" ]] && awk "BEGIN{exit !($min_cc < 8.0)}"; then
            INDEX=cu126
        fi
    fi
fi
echo "setup_env: venv=$VENV repo=$REPO torch index=$INDEX"

if [[ "$INDEX" == cu126 ]]; then
    TORCH_URL=https://download.pytorch.org/whl/cu126
    "$UV" pip install --python "$PY" --index-url "$TORCH_URL" \
        "torch==$TORCH_VERSION+cu126" "torchvision==$TORCHVISION_VERSION+cu126"
    EXTRA=(--extra-index-url "$TORCH_URL" --index-strategy unsafe-best-match)
else
    TORCH_URL=""
    "$UV" pip install --python "$PY" "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
    EXTRA=()
fi

# Run from the repo so uv reads uv.toml and [tool.uv.sources] (lerobot from external/lerobot).
(cd "$REPO" && "$UV" pip install --python "$PY" "${EXTRA[@]}" -c "$HERE/constraints.txt" -e ".[agent-train]")

if ! "$PY" -c "import torch, torchvision; torch.ops.torchvision.nms" >/dev/null 2>&1; then
    echo "setup_env: torchvision ops do not load against torch; reinstalling from the torch index"
    if [[ -n "$TORCH_URL" ]]; then
        "$UV" pip install --python "$PY" --reinstall --no-deps --index-url "$TORCH_URL" \
            "torchvision==$TORCHVISION_VERSION+cu126"
    else
        "$UV" pip install --python "$PY" --reinstall --no-deps "torchvision==$TORCHVISION_VERSION"
    fi
fi

if ! "$PY" -c "import torchao.quantization" >/dev/null 2>&1; then
    if "$PY" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('mslk') is None)"; then
        echo "setup_env: mslk breaks torchao's import (ABI mismatch with this torch); removing it (xformers then stays off)"
        "$UV" pip uninstall --python "$PY" mslk
    fi
fi

for patch in "$HERE"/patches/[0-9]*.py; do
    "$PY" "$patch"
done

CHECK="$(mktemp -d)/check.py"
cat > "$CHECK" <<'EOF'
import torch
import thesis
from lerobot.datasets.lerobot_dataset import LeRobotDataset
if torch.cuda.is_available():
    import unsloth
    import triton
    import triton.language as tl

    @triton.jit
    def _double(x_ptr, n, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(x_ptr + i, tl.load(x_ptr + i, mask=i < n) * 2, mask=i < n)

    x = torch.ones(8, device="cuda")
    _double[(1,)](x, 8, BLOCK=8)
    assert x.sum().item() == 16, "triton kernel gave a wrong result"
    print("setup_env: ok (triton kernel ran), torch", torch.__version__, "arch", torch.cuda.get_arch_list(), "unsloth", unsloth.__version__)
else:
    print("setup_env: ok (no GPU visible, unsloth import not checked), torch", torch.__version__, torch.cuda.get_arch_list())
EOF
"$PY" "$CHECK"
