#!/usr/bin/env bash
# The agent evaluation GUI (experiments/agent/gui.py): prints the page's link, serves it until Ctrl-C.
# Everything else (servers, dataset, model, directive, goals) is set on the page and remembered
# in ~/.config/thesis/agent_gui.json. Extra arguments go to the GUI, e.g. --port 8801, or
# --watch HOST:PORT to only watch a harness.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$repo"
exec "$repo/.venv/bin/python" -m thesis.experiments.agent.gui "$@"
