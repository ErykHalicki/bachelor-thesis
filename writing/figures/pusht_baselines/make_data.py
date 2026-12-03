"""CSVs for the state-based Push-T baseline comparison from a copy of eryk-pc:/mnt/hdd/gcsearch/compare.

    python make_data.py <compare_dir>
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "projects/paper-figures"))
import figdata

ROOT = Path(sys.argv[1])
OUT = Path(__file__).parent / "data"
SEEDS = (0, 1, 2)
SUITES = {"random": "", "demo": "demo/"}
METHODS = {"gcbc": ("gcbc", "gcsl"), "gcbc_flow": ("gcbc_flow", None), "hiql": ("hiql", None), "crl": ("crl", None),
           "gciql": ("gciql", "gciql"), "dreamer": ("dreamer", "dreamer"), "sac": ("sac", "sac"),
           "gcsearch": ("gcsearch", "gcsearch")}


def key(method, suite):
    planner = "search" if method == "gcsearch" else "policy"
    return f"eval/{SUITES[suite]}{planner}/success"


def offline(method, suite):
    rows = [[json.loads(l) for l in open(ROOT / f"offline_{method}/{method}_seed{s}/evals.jsonl")] for s in SEEDS]
    return [r[-1][key(method, suite)] * 100 for r in rows]


def online_evals(tag, method):
    return [json.load(open(ROOT / f"online_{tag}/{method}_seed{s}/log.json"))["evals"] for s in SEEDS]


def online_final(tag, method, suite):
    if not (ROOT / f"online_{tag}").exists():
        return [np.nan] * len(SEEDS)
    return [e[-1][key(method, suite)] * 100 for e in online_evals(tag, method)]


for suite in SUITES:
    series = {"offline": [], "online": [], "utd": []}
    for off, on in METHODS.values():
        series["offline"].append(offline(off, suite))
        series["online"].append(online_final(on, on, suite) if on else [np.nan] * 3)
        series["utd"].append(online_final(f"{on}_utd250", on, suite) if on else [np.nan] * 3)
    figdata.grouped_bars(OUT / f"final_{suite}.csv", series)
    print(suite, {k: np.round(np.nanmean(v, axis=1), 1).tolist() for k, v in series.items()})

for tag in ("gcsl", "gciql", "sac", "dreamer", "gcsearch", "sac_utd250", "dreamer_utd250", "gcsearch_utd250"):
    method = tag.split("_utd")[0]
    evals = online_evals(tag, method)
    hours = np.mean([[e["robot_hours"] for e in run] for run in evals], axis=0)
    for suite in SUITES:
        runs = [[e[key(method, suite)] * 100 for e in run] for run in evals]
        figdata.curve(OUT / f"curve_{suite}_{tag}.csv", hours, runs)
