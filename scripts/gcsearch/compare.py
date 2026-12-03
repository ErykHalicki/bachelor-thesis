"""Tables and figures of the gcsearch comparison under /mnt/hdd/gcsearch/compare.

    python scripts/gcsearch/compare.py [--root /mnt/hdd/gcsearch/compare] [--out writing/reports/gcsearch]

Offline: every `offline_<tag>/<method>_seed<s>/evals.jsonl`, the final evaluation per seed.
Online: every `online_<tag>/<method>_seed<s>/log.json` (gcsearch's own runs included), the
evaluation curve against robot hours and its final point. Success is mean +- std over seeds
in %. Writes compare.md and online_curves.{pdf,png} (erykstyle).
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "projects/paper-figures"))
import erykstyle as es  # noqa: E402

SUITES = {"random": "eval/{}/success", "demo": "eval/demo/{}/success"}
NAMES = {"gcbc": "GCBC", "gcbc_flow": "Flow GCBC", "gciql": "GCIQL", "hiql": "HIQL", "crl": "CRL", "sac": "SAC+HER",
         "dreamer": "DreamerV3", "gcsearch": "gcsearch", "gcsl": "GCSL", "sac_utd250": "SAC+HER (UTD 250)",
         "dreamer_utd250": "DreamerV3 (UTD 250)"}


def fmt(values):
    v = 100 * np.asarray(values)
    return f"{v.mean():.1f} ± {v.std():.1f} (n={len(v)})" if len(v) else "–"


def offline(root):
    rows = defaultdict(lambda: defaultdict(list))
    for f in sorted(root.glob("offline_*/*_seed*/evals.jsonl")):
        last = json.loads(f.read_text().splitlines()[-1])
        tag = f.parent.parent.name.removeprefix("offline_")
        for key in last:
            for suite, pat in SUITES.items():
                planner = key[len("eval/demo/") if suite == "demo" else len("eval/"):].split("/")[0]
                if key == pat.format(planner):
                    label = NAMES.get(tag, tag) + ("" if planner == "policy" and tag != "gcsearch" else f" [{planner}]")
                    rows[label][suite].append(last[key])
    return rows


def online(root):
    runs = defaultdict(lambda: defaultdict(list))
    for f in sorted(root.glob("online_*/*_seed*/log.json")):
        evals = json.loads(f.read_text())["evals"]
        tag = f.parent.parent.name.removeprefix("online_")
        planners = sorted({k.split("/")[-2] for k in evals[0] if k.startswith("eval/demo/") and k.endswith("/success")})
        for planner in planners:
            label = NAMES.get(tag, tag) + ("" if planner == "policy" and tag != "gcsearch" else f" [{planner}]")
            hours = np.array([e["robot_hours"] for e in evals])
            for suite, pat in SUITES.items():
                runs[label][suite].append((hours, np.array([e[pat.format(planner)] for e in evals])))
    return runs


def table(title, rows):
    lines = [f"### {title}", "", "| method | random goals | demo goals (+5 decisions) |", "|---|---|---|"]
    for label, suites in rows.items():
        lines.append(f"| {label} | {fmt(suites['random'])} | {fmt(suites['demo'])} |")
    return "\n".join(lines) + "\n"


def curves(runs, out):
    fig, axes = es.panels(2, height=2.6)
    styles = [("GCSL", es.LAVENDER, "s"), ("GCIQL", es.LAVENDER_TINT, "^"), ("SAC+HER", es.PINK, "D"),
              ("DreamerV3", es.PINK_TINT, "v"), ("gcsearch [policy]", es.GREEN_TINT, "o"),
              ("gcsearch [search]", es.GREEN, "o")]
    for ax, suite, title in ((axes[0], "random", "Random goals"), (axes[1], "demo", "Demo goals")):
        for label, color, marker in styles:
            options = [k for k in runs if k == label or k.startswith(label.split(" [")[0] + " (UTD")]
            if label.startswith("gcsearch"):
                options = [label] if label in runs else []
            if not options:
                continue
            best = max(options, key=lambda k: np.mean([r[-1] for _, r in runs[k][suite]]))
            series = runs[best][suite]
            n = min(len(h) for h, _ in series)
            x = series[0][0][:n]
            mean, std = es.seeds(np.stack([100 * r[:n] for _, r in series]))
            es.curve(ax, x, mean, std, color=color, marker=marker, label=best.replace(" [search]", " (search)")
                     .replace(" [policy]", " (policy)"), markevery=4)
        es.percent(ax, top=60 if suite == "demo" else 80, step=20)
        ax.set_xlabel("Robot hours practised")
        ax.set_ylabel(f"{title}: success")
    es.legend(fig, axes[0], ncol=3)
    for ext in ("pdf", "png"):
        es.save(fig, out / f"online_curves.{ext}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/mnt/hdd/gcsearch/compare")
    p.add_argument("--out", default="writing/reports/gcsearch")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    off, on = offline(root), online(root)
    final = {k: {s: [r[-1] for _, r in v[s]] for s in v} for k, v in on.items()}
    start = {k: {s: [r[0] for _, r in v[s]] for s in v} for k, v in on.items()}
    md = (table("Offline (pretraining data only, final checkpoint)", off)
          + "\n" + table("Online serial practice: start", start)
          + "\n" + table("Online serial practice: after practice", final))
    (out / "compare.md").write_text(md)
    print(md)
    if on:
        curves(on, out)


if __name__ == "__main__":
    main()
