"""Success rates of recorded agent episodes, read from the datasets themselves.

    python -m thesis.scripts.agent_outcomes ROOT [ROOT ...]

Each ROOT is a finalized dataset recorded by the agent harness with a judge. The outcome of an
episode is LeRobot's next.success on its last frame; the columns are checked as they are read
(one next.done per episode, on its last frame, no success before it), so a recording that broke
that contract fails here instead of being counted. Exits non-zero when one does.
"""

import argparse
import sys
from pathlib import Path

from thesis.datasets.agent_transcripts import episode_outcomes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+")
    a = p.parse_args(argv)
    bad = False
    for root in a.roots:
        name = Path(root).name
        try:
            outcomes = episode_outcomes(root)
        except (OSError, ValueError) as err:
            print(f"{name}: {err}", flush=True)
            bad = True
            continue
        if outcomes is None:
            print(f"{name}: recorded without a judge (no next.success)", flush=True)
            continue
        won = [ep for ep, s in outcomes.items() if s]
        print(f"{name}: {len(won)}/{len(outcomes)} succeeded; episodes {won}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
