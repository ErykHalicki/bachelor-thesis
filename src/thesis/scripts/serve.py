#!/usr/bin/env python3
"""The remote server: run one on any box, and clients open sessions on it over the network.

It starts up knowing nothing: each client's handshake names the session kind and carries
the config of what to build (utils/wire.py), so the same process serves

    policy   remote inference for on-robot rollouts (experiments/eval/serving.py)
             client: python main.py run=b601_irl load=<run_id> eval.server=<this-host>:8080
    robot    any lerobot robot, real or simulated (envs/remote.py)
             client: eval.robot='{type: remote, server: <this-host>:8080, robot: {type: b601_genesis}}'
    teleop   any lerobot teleoperator, e.g. the leader arm (envs/remote.py)
             client: python main.py run=b601_teleop eval=b601_genesis_remote_teleop \
                       eval.actor.teleop.server=<this-host>:8080
    stereo   a stereo matcher (Fast-FoundationStereo) for the agent harness's arm.depth()
             (utils/stereo.py); client: `server: <this-host>:8080` in the robot's `stereo:` block
    segment  SAM3 text-prompted segmentation for the harness's arm.segment()/arm.locate()
             (utils/segment.py); client: `agent.segment.server: <this-host>:8080`

One session per kind at a time; a second client asking for a busy kind is refused as BUSY,
while `--status` always answers.

    python src/thesis/scripts/serve.py                        # 0.0.0.0:8080
    python src/thesis/scripts/serve.py --port 9000 --device cuda:1

Serving a policy requires the `serve` extra (`uv pip install -e ".[serve]"`).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from thesis.utils.wire import Server, serve, status  # noqa: E402

KINDS = {
    "policy": "thesis.experiments.eval.serving:PolicySession",
    "robot": "thesis.envs.remote:RobotSession",
    "teleop": "thesis.envs.remote:TeleopSession",
    "stereo": "thesis.utils.stereo:MatcherSession",
    "segment": "thesis.utils.segment:SegmenterSession",
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0", help="interface to bind (default: all)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--device", default=None, help="torch device for policies, stereo matchers and segmenters (default: cuda if available)")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                   help="dotlist override applied to every served checkpoint's stored "
                        "config before the model builds, e.g. "
                        "--override 'algorithm.inference_streams=[action]' to serve a "
                        "selfwam arm policy-only (its clean-action stream has no rows "
                        "at serve time)")
    p.add_argument("--status", metavar="HOST:PORT", help="ask a running server what it is serving, then exit")
    args = p.parse_args()
    if args.status:
        for key, value in status(args.status).items():
            print(f"{key}: {value}")
        return
    options = {"device": args.device, "overrides": list(args.override)}
    print(f"remote server on {args.host}:{args.port}, kinds: {', '.join(KINDS)}", flush=True)
    try:
        serve(Server(KINDS, options), args.host, args.port)
    except KeyboardInterrupt:
        print("\nstopped.")


if __name__ == "__main__":
    main()
