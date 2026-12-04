"""Push-T as stable-worldmodel registers it (`swm/PushT-v1`, vendored in external/h-jepa):
the env LeWM's Push-T goal protocol is scored in, one world per instance. The batched Push-T
gcsearch trains in is `pusht.PushTEnv`."""

import sys
from pathlib import Path

ENV_ID = "swm/PushT-v1"
REFERENCE = Path(__file__).resolve().parents[3] / "external" / "h-jepa"


def make_pusht(resolution):
    import gymnasium as gym

    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    import stable_worldmodel.envs  # noqa: F401  (registers swm/PushT-v1)

    return gym.make(ENV_ID, resolution=int(resolution)).unwrapped
