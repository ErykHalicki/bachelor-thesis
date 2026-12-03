"""Goal-conditioned BC and RL baselines on the same data, features, tasks and practice protocol
as gcsearch: one agent per module, `offline` trains them on the pretraining episodes and
`online` in serial practice (see each module's docstring)."""

from .agents import METHODS, PolicyOf, save_agent, setup_agent
from .common import DEFAULTS

__all__ = ["DEFAULTS", "METHODS", "PolicyOf", "save_agent", "setup_agent"]
