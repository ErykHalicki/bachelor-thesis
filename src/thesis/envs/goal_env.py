"""Batched goal-reaching environments, chosen by the config's `env.name`. Every env keeps its
worlds on `device` and offers:

    num_envs, chunk, action_dim, action_scale, action_clip, control_hz, state_dim
    random_states(n, rng) -> snapshots (n, D)        set_states(snapshots), snapshot()
    observe() -> obs dict                           observe_states(snapshots) -> obs dict
    step(actions (B, chunk, action_dim)) -> (obs dict plus "snap", each with a time axis of
        chunk: one row per control step, as a dataset stores them, healthy (B,))
    reset_worlds(mask, rng)                         success(snapshots, goal_snapshots) -> (B,) bool
    provides -> the keys it offers (thesis.utils.spec): observations, plus `privileged.state`
        (snapshots), `privileged.set_state` (random_states/set_states/observe_states/reset_worlds)
        and `privileged.success` (success), which only a simulator has

Observations are dataset-keyed, exactly as a recording stores them: `observation.state`
(B, dim) and camera frames (`observation.images.<cam>`, or Push-T's `observation.image`)
as (B, 3, H, W) uint8, so a model trained on recorded
data reads an env frame unchanged. A goal is a snapshot, and `observe_states` of it is the
goal observation in the same keys.

Actions are raw, in the env's own units, exactly as a recording stores them; `action_scale`
is their typical magnitude (the action stats of a model starting from scratch) and
`action_clip` their bound, when there is one. A new environment is a module here implementing this and one
branch in `make_env`; no algorithm changes.
"""


SIMULATOR = frozenset({"privileged.state", "privileged.set_state", "privileged.success"})


def env_provides(cfg):
    """What the env `cfg` names provides, without building it (each env's `provides` agrees)."""
    kind = cfg["name"]
    if kind == "pusht":
        from .pusht import PushTEnv

        return PushTEnv.keys(cfg.get("image", False))
    if kind == "ocbench":
        from .ocbench_env import provided_keys

        return provided_keys(cfg.get("observation", "state"), cfg.get("cameras", ["front"]))
    raise ValueError(f"unknown env '{kind}'; known: pusht, ocbench")


def make_env(cfg, num_envs, device="cuda", seed=0):
    kind = cfg["name"]
    if kind == "pusht":
        from .pusht import PushTEnv

        return PushTEnv(num_envs, chunk=cfg.get("chunk", 10), control_hz=cfg.get("control_hz", 10.0), device=device,
                        compile=cfg.get("compile", True), seed=seed, image=cfg.get("image", False),
                        image_size=cfg.get("image_size", 224))
    if kind == "ocbench":
        from .ocbench_env import OCBenchEnv

        return OCBenchEnv(cfg["env_name"], num_envs, chunk=cfg.get("chunk", 5),
                          observation=cfg.get("observation", "state"), cameras=cfg.get("cameras", ["front"]),
                          image_size=cfg.get("image_size", 224), tolerance=cfg.get("tolerance", 0.04),
                          render_every=cfg.get("render_every"), device=device, seed=seed)
    raise ValueError(f"unknown env '{kind}'; known: pusht, ocbench")
