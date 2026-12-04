"""Batched goal-reaching environments, chosen by the config's `env.name`. Every env keeps its
worlds on `device` and offers:

    num_envs, chunk, action_dim, action_scale, action_clip, control_hz, obs_stride, observation
    random_states(n, rng) -> snapshots (n, D)        set_states(snapshots), snapshot()
    observe() -> obs dict                           observe_states(snapshots) -> obs dict
    step(actions (B, chunk, action_dim)) -> (obs dict plus "snap", each with a time axis of
        chunk // obs_stride, healthy (B,))
    reset_worlds(mask, rng)                         success(snapshots, goal_snapshots) -> (B,) bool
    features(obs), feature_dim, goal_dims, feature_success(z, g)   (state observation only)
    provides -> the keys it offers (thesis.utils.spec): observations, plus `privileged.state`
        (snapshots), `privileged.set_state` (random_states/set_states/observe_states/reset_worlds)
        and `privileged.success` (success), which only a simulator has

Raw env actions are the policy's normalized actions times `action_scale`, clipped to
`action_clip` when it is set. A new environment (another simulator, the real arm) is a module
here implementing this and one branch in `make_env`; no algorithm changes. A real arm
provides no `privileged.*` key, and the gcsearch experiment refuses any task needing one.
"""


SIMULATOR = frozenset({"privileged.state", "privileged.set_state", "privileged.success"})


def env_provides(cfg):
    """What the env `cfg` names provides, without building it (each env's `provides` agrees)."""
    kind = cfg["name"]
    if kind == "pusht":
        from .pusht import PushTEnv

        return PushTEnv.provides
    if kind == "ocbench":
        from .ocbench_env import provided_keys

        return provided_keys(cfg.get("observation", "state"), cfg.get("cameras", ["front"]))
    raise ValueError(f"unknown env '{kind}'; known: pusht, ocbench")


def make_env(cfg, num_envs, device="cuda", seed=0):
    kind = cfg["name"]
    if kind == "pusht":
        from .pusht import PushTEnv

        return PushTEnv(num_envs, chunk=cfg.get("chunk", 10), control_hz=cfg.get("control_hz", 10.0), device=device,
                        compile=cfg.get("compile", True), seed=seed)
    if kind == "ocbench":
        from .ocbench_env import OCBenchEnv

        return OCBenchEnv(cfg["env_name"], num_envs, chunk=cfg.get("chunk", 5),
                          observation=cfg.get("observation", "state"), cameras=cfg.get("cameras", ["front"]),
                          image_size=cfg.get("image_size", 224), tolerance=cfg.get("tolerance", 0.04),
                          device=device, seed=seed)
    raise ValueError(f"unknown env '{kind}'; known: pusht, ocbench")
