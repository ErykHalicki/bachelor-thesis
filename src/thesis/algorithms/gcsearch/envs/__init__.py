"""Batched goal-reaching environments. Every env keeps its worlds on `device` and offers:

    num_envs, chunk, action_dim, action_scale, action_clip, control_hz, obs_stride, observation
    random_states(n, rng) -> snapshots (n, D)        set_states(snapshots), snapshot()
    observe() -> obs dict                           observe_states(snapshots) -> obs dict
    step(actions (B, chunk, action_dim)) -> (obs dict plus "snap", each with a time axis of
        chunk // obs_stride, healthy (B,))
    reset_worlds(mask, rng)                         success(snapshots, goal_snapshots) -> (B,) bool
    features(obs), feature_dim, goal_dims, feature_success(z, g)   (state observation only)

Raw env actions are the policy's normalized actions times `action_scale`, clipped to
`action_clip` when it is set.
"""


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
