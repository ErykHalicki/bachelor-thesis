"""OCBench block tasks (MJWarp) as goal-reaching environments, from state or from camera frames.

A snapshot is the simulator state, qpos then qvel. A goal is any snapshot, and it is reached
when every cube is within `tolerance` of the goal's cube (the env's own 4 cm). The env's
fixed task targets and its `terminated` flags are ignored (MJWarp worlds never reset themselves); a world whose cube
leaves the workspace or whose physics fails reports unhealthy, and the caller resets it.

`observation: state` records the state observation after every control step. `observation:
pixels` renders `cameras` once per chunk (`obs_stride` = chunk) from the same state env,
plus the robot's own joints (qpos/qvel 0..13) as proprioception; the cubes reach the model
only through the frames.
"""

import numpy as np
import torch

ARM_STATE_DIM = 19
CUBE_FEATURES = 9
FEATURE_POS_SCALE = 10.0
ROBOT_JOINTS = 14
STATE_COLUMN = "observation.state"
IMAGE_PREFIX = "observation.images"
# simulator state columns, read off the env's info dict like the collector records them
INFO_COLUMNS = ("qpos", "qvel")


def observation_to_frames(observation, cameras, info=None, pixels=None):
    """A batched env observation -> one dataset-keyed frame per world.

    A state env yields `(N, obs_dim)` floats; a visual env `(N, cameras, H, W, 3)` uint8,
    each camera served as its own column the way the dataset backend serves them. `info`
    adds the `qpos`/`qvel` columns, and `pixels` -- frames rendered from a state env --
    the camera columns.
    """
    observation = np.asarray(observation)
    if observation.dtype != np.uint8:
        frames = [{STATE_COLUMN: row.astype(np.float32)} for row in observation]
    else:
        if observation.ndim == 4:
            observation = observation[:, None]
        frames = [
            {f"{IMAGE_PREFIX}.{name}": np.ascontiguousarray(world[i])
             for i, name in enumerate(cameras)}
            for world in observation
        ]
    for col in INFO_COLUMNS:
        if info is not None and col in info:
            for frame, row in zip(frames, np.asarray(info[col])):
                frame[col] = row.astype(np.float32)
    if pixels is not None:
        for frame, world in zip(frames, pixels):
            frame.update({f"{IMAGE_PREFIX}.{name}": world[i] for i, name in enumerate(cameras)})
    return frames


def make_ocbench(env_name, num_envs, **kwargs):
    """The raw batched OCBench env (`num_envs` MJWarp worlds), as the rollout evals drive it."""
    import ocbench

    return ocbench.make(env_name, nworld=num_envs, **kwargs)


def set_world_states(env, qpos, qvel):
    """Overwrite every world's state and recompute its kinematics, then return the fresh
    (observation, info) a reset would have."""
    raw = env.unwrapped
    wp = raw._wp
    raw._wp.copy(raw._data.qpos, wp.array(np.ascontiguousarray(qpos, dtype=np.float32), dtype=wp.float32))
    raw._wp.copy(raw._data.qvel, wp.array(np.ascontiguousarray(qvel, dtype=np.float32), dtype=wp.float32))
    raw._mjw.forward(raw._model, raw._data)
    return raw._finish_reset()


def provided_keys(observation, cameras):
    """The state observation is the simulator's (cube poses included); the pixel one is
    rendered frames plus the robot's own joints, which a real arm would also report."""
    sim = {"privileged.state", "privileged.set_state", "privileged.success"}
    if observation == "state":
        return frozenset(sim)
    return frozenset(sim | {"observation.state"} | {f"observation.images.{c}" for c in cameras})


class OCBenchEnv:
    action_dim = 7
    action_scale = 1.0
    action_clip = 1.0

    def __init__(self, env_name, num_envs, chunk=5, observation="state", cameras=("front",), image_size=224,
                 tolerance=0.04, device="cuda", seed=0):
        import ocbench

        family, _, kwargs, _ = ocbench.parse_env_spec(env_name)
        if family != "block":
            raise ValueError(f"goal specs exist for OCBench block tasks only, not '{family}'")
        assert observation in ("state", "pixels"), observation
        self.env_name, self.num_envs, self.chunk, self.observation = env_name, num_envs, chunk, observation
        self.cameras, self.image_size, self.tolerance = tuple(cameras), int(image_size), float(tolerance)
        self.device = torch.device(device)
        self.obs_stride = chunk if observation == "pixels" else 1
        self.env = self._make(num_envs)
        self.ob, self.info = self.env.reset(seed=seed)
        cpu = self.env.cpu_env
        self.control_hz = 1.0 / float(cpu.control_timestep())
        self.nq, self.nv = int(cpu.model.nq), int(cpu.model.nv)
        self.num_cubes = int(cpu._num_cubes)
        self.cube_qpos = [int(a) for a in self.env._object_qpos_addrs]
        self.state_dim = self.ob.shape[1]
        self.feature_dim = self.state_dim
        self.goal_dims = [ARM_STATE_DIM + CUBE_FEATURES * i + k for i in range(self.num_cubes) for k in range(3)]
        self._samplers = {}
        self._seed = int(seed)

    @property
    def provides(self):
        return provided_keys(self.observation, self.cameras)

    def _make(self, n):
        kwargs = {}
        if self.observation == "pixels":
            kwargs.update(width=self.image_size, height=self.image_size, pixel_cameras=self.cameras,
                          visualize_info=False)
        return make_ocbench(self.env_name, n, **kwargs)

    def _t(self, x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

    def _sampler(self, n):
        """A separate n-world env that draws and renders snapshots without touching the practising worlds."""
        if n not in self._samplers:
            env = self._make(n)
            env.reset(seed=self._seed + 1)
            self._samplers[n] = env
        return self._samplers[n]

    @staticmethod
    def _set(env, snaps, nq):
        snaps = snaps.detach().cpu().numpy()
        return set_world_states(env, snaps[:, :nq], snaps[:, nq:])

    def _snap(self, info):
        return torch.cat([self._t(info["qpos"]), self._t(info["qvel"])], 1)

    def random_states(self, n, rng):
        env = self._sampler(n)
        _, info = env.reset(seeds=rng.integers(0, 2 ** 32 - 1, n, dtype=np.uint32))
        return self._snap(info)

    def set_states(self, snaps):
        self.ob, self.info = self._set(self.env, snaps, self.nq)

    def reset_worlds(self, mask, rng):
        ids = np.flatnonzero(mask.detach().cpu().numpy())
        if len(ids):
            self.env.reset_worlds(ids, seeds=rng.integers(0, 2 ** 32 - 1, len(ids), dtype=np.uint32))
            self.ob, self.info = self.env.compute_state_observation(), self.env.get_info()

    def snapshot(self):
        return self._snap(self.info)

    def proprio(self, snaps):
        return torch.cat([snaps[..., :ROBOT_JOINTS], snaps[..., self.nq: self.nq + ROBOT_JOINTS]], -1)

    def _observe(self, env, ob, info):
        if self.observation == "state":
            return {"state": self._t(ob)}
        snaps = self._snap(info)
        return {"pixels": self._t(env.get_pixel_observation(), torch.uint8), "proprio": self.proprio(snaps)}

    def observe(self):
        return self._observe(self.env, self.ob, self.info)

    def observe_states(self, snaps):
        env = self._sampler(len(snaps))
        ob, info = self._set(env, snaps, self.nq)
        return self._observe(env, ob, info)

    def step(self, actions):
        """Actions (B, chunk, 7) in [-1, 1] -> the observations recorded during the chunk and their
        snapshots ("snap"), each with a time axis of chunk // obs_stride, and healthy (B,)."""
        actions = actions.detach().cpu().numpy()
        healthy = np.ones(self.num_envs, bool)
        states, snaps = [], []
        for t in range(self.chunk):
            self.ob, _, _, _, self.info = self.env.step(actions[:, t])
            healthy &= np.asarray(self.info["healthy"], bool)
            states.append(self.ob)
            snaps.append(self.snapshot())
        if self.observation == "state":
            obs = {"state": self._t(np.stack(states, 1)), "snap": torch.stack(snaps, 1)}
        else:
            obs = {**{k: v[:, None] for k, v in self.observe().items()}, "snap": snaps[-1][:, None]}
        return obs, self._t(healthy, torch.bool)

    def cubes(self, snaps):
        return torch.stack([snaps[:, a: a + 3] for a in self.cube_qpos], 1)

    def success(self, snaps, goal_snaps):
        return ((self.cubes(snaps) - self.cubes(goal_snaps)).norm(dim=-1) <= self.tolerance).all(1)

    def features(self, obs):
        return obs["state"].float()

    def feature_success(self, z, g):
        """Success on state features: cube positions are scaled by 10, so the tolerance is too."""
        d = (z[:, self.goal_dims] - g).reshape(len(z), self.num_cubes, 3).norm(dim=-1)
        return (d <= self.tolerance * FEATURE_POS_SCALE).all(1)
