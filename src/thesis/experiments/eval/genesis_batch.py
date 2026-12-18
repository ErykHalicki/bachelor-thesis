"""Scripted episodes from many Genesis rooms at once (`backend: genesis_batch`), recorded as one
LeRobotDataset with the keys a `b601_genesis` rollout records.

`envs.b601_genesis_batch` steps and renders `n_envs` rooms together on the GPU; each room has
its own scripted expert (`actor: {type: scripted, name: ...}`, thesis.envs.scripted), and
each resets on its own when its episode ends, so the batch stays full. An episode ends when
its expert is done or at `max_episode_steps`, and keeps the simulator's verdict as the
rollout session does: `next.success` on its last frame (`next.done`), and `next.reward`, the
task's success check after every action (thesis.datasets.recording).

Frames are JPEG-encoded on the GPU as they are rendered and held until their episode ends;
the episode then goes to one of `writers` processes, each recording its own shard with the
rollout session's streaming video encoder. The shards are merged into the dataset at the end
and removed. Exactly `episodes` episodes are recorded: environments still running past the
count are not.

    python main.py run=b601_genesis_varied_batch
    python main.py run=b601_genesis_varied_batch eval.episodes=200 eval.n_envs=64
"""

import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

from .base import EvalResult


def _writer(shard, root, repo_id, fps, features, writer_kwargs, inbox):
    """One shard: decode each episode's frames and record it, until a None arrives."""
    import os

    import cv2
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    os.environ.setdefault("SVT_LOG", "1")
    cv2.setNumThreads(1)
    dataset = LeRobotDataset.create(f"{repo_id}_shard{shard}", fps, root=root, robot_type="b601_genesis",
                                    features=features, use_videos=True, **writer_kwargs)
    while (ep := inbox.get()) is not None:
        n = len(ep["action"])
        for t in range(n):
            frame = {"observation.state": ep["state"][t], "action": ep["action"][t], "task": ep["task"],
                     "next.reward": ep["reward"][t:t + 1], "next.done": np.array([False]), "next.success": np.array([False])}
            for cam, jpegs in ep["images"].items():
                frame[f"observation.images.{cam}"] = cv2.imdecode(np.frombuffer(jpegs[t], np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            dataset.add_frame(frame)
        dataset.writer.episode_buffer["next.done"][-1] = np.array([True])
        dataset.writer.episode_buffer["next.success"][-1] = np.array([bool(ep["success"])])
        dataset.save_episode()
    dataset.finalize()


def _experts(name, features, action_names, fps, spec, seeds, conn):
    """One scripted expert per environment of a slice: each message is that slice's state,
    cube poses, targets, which are live and which start a new episode; the reply is their
    actions and which have finished."""
    from thesis.envs.scripted import make_scripted

    actors = [make_scripted(name, features, action_names, fps, seed=s, **dict(spec)) for s in seeds]
    for a in actors:
        a.reset()
    acts = np.zeros((len(actors), len(action_names)))
    while (msg := conn.recv()) is not None:
        state, cube, target, live, restart = msg
        done, infos = np.zeros(len(actors), bool), {}
        for i, a in enumerate(actors):
            if restart[i]:
                a.reset()
            if live[i]:
                acts[i] = a.step({"observation.state": state[i], "privileged.cube_pose": cube[i],
                                  "privileged.place_target": target[i]})
                done[i] = a.done
                if done[i] and hasattr(a, "episode_info"):
                    infos[i] = a.episode_info()
        conn.send((acts, done, infos))


class GenesisBatchEval:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, model):
        import torch
        import torchvision
        from lerobot.utils.constants import HF_LEROBOT_HOME
        from lerobot.utils.feature_utils import hw_to_dataset_features
        from omegaconf import OmegaConf

        from thesis.datasets.recording import OUTCOME_FEATURES, REWARD_FEATURE
        from thesis.envs.b601_genesis_batch import B601GenesisBatch
        from thesis.envs.robots import decode_robot_config
        from thesis.envs.scripted import make_scripted
        from thesis.utils.spec import check_requirements

        from .lerobot import LeRobotEval

        cfg = self.cfg
        if model is not None:
            raise ValueError("backend genesis_batch runs scripted experts only (eval.actor.type: scripted)")
        # resolved from the eval config down: the actor's keys point into eval.robot
        resolved = OmegaConf.to_container(cfg, resolve=True)
        spec = dict(resolved["actor"])
        if spec.pop("type", None) != "scripted":
            raise ValueError("backend genesis_batch runs scripted experts only (eval.actor.type: scripted)")
        name = spec.pop("name")
        n_envs, episodes = int(cfg.n_envs), int(cfg.episodes)
        max_steps = int(cfg.get("max_episode_steps") or 10**9)
        seed = cfg.get("seed")
        robot_cfg = decode_robot_config(resolved["robot"])
        fps = int(robot_cfg.fps)
        sim = B601GenesisBatch(robot_cfg, n_envs, seed=seed)

        obs_features = hw_to_dataset_features(sim.observation_features, "observation")
        action_features = hw_to_dataset_features(sim.action_features, "action")
        features = obs_features | action_features | OUTCOME_FEATURES | REWARD_FEATURE
        action_names = list(sim.action_features)
        actor_features = obs_features | sim.privileged_features
        probe = make_scripted(name, actor_features, action_names, fps, **dict(spec))
        check_requirements(probe.requires, set(actor_features), actor=f"scripted expert {name!r}", env="the batched sim")
        cams = list(robot_cfg.all_views)
        task = str(cfg.get("record_task") or "")

        root = Path(cfg.get("record_root") or HF_LEROBOT_HOME / cfg.repo_id)
        if root.exists():
            raise FileExistsError(f"{root} exists: pick another eval.repo_id or move it aside")
        shards_dir = root.with_name(root.name + ".shards")
        shutil.rmtree(shards_dir, ignore_errors=True)
        # the rollout session's encoder settings, but a full encoder queue waits here: nothing is live
        writer_kwargs = LeRobotEval._writer_kwargs(self, robot_cfg) | {"image_writer_threads": 0, "encoder_drop_on_full": False}
        ctx = mp.get_context("spawn")
        n_writers = int(cfg.get("writers") or 3)
        inbox = ctx.Queue(maxsize=4 * n_writers)
        writers = [ctx.Process(target=_writer, args=(k, shards_dir / f"shard{k}", cfg.repo_id, fps, features,
                                                     writer_kwargs, inbox), daemon=True) for k in range(n_writers)]
        # the experts, in processes of their own: their IK runs while the GPU renders
        seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_envs)]
        slices = [np.arange(n_envs)[k::int(cfg.get("expert_workers") or 4)] for k in range(int(cfg.get("expert_workers") or 4))]
        pipes, experts = [], []
        for sl in slices:
            here, there = ctx.Pipe()
            experts.append(ctx.Process(target=_experts, args=(name, actor_features, action_names, fps, spec,
                                                               [seeds[i] for i in sl], there), daemon=True))
            pipes.append(here)
        for w in writers + experts:
            w.start()

        sim.connect()
        buffers = [self._empty(cams) for _ in range(n_envs)]
        started, recorded, successes, frames = n_envs, 0, 0, 0
        live = np.ones(n_envs, bool)
        restart = np.zeros(n_envs, bool)
        quality = int(cfg.get("record_jpeg_quality", 90))
        t0, last = time.time(), time.time()
        while live.any():
            state = sim.state()
            priv = sim.privileged()
            for sl, pipe in zip(slices, pipes):
                pipe.send((state[sl], priv["privileged.cube_pose"][sl], priv["privileged.place_target"][sl],
                           live[sl], restart[sl]))
            restart[:] = False
            jpegs = {}
            for cam, img in sim.render().items():
                # one copy off the GPU for every environment's frame
                encoded = torchvision.io.encode_jpeg(list(img.permute(0, 3, 1, 2)), quality=quality)
                flat = torch.cat(encoded).cpu().numpy()
                jpegs[cam] = np.split(flat, np.cumsum([e.numel() for e in encoded])[:-1])
            action = sim.goal.copy()
            done, infos = np.zeros(n_envs, bool), {}
            for sl, pipe in zip(slices, pipes):
                acts, ends, got = pipe.recv()
                action[sl[~ends & live[sl]]] = acts[~ends & live[sl]]
                done[sl] = ends
                infos |= {int(sl[i]): info for i, info in got.items()}
            ended = []
            for i in np.flatnonzero(live):
                buf = buffers[i]
                if done[i] or len(buf["action"]) >= max_steps:
                    ended.append(i)
                    action[i] = sim.goal[i]
                    continue
                buf["state"].append(state[i].astype(np.float32))
                buf["action"].append(action[i].astype(np.float32))
                for cam in cams:
                    buf["images"][cam].append(jpegs[cam][i].tobytes())
            sim.step(action)
            solved = sim.task_success()
            for i in np.flatnonzero(live):
                if i not in ended:
                    buffers[i]["reward"].append(np.float32(solved[i]))
            frames += int(live.sum()) - len(ended)
            for i in ended:
                buf = buffers[i]
                if buf["action"]:
                    # the verdict is the success check after the episode's last action
                    ok = bool(buf["reward"][-1])
                    self._send(inbox, writers, {"state": np.stack(buf["state"]), "action": np.stack(buf["action"]),
                                                "reward": np.asarray(buf["reward"], np.float32), "success": ok,
                                                "task": task, "images": buf["images"]})
                    # the run log's line per episode: what the expert meant to do and what happened
                    info = infos.get(i, {"mode": "timeout"})
                    print(f"[episode] {recorded} env={i} {sim.scene_of(i)['hdri']}/{sim.scene_of(i)['table']} "
                          f"frames={len(buf['action'])} success={ok} mode={info.get('mode')} "
                          f"mistakes={info.get('mistakes')} failure={info.get('failure')}@{info.get('fail_at')} "
                          f"events={[e['event'] for e in info.get('events', [])]}", flush=True)
                    recorded += 1
                    successes += ok
                buffers[i] = self._empty(cams)
                if started < episodes:
                    started += 1
                    restart[i] = True
                else:
                    live[i] = False
            if ended:
                sim.reset(np.array([i for i in ended if live[i]], dtype=int))
            if time.time() - last > 30:
                last = time.time()
                rate = frames / (last - t0)
                print(f"[genesis_batch] {recorded}/{episodes} episodes, {successes} solved, "
                      f"{rate:.0f} frames/s ({rate / fps:.0f}x real time)", flush=True)
        for pipe in pipes:
            pipe.send(None)
        for _ in writers:
            self._send(inbox, writers, None)
        for w in writers:
            w.join()
        if any(w.exitcode for w in writers):
            raise RuntimeError(f"a shard writer failed (exit codes {[w.exitcode for w in writers]}): see its traceback above")
        sim.disconnect()
        wall = time.time() - t0
        print(f"[genesis_batch] recorded {recorded} episodes ({frames} frames) in {wall:.0f} s; merging shards", flush=True)
        self._merge(cfg.repo_id, root, shards_dir, n_writers)
        return EvalResult(metrics={"episodes": recorded, "success_rate": successes / max(recorded, 1),
                                   "frames": frames, "wall_s": wall, "x_realtime": frames / fps / wall})

    @staticmethod
    def _send(inbox, writers, item):
        """Queue `item` for the writers, failing instead of waiting forever if one has died."""
        import queue

        while True:
            try:
                inbox.put(item, timeout=5)
                return
            except queue.Full:
                dead = [w.exitcode for w in writers if not w.is_alive()]
                if dead:
                    raise RuntimeError(f"a shard writer died (exit codes {dead}): see its traceback above") from None

    @staticmethod
    def _empty(cams):
        return {"state": [], "action": [], "reward": [], "images": {cam: [] for cam in cams}}

    @staticmethod
    def _merge(repo_id, root, shards_dir, n):
        from lerobot.datasets.aggregate import aggregate_datasets

        roots = [shards_dir / f"shard{k}" for k in range(n) if (shards_dir / f"shard{k}" / "meta/info.json").exists()]
        aggregate_datasets([f"{repo_id}_shard{k}" for k in range(len(roots))], repo_id, roots=roots, aggr_root=root)
        shutil.rmtree(shards_dir)
