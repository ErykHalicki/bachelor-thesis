"""The mixture backend (datasets/mixture) on synthetic LeRobot v3.0 datasets: resampling to
the step clock, clips and their held-out split, per-embodiment scales, camera stacks and
masks, and goal-conditioned rows."""

import json
import math
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf

from thesis.datasets import build_dataset
from thesis.datasets.mixture.clips import MixtureSource, state_delta
from thesis.datasets.mixture.clock import resample
from thesis.datasets.mixture.embodiment import load_embodiment
from thesis.datasets.mixture.manifest import build_manifest
from thesis.datasets.samples import OTHER
from thesis.utils.checkpoint import load_checkpoint, save_checkpoint
from thesis.utils.normalize import Normalizer

SIZE = 24


@pytest.mark.parametrize("n,K", [(1, 4), (3, 2), (5, 3), (2, 7)])
def test_delta_resampling_preserves_total_motion(n, K):
    chunk = np.random.default_rng(n * 10 + K).normal(size=(n, 3))
    out = resample(chunk, ["delta"] * 3, K)
    assert out.shape == (K, 3)
    np.testing.assert_allclose(out.sum(0), chunk.sum(0), atol=1e-9)


def test_absolute_resampling_matches_source_at_native_times():
    chunk = np.random.default_rng(1).normal(size=(3, 2))
    out = resample(chunk, ["absolute"] * 2, 6)
    np.testing.assert_allclose(out[::2], chunk)
    np.testing.assert_allclose(out[1], (chunk[0] + chunk[1]) / 2)


def test_discrete_resampling_holds_values():
    chunk = np.array([[0.0], [1.0]])
    assert resample(chunk, ["discrete"], 4)[:, 0].tolist() == [0, 0, 1, 1]
    assert resample(chunk, ["discrete"], 1)[:, 0].tolist() == [0]


def write_dataset(root, fps, lengths, state, cameras):
    """A LeRobot v3.0 dataset with a given (total, S) state array and constant-color video
    whose brightness encodes the global frame index."""
    total = sum(lengths)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    rows = np.arange(total)
    pq.write_table(pa.table({
        # commands: the global row index and its parity, so a chunk names its own rows
        "action": pa.array(np.stack([rows, rows % 2], 1).astype(np.float32).tolist(),
                           pa.list_(pa.float32())),
        "observation.state": pa.array(state.astype(np.float32).tolist(), pa.list_(pa.float32())),
        "index": rows,
    }), root / "data" / "chunk-000" / "file-000.parquet")
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    episodes = {"episode_index": np.arange(len(lengths)), "length": np.array(lengths),
                "dataset_from_index": starts, "dataset_to_index": starts + np.array(lengths)}
    features = {"action": {"dtype": "float32", "shape": [2]},
                "observation.state": {"dtype": "float32", "shape": [state.shape[1]]}}
    for cam in cameras:
        key = f"observation.images.{cam}"
        features[key] = {"dtype": "video", "shape": [SIZE, SIZE, 3]}
        episodes[f"videos/{key}/chunk_index"] = np.zeros(len(lengths), np.int64)
        episodes[f"videos/{key}/file_index"] = np.zeros(len(lengths), np.int64)
        episodes[f"videos/{key}/from_timestamp"] = starts / fps
        episodes[f"videos/{key}/to_timestamp"] = (starts + np.array(lengths)) / fps
        path = root / "videos" / key / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True)
        frames = np.stack([np.full((SIZE, SIZE, 3), 20 + (7 * i) % 210, np.uint8)
                           for i in range(total)])
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{SIZE}x{SIZE}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-g", "2",
             "-bf", "0", "-crf", "10", "-pix_fmt", "yuv420p", str(path)],
            input=frames.tobytes(), check=True)
    pq.write_table(pa.table(episodes), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": fps, "total_frames": total,
        "total_episodes": len(lengths), "features": features,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}))


@pytest.fixture(scope="module")
def mixture(tmp_path_factory):
    pytest.importorskip("torchcodec")
    root = tmp_path_factory.mktemp("mixture")
    lengths = [60, 80, 12, 70]
    t = np.arange(sum(lengths)) / 10.0
    pose = np.stack([t, 2 * t, 0 * t, 0.3 * t, 0 * t, 0 * t, np.sin(t)], 1)  # xyz, euler, grip
    write_dataset(root / "data" / "arm", 10, lengths, pose, ["front", "wrist"])
    joints = np.stack([t * (d + 1) for d in range(4)], 1)
    write_dataset(root / "data" / "slow", 5, [40, 50], joints[:90], ["front"])
    emb = root / "embodiments"
    emb.mkdir()
    (emb / "arm.yaml").write_text(
        "name: arm\nsource: arm\naction:\n  - {from: action}\n"
        "cameras:\n  - {name: front, from: observation.images.front, role: exterior}\n"
        "  - {name: wrist, from: observation.images.wrist, role: wrist, view: wrist}\n"
        "proprio:\n  from: observation.state\n  position: [0, 1, 2]\n  rotation: [3, 4, 5]\n"
        "  gripper: [6]\n")
    (emb / "slow.yaml").write_text(
        "name: slow\nsource: slow\naction:\n  - {from: action}\n"
        "cameras:\n  - {name: front, from: observation.images.front, role: exterior, view: front}\n"
        "proprio:\n  from: observation.state\n  other: [0, 1, 2, 3]\n")
    for name in ("arm", "slow"):
        build_manifest(root / "data", load_embodiment(emb / f"{name}.yaml"), val_fraction=0.25)
    return root, emb


def source_cfg(root, emb, **kw):
    return OmegaConf.create({
        "backend": "mixture", "data_root": str(root / "data"), "embodiments_dir": str(emb),
        "members": ["arm", "slow"], "fps": 5, "pad_size": 16,
        "view_groups": {1: 0.5, 2: 0.5}, "image_size": [12, 16], "seed": 0,
        "val_windows_per_member": 4, "epoch_size": 50,
        "conditioning": {"frames": {"from": "observation.images", "index": "-6..0"},
                         "action": {"from": "action", "index": "-6..0"},
                         "state": {"from": "observation.state", "index": "-6..0"}},
        "predict": {"frames_next": {"from": "observation.images", "index": "-5..1"}},
        **kw})


def RNG():
    return np.random.default_rng(0)


def mixture_source(mixture, split="train", **kw):
    return MixtureSource(source_cfg(*mixture, **kw), split=split)


def test_clips_have_the_contract_shapes(mixture):
    src = build_dataset(source_cfg(*mixture), split="train")
    for i in range(20):
        item = src[i]
        assert item["observation.images"].shape == (8, 2, 3, 12, 16)
        assert item["action"].shape == (7, 16) and item["observation.state"].shape == (7, 16)
        n = int(item["step_valid"].sum())
        assert n >= 4
        assert torch.all(item["observation.images"][n:] == 0)
        if not item["view_valid"][1]:
            assert torch.all(item["observation.images"][:, 1] == 0)
        if int(item["embodiment_id"]) == 1:          # one camera: never two views
            assert not item["view_valid"][1]


def test_state_delta_composes_rotations(mixture):
    proprio = load_embodiment(mixture[1] / "arm.yaml").proprio
    s = np.array([[0, 0, 0, 3.1, 0, 0, 0.0], [1, 2, 3, -3.1, 0, 0, 0.5]], np.float32)
    a = state_delta(s, proprio)
    np.testing.assert_allclose(a[0, :3], [1, 2, 3])
    # 3.1 -> -3.1 about x is a 0.083 rad turn through pi, not -6.2
    np.testing.assert_allclose(a[0, 3], 2 * math.pi - 6.2, atol=1e-5)
    np.testing.assert_allclose(a[0, 6], 0.5)


def test_actions_and_frames_follow_the_stride(mixture):
    src = mixture_source(mixture, normalize_per_embodiment=False)
    arm = src.members[0]
    assert arm.stride == 2
    (frame_idx, _, _), _, _ = src._rows(arm, 1, 3, RNG())
    np.testing.assert_array_equal(frame_idx, 3 + 2 * np.arange(8))
    item = src._item(arm, 1, 3, [0, 1], RNG())
    row = int(arm.source.first_row[1])
    shown = item["observation.images"][:, 0].float().mean((1, 2, 3)).numpy()
    np.testing.assert_allclose(shown, 20 + (7 * (row + frame_idx)) % 210, atol=3)
    # x moves 0.1 per native frame, so 0.2 per step; the delta of step t ends at state t + 1
    np.testing.assert_allclose(item["action"][:, 0].numpy(), 0.2, atol=1e-5)
    np.testing.assert_allclose(item["observation.state"][1, 0] - item["observation.state"][0, 0],
                               item["action"][0, 0], atol=1e-5)
    assert item["view_id"].tolist() == [4, 2]
    assert item["camera_uid"].tolist() == [0, 1]


def test_held_out_clips_are_fixed_and_disjoint(mixture):
    val = mixture_source(mixture, split="val")
    train = mixture_source(mixture)
    assert len(val) == 8
    a, b = val[3], val[3]
    torch.testing.assert_close(a["observation.images"], b["observation.images"])
    for tm, vm in zip(train.members, val.members):
        assert not set(tm.episodes) & set(vm.episodes)


def test_fields_need_no_shared_origin_and_unknown_ones_are_refused(mixture):
    cfg = source_cfg(*mixture, normalize_per_embodiment=False)
    cfg.conditioning.action.index = "-5,-2,0"
    src = MixtureSource(cfg, split="train")
    item = src._item(src.members[0], 1, 3, [0], RNG())
    assert item["action"].shape == (3, 16) and item["step_valid"].shape == (8,)
    # rows -5, -2, 0 of a window starting at row -6: 2 frames a step apart from frame 3
    np.testing.assert_allclose(item["action"][:, 0].numpy(), 0.2, atol=1e-5)
    cfg.conditioning.action["from"] = "observation.depth"
    with pytest.raises(ValueError, match="serves no field"):
        MixtureSource(cfg, split="train")


def test_actions_and_states_are_normalized_per_embodiment(mixture):
    raw = mixture_source(mixture, normalize_per_embodiment=False)
    src = mixture_source(mixture)
    for m_raw, m in zip(raw.members, src.members):
        a = raw._item(m_raw, 1, 0, [0], RNG())
        b = src._item(m, 1, 0, [0], RNG())
        stats = src.stats["mixture"]["embodiments"][m.embodiment.name]
        n = int(b["step_valid"].sum())
        for field, key in (("action", "action"), ("observation.state", "state")):
            mid = torch.tensor(stats[key]["mid"])
            half = torch.tensor(stats[key]["half"])
            S = len(mid)
            want = ((a[field][:n, :S] - mid) / half).clamp(-5, 5)
            torch.testing.assert_close(b[field][:n, :S], want, atol=1e-5, rtol=1e-5)
            assert torch.all(b[field][:, S:] == 0)
    # arm: x moves 0.1 a frame, so every 2-frame delta is 0.2 -- no spread, only centred
    arm = src.stats["mixture"]["embodiments"]["arm"]
    assert arm["action"]["half"][0] == 1.0 and abs(arm["action"]["mid"][0] - 0.2) < 1e-5


def test_time_clock_shows_the_nearest_frame(mixture):
    stride = mixture_source(mixture, fps=4, normalize_per_embodiment=False)
    time = mixture_source(mixture, fps=4, clock="time", normalize_per_embodiment=False)
    assert stride.members[0].stride == 3                       # 10 fps at 4 Hz
    (frame_idx, _, _), _, _ = stride._rows(stride.members[0], 1, 0, RNG())
    np.testing.assert_array_equal(frame_idx, 3 * np.arange(8))
    (frame_idx, nexts, _), _, _ = time._rows(time.members[0], 1, 0, RNG())
    np.testing.assert_array_equal(frame_idx, np.round(np.arange(8) * 2.5))
    np.testing.assert_array_equal(nexts, np.round(np.arange(1, 9) * 2.5))


def test_commanded_actions_are_native_chunks(mixture):
    src = mixture_source(mixture, actions="commanded", normalize_per_embodiment=False)
    arm = src.members[0]
    assert arm.substeps == 2 and arm.action_width == 4         # K = 10 / 5, D = 2
    item = src._item(arm, 1, 3, [0], RNG())
    row = int(arm.source.first_row[1])
    frames = 3 + 2 * np.arange(7)
    a = item["action"][:, :4].view(7, 2, 2).numpy()
    np.testing.assert_allclose(a[:, 0, 0], row + frames)       # the shown frame's command
    np.testing.assert_allclose(a[:, 1, 0], row + frames + 1)   # and the one after it
    np.testing.assert_allclose(a[:, :, 1], (row + frames[:, None] + [0, 1]) % 2)
    assert torch.all(item["action"][:, 4:] == 0)

    timed = mixture_source(mixture, fps=4, clock="time", actions="commanded",
                           normalize_per_embodiment=False)
    arm = timed.members[0]
    assert arm.substeps == 2                                   # round(2.5)
    item = timed._item(arm, 1, 0, [0], RNG())
    row = int(arm.source.first_row[1])
    # step 0 spans frames 0..1 (2 commands, kept), step 1 frames 2..4 (3, resampled to 2)
    a = item["action"][:, :4].view(7, 2, 2).numpy()
    np.testing.assert_allclose(a[0, :, 0], [row, row + 1])
    np.testing.assert_allclose(a[1, :, 0], [row + 2, row + 3.5])


def test_camera_roles_choose_each_groups_pool(mixture):
    src = mixture_source(mixture, camera_roles={1: ["wrist"]})
    assert src.num_cameras == 3
    for i in range(30):
        item = src[i]
        if not item["view_valid"][1]:                          # one-view clip: arm's wrist
            assert int(item["embodiment_id"]) == 0 and item["view_id"].tolist()[0] == 2
            assert item["camera_uid"].tolist()[0] == 1
        if int(item["embodiment_id"]) == 1:
            assert item["camera_uid"].tolist()[0] == 2
    with pytest.raises(ValueError, match="no member has 2 cameras"):
        mixture_source(mixture, camera_roles={"default": ["exterior"]})


def test_mixture_scales_travel_with_the_checkpoint(mixture, tmp_path):
    src = build_dataset(source_cfg(*mixture), split="train")
    stats = src.stats
    model = torch.nn.Linear(2, 2)
    model.norm_stats = stats
    opt = torch.optim.AdamW(model.parameters())
    save_checkpoint(model, opt, tmp_path, 1)
    restored = torch.nn.Linear(2, 2)
    load_checkpoint(restored, torch.optim.AdamW(restored.parameters()), tmp_path / "model.pt")
    assert restored.norm_stats == stats
    assert Normalizer(restored.norm_stats).stats == {}          # not a batch key

    # handed back, the stored scales win over what the data on disk would give
    doctored = json.loads(json.dumps(stats))
    doctored["mixture"]["embodiments"]["arm"]["state"]["half"] = [
        2 * h for h in doctored["mixture"]["embodiments"]["arm"]["state"]["half"]]
    val = build_dataset(source_cfg(*mixture), split="val", norm_stats_override=doctored)
    fresh = build_dataset(source_cfg(*mixture), split="val")
    a = val._item(val.members[0], 1, 0, [0], RNG())
    b = fresh._item(fresh.members[0], 1, 0, [0], RNG())
    n = int(a["step_valid"].sum())
    torch.testing.assert_close(a["observation.state"][:n, :7] * 2, b["observation.state"][:n, :7],
                               atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="actions=proprio_delta"):
        build_dataset(source_cfg(*mixture, actions="commanded"), split="val",
                      norm_stats_override=stats)
    with pytest.raises(ValueError, match="no entry for members"):
        cfg = source_cfg(*mixture)
        build_dataset(cfg, split="val", norm_stats_override={"mixture": {
            **stats["mixture"], "embodiments": {"arm": stats["mixture"]["embodiments"]["arm"]}}})


def brightness(images):
    return images.float().mean(tuple(range(1, images.dim()))).numpy()


def shown(member, episode, frame):
    """The brightness write_dataset gives a member's episode frame."""
    return 20 + (7 * (int(member.source.first_row[episode]) + int(frame))) % 210


def goal_cfg(root, emb, **kw):
    return OmegaConf.create({
        "backend": "mixture", "data_root": str(root / "data"), "embodiments_dir": str(emb),
        "members": ["arm", "slow"], "fps": 5, "pad_size": None, "image_size": [12, 16],
        "random_resized_crop": None, "anchors": "every", "boundary": "clamp", "seed": 0,
        "val_windows_per_member": 4, "epoch_size": 50,
        "samples": {"goal": {"type": "hindsight", "current": 0.2, "future": 0.5, "random": 0.3},
                    "waypoint": {"type": "between", "start": 0, "end": "goal"}},
        "conditioning": {
            "state": {"from": "observation.images.front", "index": "0"},
            "proprio": {"from": "observation.state", "index": "0"},
            "goal": {"from": "observation.images.front", "index": "@goal"},
            "waypoint": {"from": "observation.images.front", "index": "@waypoint"}},
        **kw})


def test_hindsight_goals_and_waypoints_are_rows_of_the_step_clock(mixture):
    src = MixtureSource(goal_cfg(*mixture), split="train")
    assert set(src.fields) == {"observation.images.front", "observation.state"}
    assert all(m.action_width == 0 and m.commanded is None for m in src.members)
    assert "view_id" not in src.provided_modalities
    kinds = set()
    for i in range(60):
        rng = np.random.default_rng(i)
        member, episode, start, cams = src._draw(rng)
        item = src._item(member, episode, start, cams, rng)
        img = item["observation.images.front"]
        assert img.shape == (3, 3, 12, 16)                      # row 0, @goal, @waypoint
        assert item["observation.state"].shape == (1, 7)        # padded to the widest member
        assert item["step_valid"].tolist() == [True]
        length = int(member.source.lengths[episode])
        assert 0 <= start < length                              # every frame is an anchor
        b = brightness(img)
        np.testing.assert_allclose(b[0], shown(member, episode, start), atol=3)
        g, w = int(item["sample.goal"]), int(item["sample.waypoint"])
        if g == OTHER:
            kinds.add("other")
            assert w == 0
            continue
        kinds.add("same")
        goal = start + int(member.reach(g))
        assert goal <= length - 1 and 0 <= w <= g
        np.testing.assert_allclose(b[1], shown(member, episode, goal), atol=3)
        np.testing.assert_allclose(b[2], shown(member, episode, start + int(member.reach(w))),
                                   atol=3)
    assert kinds == {"same", "other"}


def test_frames_along_a_held_out_episode_count_down_to_its_last_step(mixture):
    cfg = goal_cfg(*mixture, samples={"goal": {"type": "final"}}, conditioning={
        "state": {"from": "observation.images.front", "index": "0"},
        "goal": {"from": "observation.images.front", "index": "@goal"}})
    src = MixtureSource(cfg, split="val")
    keys, episode_of = src.episode_frames(2, 2)
    assert len(keys) == len(episode_of) and {m for m, _ in episode_of} == {0, 1}
    for m, episode in set(episode_of):
        member = src.members[m]
        assert episode in member.episodes
        last = member.last_step(int(member.source.lengths[episode]) - 1)
        steps = [k[2] for k, e in zip(keys, episode_of) if e == (m, episode)]
        assert steps == list(range(0, last + 1, 2)) and len(steps) >= 3
        for step in steps:
            item = src[(m, episode, step)]
            assert int(item["sample.goal"]) == last - step
            b = brightness(item["observation.images.front"])
            np.testing.assert_allclose(b[0], shown(member, episode, member.reach(step)), atol=3)
            np.testing.assert_allclose(b[1], shown(member, episode, member.reach(last)), atol=3)
    assert len(src.episode_frames(1, 2)[0]) < len(keys)
    batch = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(src, keys[:4]),
                                                  batch_size=4)))
    assert batch["sample.goal"].tolist() == [int(src[k]["sample.goal"]) for k in keys[:4]]


def test_frames_along_an_episode_keep_one_camera_draw(mixture):
    src = mixture_source(mixture, split="val")
    keys, episode_of = src.episode_frames(2, 3)
    for episode in set(episode_of):
        items = [src[k] for k, e in zip(keys, episode_of) if e == episode]
        assert len({tuple(i["camera_uid"].tolist()) for i in items}) == 1
        assert len({tuple(i["view_id"].tolist()) for i in items}) == 1
    again = src[keys[1]]
    assert all(torch.equal(v, again[k]) for k, v in src[keys[1]].items())


def test_clamped_rows_repeat_the_last_frame(mixture):
    cfg = goal_cfg(*mixture, samples=None)
    cfg.conditioning = {"later": {"from": "observation.images.front", "index": "0..2"}}
    src = MixtureSource(cfg, split="train")
    arm = src.members[0]
    item = src._item(arm, 1, 77, [], RNG())                     # 3 frames before the end
    assert item["step_valid"].tolist() == [True, True, False]
    np.testing.assert_allclose(brightness(item["observation.images.front"]),
                               [shown(arm, 1, 77), shown(arm, 1, 79), shown(arm, 1, 79)], atol=3)
    padded = MixtureSource(goal_cfg(*mixture, samples=None, boundary="pad",
                                    conditioning=cfg.conditioning), split="train")
    item = padded._item(padded.members[0], 1, 77, [], RNG())
    assert torch.all(item["observation.images.front"][2] == 0)


def test_a_camera_field_needs_that_camera_in_every_member(mixture):
    cfg = goal_cfg(*mixture)
    cfg.conditioning.state["from"] = "observation.images.wrist"
    with pytest.raises(ValueError, match=r"\['slow'\] have no camera"):
        MixtureSource(cfg, split="train")
    cfg.members = ["arm"]
    cfg.conditioning.goal["from"] = "observation.images.wrist"
    cfg.conditioning.waypoint["from"] = "observation.images.wrist"
    assert MixtureSource(cfg, split="train").cam_of["observation.images.wrist"] == [1]


def test_a_member_anywhere_on_disk_gets_its_manifest_built(mixture, tmp_path):
    root, emb = mixture
    t = np.arange(90) / 10.0
    write_dataset(tmp_path / "far", 10, [30, 30, 30],
                  np.stack([t, t, t, t, t, t, t], 1), ["top"])
    own = tmp_path / "emb"
    own.mkdir()
    (own / "far.yaml").write_text(
        f"name: far\nsource: {tmp_path / 'far'}\naction:\n  - {{from: action}}\n"
        "cameras:\n  - {name: top, from: observation.images.top, role: front}\n"
        "proprio:\n  from: observation.state\n  other: [0, 1, 2, 3, 4, 5, 6]\n")
    cfg = goal_cfg(root, emb, embodiments_dir=[str(own), str(emb)], members=["far", "arm"],
                   manifests="strict")
    for entry in cfg.conditioning.values():
        entry["from"] = entry["from"].replace("images.front", "images.cam")
    cfg.conditioning.proprio["from"] = "observation.state"
    with pytest.raises(FileNotFoundError, match="is missing"):
        MixtureSource(cfg, split="train")
    cfg.manifests = "build"
    with pytest.raises(ValueError, match=r"\['far', 'arm'\] have no camera"):
        MixtureSource(cfg, split="train")
    assert (tmp_path / "far" / "manifests" / "far.json").exists()
    (own / "far.yaml").write_text((own / "far.yaml").read_text().replace("role: front",
                                                                          "role: exterior"))
    for entry in cfg.conditioning.values():
        entry["from"] = entry["from"].replace("images.cam", "images.exterior")
    src = MixtureSource(cfg, split="train")                     # stale: rebuilt
    assert src.cam_of["observation.images.exterior"] == [0, 0]
    item = src[0]
    assert item["observation.images.exterior"].shape == (3, 3, 12, 16)


def test_all_cameras_fill_the_stack_under_their_masks(mixture):
    cfg = goal_cfg(*mixture, camera_draw="all", max_views=3,
                   view_masks={"view_valid": {"drop": 0.5},
                               "goal_view_valid": {"roles": ["exterior"]}})
    cfg.conditioning = {"scene": {"from": "observation.images", "index": "0"},
                        "goal": {"from": "observation.images", "index": "@goal"}}
    src = MixtureSource(cfg, split="train")
    assert {"view_valid", "goal_view_valid", "view_id"} <= src.provided_modalities
    orders = set()
    for i in range(40):
        rng = np.random.default_rng(i)
        member, episode, start, cams = src._draw(rng)
        item = src._item(member, episode, start, cams, rng, augment=True)
        n = len(member.cameras)
        assert sorted(cams) == list(range(n))                   # every camera, some order
        orders.add((member.emb_id, tuple(cams)))
        img = item["observation.images"]
        assert img.shape == (2, 3, 3, 12, 16)                  # anchor, @goal; 3 slots
        assert torch.all(img[:, n:] == 0)
        view = item["view_valid"]
        assert 1 <= int(view.sum()) <= n and not view[n:].any()
        roles = [member.cameras[c].role for c in cams]
        assert item["goal_view_valid"].tolist() == [r == "exterior" for r in roles] + [False] * (3 - n)
        assert item["view_id"][:n].tolist() == [member.cameras[c].view_id for c in cams]
    assert {(0, (0, 1)), (0, (1, 0))} <= orders
    held = MixtureSource(cfg, split="val")
    for i in range(len(held)):
        item = held[i]
        n = len(held.members[int(item["embodiment_id"])].cameras)
        assert int(item["view_valid"].sum()) == n               # no dropout when held out


def test_episode_reuse_draws_k_samples_from_each_episode(mixture):
    cfg = goal_cfg(*mixture, episode_reuse=4)
    src = MixtureSource(cfg, split="train")
    picks = []
    for i in range(12):
        src[i]
        member, episode, _ = src._reuse
        picks.append((member.emb_id, episode))
    for k in range(0, 12, 4):
        assert len(set(picks[k:k + 4])) == 1
    held = MixtureSource(goal_cfg(*mixture, episode_reuse=4), split="val")
    held[0]
    assert held._reuse is None                                  # held out: never reused
    with pytest.raises(ValueError, match="episode_reuse"):
        MixtureSource(goal_cfg(*mixture, episode_reuse=0), split="train")


def four_cameras():
    from types import SimpleNamespace

    from thesis.datasets.mixture.embodiment import Camera
    cams = [Camera("left", "a", "primary", "left"), Camera("right", "b", "exterior", "right"),
            Camera("top", "c", "exterior", "top"), Camera("wrist", "d", "wrist", "wrist")]
    return SimpleNamespace(cameras=cams, embodiment=SimpleNamespace(name="four"))


def kept_counts(spec, n=2000, always=None):
    member = four_cameras()
    m = MixtureSource._mask_spec("m", spec)
    rng = np.random.default_rng(0)
    counts = np.zeros(5, int)
    for _ in range(n):
        kept = MixtureSource._drop_views(member, [0, 1, 2, 3], [0, 1, 2, 3], m, rng)
        counts[len(kept)] += 1
        if always is not None:
            assert always in kept
    return counts / n


def test_camera_dropout_is_configurable():
    uniform = kept_counts({"count": "uniform"})
    assert uniform[0] == 0 and np.all(np.abs(uniform[1:] - 0.25) < 0.04)   # 1..4 equally
    bernoulli = kept_counts({"drop": 0.5})
    assert bernoulli[0] == 0 and bernoulli[4] < 0.1 and bernoulli[1] > 0.25
    bounded = kept_counts({"count": "uniform", "min": 2, "max": 3})
    assert bounded[[0, 1, 4]].sum() == 0 and abs(bounded[2] - 0.5) < 0.05
    kept_counts({"drop": 0.9, "always": ["primary"]}, always=0)  # the primary camera stays
    with pytest.raises(ValueError, match="unknown keys"):
        MixtureSource._mask_spec("m", {"p": 0.5})
    with pytest.raises(ValueError, match="min <= max"):
        MixtureSource._mask_spec("m", {"min": 3, "max": 2})


def test_held_out_masks_drop_only_when_asked(mixture):
    cfg = goal_cfg(*mixture, camera_draw="all", max_views=3, members=["arm"],
                   view_masks={"view_valid": {"count": "uniform", "max": 1},
                               "goal_view_valid": {"count": "uniform", "max": 1,
                                                   "held_out": True}})
    cfg.conditioning = {"scene": {"from": "observation.images", "index": "0"}}
    held = MixtureSource(cfg, split="val")
    for i in range(len(held)):
        item = held[i]
        assert int(item["view_valid"].sum()) == 2 and int(item["goal_view_valid"].sum()) == 1
