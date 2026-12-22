import numpy as np
import pytest
from omegaconf import OmegaConf

pytest.importorskip("lerobot")

from thesis.datasets import build_dataset  # noqa: E402

JOINTS = ["shoulder_pan", "elbow_flex", "gripper"]
STATE_NAMES = [f"{j}.{s}" for s in ("pos", "torq", "vel") for j in JOINTS]
ACTION_NAMES = [f"{j}.pos" for j in JOINTS]


def _create(root, repo_id, features, frames, make_frame):
    from lerobot.datasets import LeRobotDataset

    features["action"] = {"dtype": "float32", "shape": (len(ACTION_NAMES),),
                          "names": list(ACTION_NAMES)}
    ds = LeRobotDataset.create(repo_id, fps=10, features=features, root=root)
    for episode in range(2):
        for frame in range(frames):
            ds.add_frame({**make_frame(episode, frame), "task": "fake"})
        ds.save_episode()
    ds.finalize()
    return root


@pytest.fixture
def dataset_root(tmp_path):
    """Video-free dataset with named state dimensions; frame f of episode e holds
    state[d] = 100*e + f + d/100."""
    def make_frame(episode, frame):
        values = 100 * episode + frame + np.arange(len(STATE_NAMES)) / 100
        return {"observation.state": values.astype(np.float32),
                "action": -values[:len(ACTION_NAMES)].astype(np.float32)}

    features = {
        "observation.state": {"dtype": "float32", "shape": (len(STATE_NAMES),),
                              "names": STATE_NAMES},
    }
    return _create(tmp_path / "fake_arm", "test/fake_arm", features, 8, make_frame)


@pytest.fixture
def image_dataset_root(tmp_path):
    """PNG-backed camera column (no video decoder); every pixel of frame f of episode e
    is 10*e + f."""
    def make_frame(episode, frame):
        return {"observation.image": np.full((8, 10, 3), 10 * episode + frame, dtype=np.uint8),
                "action": np.zeros(len(ACTION_NAMES), dtype=np.float32)}

    features = {
        "observation.image": {"dtype": "image", "shape": (8, 10, 3),
                              "names": ["height", "width", "channels"]},
    }
    return _create(tmp_path / "fake_cam", "test/fake_cam", features, 6, make_frame)


def _cfg(dataset_root, **overrides):
    cfg = {
        "backend": "lerobot",
        "repo_id": "test/fake_arm",
        "root": str(dataset_root),
        "conditioning": {"observation.state": {"index": "-1..0"}},
        "predict": {"action": {"index": "0..1"}},
    }
    return OmegaConf.create({**cfg, **overrides})


def _cam_cfg(root, index="0", **over):
    return OmegaConf.create({
        "backend": "lerobot", "repo_id": "test/fake_cam", "root": str(root),
        "conditioning": {"observation.image": {"index": index}},
        "predict": {"action": {"index": "0..1"}}, **over,
    })


def _pixels(frames):
    return [round(float(f.flatten()[0]) * 255) for f in frames]


def test_unsliced_columns_keep_every_dimension(dataset_root):
    batch = build_dataset(_cfg(dataset_root))[0]
    assert batch["observation.state"].shape == (2, len(STATE_NAMES))
    assert batch["action"].shape == (2, len(ACTION_NAMES))


def test_slice_keeps_named_dimensions_in_pattern_order(dataset_root):
    dataset = build_dataset(
        _cfg(dataset_root, slices={"observation.state": "gripper.vel, *.pos"})
    )
    full = build_dataset(_cfg(dataset_root))[3]["observation.state"]
    sliced = dataset[3]["observation.state"]
    assert sliced.shape == (2, 4)
    assert (sliced == full[:, [8, 0, 1, 2]]).all()


def test_overlapping_patterns_are_deduplicated(dataset_root):
    sliced = build_dataset(_cfg(dataset_root, slices={"action": ["*.pos", "gripper.pos"]}))[0]
    assert sliced["action"].shape == (2, len(ACTION_NAMES))


def test_one_column_splits_into_sliced_fields_with_their_own_windows(dataset_root):
    fields = {"state_pos": ("-1..0", "*.pos"), "state_vel": ("-1..0", "*.vel"),
              "state_torq": ("0", "*.torq")}
    dataset = build_dataset(
        _cfg(
            dataset_root,
            conditioning={f: {"index": index} for f, (index, _) in fields.items()},
            columns={f: "observation.state" for f in fields},
            slices={f: pattern for f, (_, pattern) in fields.items()},
        )
    )
    batch = dataset[3]
    full = build_dataset(_cfg(dataset_root))[3]["observation.state"]
    assert (batch["state_pos"] == full[:, 0:3]).all()
    assert (batch["state_vel"] == full[:, 6:9]).all()
    assert batch["state_torq"].shape == (1, 3)
    assert (batch["state_torq"] == full[1:, 3:6]).all()


@pytest.mark.parametrize(
    ("slices", "message"),
    [
        ({"observation.state": "*.effort"}, "matches no dimension"),
        ({"observation.state": "gripper.pos, nope"}, "matches no dimension"),
        ({"observation.velocity": "*.vel"}, "no spec entry reads"),
    ],
)
def test_bad_slice_fails_at_build_time(dataset_root, slices, message):
    with pytest.raises(ValueError, match=message):
        build_dataset(_cfg(dataset_root, slices=slices))


def _episode_final_state(offset):
    return np.array([offset + 7 + d / 100 for d in range(len(STATE_NAMES))], dtype=np.float32)


def test_a_final_sample_appends_the_episode_final_frame(dataset_root):
    dataset = build_dataset(
        _cfg(dataset_root, conditioning={"observation.state": {"index": "-1..0, @goal"}},
             samples={"goal": {"type": "final"}})
    )
    batch = dataset[1]
    assert batch["observation.state"].shape == (3, len(STATE_NAMES))
    assert (batch["observation.state"][:2] == build_dataset(_cfg(dataset_root))[1][
        "observation.state"
    ]).all()
    assert np.allclose(batch["observation.state"][2].numpy(), _episode_final_state(0))
    assert np.allclose(dataset[7]["observation.state"][2].numpy(), _episode_final_state(100))
    assert int(batch["sample.goal"]) == 6


def test_frames_along_an_episode_count_down_to_its_final_frame(dataset_root):
    dataset = build_dataset(
        _cfg(dataset_root, conditioning={"observation.state": {"index": "0, @goal"}},
             samples={"goal": {"type": "final"}})
    )
    keys, episode_of = dataset.episode_frames(1, 3)
    assert episode_of == [0, 0, 0]
    assert [int(dataset[k]["sample.goal"]) for k in keys] == [7, 4, 1]
    assert np.allclose(dataset[keys[1]]["observation.state"][0].numpy()[0], 3.0)
    keys, episode_of = dataset.episode_frames(5, 3)
    assert episode_of == [0, 0, 0, 1, 1, 1]
    assert [int(dataset[k]["sample.goal"]) for k in keys] == [7, 4, 1, 7, 4, 1]


def test_hindsight_goals_are_later_rows_of_the_same_episode(dataset_root):
    dataset = build_dataset(
        _cfg(dataset_root, conditioning={"observation.state": {"index": "0, @goal"}},
             samples={"goal": {"type": "hindsight", "future": 1.0}})
    )
    for i in range(len(dataset)):
        for _ in range(5):
            b = dataset[i]
            now, goal = b["observation.state"][:, 0].numpy()
            off = int(b["sample.goal"])
            assert goal - now == pytest.approx(off)
            assert int(goal) // 100 == int(now) // 100 and int(goal) % 100 <= 7
            assert off >= 1 or int(now) % 100 == 7


def test_random_goals_come_from_any_episode(dataset_root):
    dataset = build_dataset(
        _cfg(dataset_root, conditioning={"observation.state": {"index": "0, @goal"}},
             samples={"goal": {"type": "hindsight", "random": 1.0}})
    )
    goals = {int(dataset[0]["observation.state"][1, 0]) // 100 for _ in range(200)}
    assert goals == {0, 1}
    assert int(dataset[0]["sample.goal"]) == -1


def test_an_undefined_sampled_row_is_refused(dataset_root):
    with pytest.raises(ValueError, match="goal"):
        build_dataset(_cfg(dataset_root, conditioning={"observation.state": {"index": "0, @goal"}}))


def test_a_sampled_only_field_is_a_single_goal_row(dataset_root):
    dataset = build_dataset(
        _cfg(
            dataset_root,
            conditioning={
                "observation.state": {"index": "-1..0"},
                "goal_state": {"index": "@goal"},
            },
            samples={"goal": {"type": "final"}},
            columns={"goal_state": "observation.state"},
            slices={"goal_state": "*.pos"},
        )
    )
    batch = dataset[0]
    assert batch["observation.state"].shape == (2, len(STATE_NAMES))
    assert batch["goal_state"].shape == (1, 3)
    assert np.allclose(batch["goal_state"][0].numpy(), _episode_final_state(0)[0:3])


def test_goal_frame_joins_a_resized_visual_window(image_dataset_root):
    cfg = _cam_cfg(image_dataset_root, "-1..0, @goal", image_size=[4, 5], allow_resize=True,
                   samples={"goal": {"type": "final"}})
    frames = build_dataset(cfg)[1]["observation.image"]
    assert frames.shape == (3, 3, 4, 5)
    assert _pixels(frames) == [0, 1, 5]


def test_episode_start_pads_by_repeating_the_first_frame(image_dataset_root):
    # a rollout has no history on its first ticks and repeats the frame it opened
    # on, so the opening decision points are kept and padded the same way
    dataset = build_dataset(_cam_cfg(image_dataset_root, "-2..0"))
    assert len(dataset) == 10

    def frames(idx):
        return _pixels(dataset[idx]["observation.image"])

    assert frames(0) == [0, 0, 0]
    assert frames(1) == [0, 0, 1]
    assert frames(2) == [0, 1, 2]
    # the pad clamps within the sample's own episode, never across the boundary
    assert frames(5) == [10, 10, 10]


def test_window_running_past_the_episode_end_is_still_dropped(image_dataset_root):
    predict = {"action": {"index": "0..2"}}
    assert len(build_dataset(_cam_cfg(image_dataset_root, predict=predict))) == 8
    cfg = _cam_cfg(image_dataset_root, predict=predict, drop_boundary=False)
    assert len(build_dataset(cfg)) == 12


def test_raw_index_selects_the_rows_an_index_step_is_built_from(image_dataset_root):
    # 2 index steps built from 4 raw frames each: the backend loads raw_index, not index
    dataset = build_dataset(_cam_cfg(
        image_dataset_root,
        conditioning={"observation.image": {"index": "-1, 0", "raw_index": "-3..0"}},
    ))
    assert len(dataset) == 10
    frames = dataset[3]["observation.image"]
    assert frames.shape == (4, 3, 8, 10)
    assert _pixels(frames) == [0, 1, 2, 3]


def test_augment_wraps_a_real_backend_without_changing_the_batch_contract(image_dataset_root):
    # sample 1, not 0: episode 0 opens on an all-black frame, which crops and brightness
    # scales back to itself, so augmenting it is not visible in the batch
    plain = build_dataset(_cam_cfg(image_dataset_root, "-1..0"))[1]
    augmented = build_dataset(_cam_cfg(image_dataset_root, "-1..0", augment={
        "seed": 0,
        "streams": {
            "observation.*": {"random_crop": {"scale": 0.5},
                              "color_jitter": {"brightness": 0.5}},
            "action": {"gaussian_noise": {"std": 0.1}},
        },
    }))[1]

    assert set(augmented) == set(plain)
    for field in plain:
        if isinstance(plain[field], str):
            assert augmented[field] == plain[field]
            continue
        assert augmented[field].shape == plain[field].shape
        assert augmented[field].dtype == plain[field].dtype
        assert not np.array_equal(augmented[field].numpy(), plain[field].numpy())


def test_sampled_rows_do_not_restrict_decision_points(dataset_root):
    without = build_dataset(_cfg(dataset_root, predict={"action": {"index": "0"}}))
    with_last = build_dataset(
        _cfg(
            dataset_root,
            predict={"action": {"index": "0"}},
            conditioning={"observation.state": {"index": "-1..0, @goal"}},
            samples={"goal": {"type": "final"}},
        )
    )
    assert len(with_last) == len(without)


def test_stats_come_from_the_data_not_the_shipped_file(dataset_root):
    """meta/stats.json quantiles are per-episode averages, much narrower than the global
    quantile."""
    dataset = build_dataset(
        _cfg(
            dataset_root,
            slices={"observation.state": "*.torq"},
            normalize={"keys": ["action", "observation.state"], "method": "percentile",
                       "percentiles": [1, 99]},
        )
    )
    action = dataset.stats["action"]
    assert set(action) >= {"mean", "std", "min", "max", "q_lo", "q_hi"}
    # action[d] = -(100*e + f + d/100) over e in {0,1}, f in 0..7 -> dim 0 spans [-107, 0]
    assert action["min"][0] == -107.0 and action["max"][0] == 0.0
    assert len(dataset.stats["observation.state"]["q_lo"]) == 3
    assert len(dataset.stats["observation.state"]["min"]) == 3
    assert dataset[0]["observation.state"].shape == (2, 3)


def test_stats_columns_avoid_the_item_path(dataset_root, monkeypatch):
    """`__getitem__` decodes every video key in `delta_timestamps`. [5, 95] is a pair
    meta/stats.json does not ship."""
    from thesis.datasets.lerobot import LeRobotSource

    def boom(self, idx):
        raise AssertionError("stats pass built a window instead of reading columns")

    monkeypatch.setattr(LeRobotSource, "__getitem__", boom)
    dataset = build_dataset(
        _cfg(
            dataset_root,
            normalize={"keys": ["action"], "method": "percentile", "percentiles": [5, 95]},
        )
    )
    assert len(dataset.stats["action"]["q_lo"]) == len(ACTION_NAMES)


def test_a_dataset_stored_at_another_resolution_is_refused(image_dataset_root):
    with pytest.raises(ValueError, match="Re-encode the dataset to 4x5"):
        build_dataset(_cam_cfg(image_dataset_root, image_size=[4, 5]))


def test_allow_resize_resizes_with_a_warning(image_dataset_root):
    with pytest.warns(UserWarning, match="Re-encode the dataset to 4x5 first"):
        ds = build_dataset(_cam_cfg(image_dataset_root, image_size=[4, 5], allow_resize=True))
    assert ds[0]["observation.image"].shape[-2:] == (4, 5)


def test_image_size_matching_storage_needs_no_flag(image_dataset_root):
    stored = build_dataset(_cam_cfg(image_dataset_root))[0]["observation.image"].shape[-2:]
    ds = build_dataset(_cam_cfg(image_dataset_root, image_size=list(stored)))
    assert ds[0]["observation.image"].shape[-2:] == stored


def test_frame_keys_serve_the_frames_pixels_would_be_read_from(image_dataset_root):
    """A frame key names the dataset frame whose pixels the field would carry: each
    pixel of frame f of episode e is 10*e + f, and its dataset index is 6*e + f."""
    over = {"samples": {"goal": {"type": "final"}},
            "conditioning": {"observation.image": {"index": "-1..0,@goal"}}}
    pixels = build_dataset(_cam_cfg(image_dataset_root, **over), augment=False)
    keys = build_dataset(_cam_cfg(image_dataset_root, frame_keys=["observation.image"], **over), augment=False)
    for i in range(len(pixels)):
        want = _pixels(pixels[i]["observation.image"])
        item = keys[i]
        assert "observation.image" not in item
        got = [10 * (int(k) // 6) + int(k) % 6 for k in item["frame/observation.image"]]
        assert got == want


def test_frame_keys_must_name_a_visual_field(dataset_root):
    with pytest.raises(ValueError, match="frame key"):
        build_dataset(_cfg(dataset_root, frame_keys=["observation.state"]), augment=False)
