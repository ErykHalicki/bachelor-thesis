"""A goal-conditioned TRL value over any number of cameras: per-camera tokens from one
encoder, a semantic camera id on each, empty or dropped camera slots masked out of
attention, and the goal under its own camera mask. The masks and ids must reach every
evaluation, the TRL target's legs through the EMA net included."""

import torch
from omegaconf import OmegaConf

from thesis.algorithms.generic_model import GenericModel

V, B, H = 3, 4, 64
SAMPLES = {"goal": {"type": "hindsight", "future": 1.0},
           "waypoint": {"type": "between", "start": 0, "end": "goal"}}


def config():
    scene = {"from": "observation.images", "views": V, "encoder": "resnet", "dim": 512,
             "grid": [2, 2], "valid": {"views": "view_valid"}}
    return OmegaConf.create({
        "name": "generic_model",
        "model": {"type": "transformer", "model_dim": 32, "depth": 2, "num_heads": 4,
                  "dropout": 0.0, "rope": {"seq": {"share": 1.0, "period": "auto"}},
                  "camera": {"field": "view_id", "num": 7, "streams": ["state", "goal"],
                             "input_embedding": True}},
        "encoders": {
            "resnet": {"type": "resnet", "variant": "resnet18", "weights": None,
                       "pooling": "grid", "frozen": True},
            "proprio_proj": {"type": "embodiment_linear", "in_dim": 6, "out_dim": 512,
                             "num": 4, "field": "embodiment_id"}},
        "samples": SAMPLES,
        "conditioning": {
            "state": {"index": "0", "fps": 5, "parts": {
                "scene": scene,
                "proprio": {"from": "observation.state", "encoder": "proprio_proj", "dim": 512}}},
            "goal": {**scene, "index": "@goal", "fps": 5, "valid": {"views": "goal_view_valid"}},
            "waypoint_state": {"like": "state", "index": "@waypoint", "via": None},
            "waypoint_goal": {"like": "goal", "index": "@waypoint", "via": None}},
        "predict": {"value": {"type": "value", "link": "sigmoid"}},
        "nets": {"value": {"streams": ["value"], "inputs": ["state", "goal"]}},
        "targets": {"value": 0.005},
        "losses": [{"type": "trl", "stream": "value",
                    "via": {"state": "waypoint_state", "goal": "waypoint_goal"},
                    "unit": 1, "gamma": 0.9}],
    })


def batch():
    g = torch.Generator().manual_seed(0)
    return {
        # rows: the anchor, then the sampled rows in name order (goal, waypoint)
        "observation.images": torch.randint(0, 255, (B, 3, V, 3, H, H), generator=g,
                                            dtype=torch.uint8),
        "observation.state": torch.randn(B, 2, 6, generator=g),
        "view_valid": torch.tensor([[True, True, False]] * B),
        "goal_view_valid": torch.tensor([[True, False, False]] * B),
        "view_id": torch.tensor([[4, 2, 0]] * B),
        "embodiment_id": torch.tensor([0, 1, 2, 3]),
        "sample.goal": torch.tensor([5, 6, 7, 8]),
        "sample.waypoint": torch.tensor([2, 3, 3, 4]),
    }


def model():
    torch.manual_seed(0)
    m = GenericModel(config()).eval()
    trunk = m.trunks()["value"]
    with torch.no_grad():
        # the head and the identity tables start at zero, which would make every value 0.5
        for p in trunk.parameters():
            p.add_(0.2 * torch.randn_like(p))
        m.target_nets["value"].load_state_dict(trunk.state_dict())
    return m


def scores(m, b):
    with torch.no_grad():
        out = m.loss(b)
    return torch.stack([out["loss"], out["loss/trl/value/target"], out["loss/trl/value/value"]])


def test_the_value_trains_on_cameras_and_proprio():
    m = GenericModel(config())
    out = m.loss(batch())
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert any(p.grad is not None for p in m.trunks()["value"].parameters())


def test_proprio_tokens_carry_no_camera_id():
    trunk = model().trunks()["value"]
    state = trunk.camera_slot[trunk.stream_slices["state"]].tolist()
    assert state == [0] * 4 + [1] * 4 + [2] * 4 + [-1]
    assert trunk.camera_slot[trunk.stream_slices["goal"]].tolist() == [0] * 4 + [1] * 4 + [2] * 4


def test_masked_cameras_reach_neither_the_value_nor_its_target():
    m, b = model(), batch()
    ref = scores(m, b)
    other = {k: v.clone() for k, v in b.items()}
    imgs = other["observation.images"]
    imgs[:, :, 2] = 255 - imgs[:, :, 2]       # slot 2 is empty everywhere
    imgs[:, 1, 1] = 255 - imgs[:, 1, 1]       # slot 1 is a state camera, but not the goal's
    other["view_id"][:, 2] = 6                # an empty slot's id is read by no one
    torch.testing.assert_close(scores(m, other), ref)

    seen = {k: v.clone() for k, v in b.items()}
    seen["observation.images"][:, 1, 0] = 255 - seen["observation.images"][:, 1, 0]
    assert not torch.allclose(scores(m, seen)[1:], ref[1:])   # the goal's own camera counts


def test_camera_ids_tell_the_cameras_apart():
    m, b = model(), batch()
    swapped = {k: v.clone() for k, v in b.items()}
    swapped["view_id"][:, :2] = torch.tensor([2, 4])
    assert not torch.allclose(scores(m, swapped)[2], scores(m, b)[2])


def test_a_batch_evaluation_reads_the_masks_and_camera_ids_from_the_batch():
    m, b = model(), batch()

    def value(x):
        with torch.no_grad():
            return m.linked("value", m.evaluate_batch("value", x)["value"])

    ref = value(b)
    torch.testing.assert_close(ref.mean(), scores(m, b)[2])
    other = {k: v.clone() for k, v in b.items()}
    other["observation.images"][:, :, 2] = 255 - other["observation.images"][:, :, 2]
    other["observation.images"][:, 1, 1] = 255 - other["observation.images"][:, 1, 1]
    torch.testing.assert_close(value(other), ref)
    swapped = {k: v.clone() for k, v in b.items()}
    swapped["view_id"][:, :2] = torch.tensor([2, 4])
    assert not torch.allclose(value(swapped), ref)


def test_evaluate_carries_a_named_input_s_mask():
    m, b = model(), batch()
    with torch.no_grad():
        ctx = m._build_context(b)
        latent = ctx["latent"]
        base = m.evaluate(["value"], latent, inputs={"goal": "waypoint_goal"},
                          meta=ctx["meta"], valid=ctx["cond_valid"])["value"]
        # the waypoint as a goal sees only slot 0, whatever is in its other slots
        junk = {**latent, "waypoint_goal": latent["waypoint_goal"].clone()}
        junk["waypoint_goal"][:, 4:] = 7.0
        again = m.evaluate(["value"], junk, inputs={"goal": "waypoint_goal"},
                           meta=ctx["meta"], valid=ctx["cond_valid"])["value"]
    torch.testing.assert_close(again, base)


def test_each_camera_frame_is_encoded_once_and_only_where_a_stream_reads_it():
    m, b, seen = model(), batch(), []
    hook = m.encoders["resnet"].register_forward_hook(lambda mod, args, out: seen.append(args[0].shape[0]))
    with torch.no_grad():
        m.loss(b)
    hook.remove()
    # per sample: the anchor and the waypoint under the state's 2 cameras, the goal and the
    # waypoint under the goal's 1; the anchor is never a goal, nor the goal a state
    assert sum(seen) == B * (2 + 2 + 1 + 1)
