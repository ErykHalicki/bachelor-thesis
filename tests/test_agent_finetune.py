"""The agent fine-tuning pipeline without a GPU: transcripts to chats, the generated-token
mask, every update rule on hand-made tensors, and the advantage estimators."""

import json

import numpy as np
import pytest
import torch

from thesis.algorithms.vlm_objectives import OBJECTIVES, keep_filter, objective_loss
from thesis.datasets.agent_transcripts import build_episode, cut_turns
from thesis.experiments.agent.advantages import compute_advantages, estimate, td_errors


def _row(role, content=None, tool_calls=None, reasoning=None):
    row = {"role": role, "content": content, "style": None, "camera": None, "tool_calls": tool_calls}
    if reasoning is not None:
        row["reasoning"] = reasoning
    return row


def _call(code):
    return json.dumps({"type": "function", "function": {"name": "execute_code",
                                                        "arguments": json.dumps({"code": code})}})


def _result(output, shown=()):
    return json.dumps({"output": output, "error": None, "status": "status line",
                       "shown": [{"label": label, "path": f"views/{label}.jpg"} for label in shown],
                       "elapsed_s": 0.5, "think_s": 1.0})


def synthetic_frames():
    """Three turns: text+reasoning then a call (s=0, s'=10), a call with no text row that
    show()s an image (s=10, s'=10), and a final text-only reply."""
    opening = json.dumps({"text": "status line", "images": [{"label": "goal", "path": "views/goal.jpg"},
                                                            {"label": "zed_left", "path": "views/zed_left.jpg"}]})
    return [
        (0, [_row("system", "namespace doc"), _row("user", opening),
             _row("assistant", "moving now", reasoning="I should move first"),
             _row("assistant", None, [_call("arm.move_joints([0]*6)")])]),
        (10, [_row("tool", _result("moved")),
              _row("assistant", None, [_call("show('zed_left')")]),
              _row("tool", _result("shown", shown=["zed_left [0, 0, 4, 4]"]))]),
        (11, [_row("assistant", "all done")]),
    ]


def test_transcript_rows_become_turns_and_call_frames():
    ep = build_episode(synthetic_frames(), 12, stored=lambda path: f"file:{path}")
    roles = [m["role"] for m in ep["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "user", "assistant"]
    first = ep["messages"][2]
    assert first["reasoning"] == "I should move first" and first["content"] == "moving now"
    assert first["tool_calls"][0]["function"]["name"] == "execute_code"
    assert ep["messages"][4]["reasoning"] is None and ep["messages"][4]["content"] is None
    user_images = [c["image"] for c in ep["messages"][1]["content"] if c["type"] == "image"]
    assert user_images == ["file:views/goal.jpg", "file:views/zed_left.jpg"]
    assert [c["image"] for c in ep["messages"][6]["content"] if c["type"] == "image"] == \
        ["file:views/zed_left [0, 0, 4, 4].jpg"]
    turns = ep["turns"]
    assert [t["has_call"] for t in turns] == [True, True, False]
    assert [(t["frame_before"], t["frame_after"]) for t in turns] == [(0, 10), (10, 10), (11, 11)]
    assert [t["message"] for t in turns] == [2, 4, 7]


def test_cut_keeps_whole_turns():
    ep = build_episode(synthetic_frames(), 12)
    cut = cut_turns({**ep, "cut": 0}, 1)
    assert [m["role"] for m in cut["messages"]] == ["system", "user", "assistant", "tool"]
    assert len(cut["turns"]) == 1 and cut["cut"] == 2
    assert cut_turns(ep, 5) is ep


def _qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    except Exception as err:  # noqa: BLE001 - not cached on this machine
        pytest.skip(f"Qwen3.5 tokenizer not cached: {err}")


def _encoder(tokenizer):
    from pathlib import Path

    from thesis.algorithms.vlm_agent import VLMAgent

    agent = VLMAgent.__new__(VLMAgent)
    torch.nn.Module.__init__(agent)
    agent.tokenizer = agent.processor = tokenizer
    agent.reasoning_key, agent.tool_arguments = "reasoning_content", "dict"
    agent.template_kwargs = {"enable_thinking": True}
    template = Path(__file__).resolve().parents[1] / "assets/chat_templates/qwen3_5_keep_thinking.jinja"
    agent.chat_template = template.read_text()
    agent.image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return agent


def test_mask_covers_exactly_the_generated_tokens():
    tok = _qwen_tokenizer()
    agent = _encoder(tok)
    ep = build_episode(synthetic_frames(), 12)
    sample = {**ep, "tools": [], "episode": "synthetic"}
    enc = agent.encode(sample)
    assert enc["n_turns"] == 3
    ids, turn = enc["input_ids"], enc["turn"]
    texts = [tok.decode(ids[turn == t]) for t in range(3)]
    assert "I should move first" in texts[0] and "moving now" in texts[0]
    assert "arm.move_joints" in texts[0] and texts[0].endswith("<|im_end|>")
    assert "show('zed_left')" in texts[1] and "moving now" not in texts[1]
    assert "all done" in texts[2]
    for text in texts:
        assert "<|im_start|>" not in text and "status line" not in text and "do the task" not in text
    off = tok.decode(ids[turn < 0])
    assert "status line" in off and "namespace doc" in off

    small = agent.encode(sample, max_tokens=int(enc["length"]) - 1)
    assert 1 <= small["fit_turns"] < 3

    adv = torch.tensor([1.0, -2.0, 3.0])
    tok_turn = turn[turn >= 0]
    packed = agent.pack(torch.arange(len(tok_turn), dtype=torch.float32), torch.zeros(len(tok_turn)), tok_turn, 3)
    broadcast = adv[:, None].expand_as(packed["logp"])
    for t in range(3):
        assert packed["mask"][t].sum() == (tok_turn == t).sum()
        assert torch.all(broadcast[t][packed["mask"][t]] == adv[t])


def _cfg(name, **kw):
    return {"name": name, "clip_eps": 0.2, "kl": {"coef": 0.0, "estimator": "k3"}, "entropy_coef": 0.0,
            "loss_agg": "token_mean", "beta": 1.0, "max_weight": 20.0, **kw}


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(3, 5, generator=g)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    adv = torch.tensor([1.5, -0.5, 2.0])[:, None].expand(3, 5).clone()
    return logits, mask, adv


def _grad(name, logits, mask, adv, old=None, **kw):
    x = logits.clone().requires_grad_(True)
    logp = torch.nn.functional.logsigmoid(x)
    loss, metrics = objective_loss(logp, logp.detach() if old is None else old, None, adv, mask, _cfg(name, **kw))
    loss.backward()
    return x.grad, metrics


def test_at_ratio_one_ppo_gspo_and_reinforce_agree():
    logits, mask, adv = _tensors()
    g_ppo, m = _grad("ppo", logits, mask, adv)
    g_gspo, _ = _grad("gspo", logits, mask, adv)
    g_turn, _ = _grad("ppo", logits, mask, adv, ratio_level="turn")
    g_rf, _ = _grad("reinforce", logits, mask, adv)
    assert m["ratio_mean"] == pytest.approx(1.0) and m["clip_frac"] == 0.0
    for g in (g_gspo, g_turn, g_rf):
        torch.testing.assert_close(g, g_ppo)


def test_clipping_engages_only_where_it_should():
    logits, mask, adv = _tensors()
    logp = torch.nn.functional.logsigmoid(logits)
    old = logp - 0.5
    old[1] = logp[1] + 0.5
    grad, m = _grad("ppo", logits, mask, adv, old=old.detach())
    assert m["clip_frac"] == pytest.approx(1.0)
    assert torch.all(grad[0][mask[0]] == 0) and torch.all(grad[2][mask[2]] == 0)
    assert torch.all(grad[1][mask[1]] == 0)
    old2 = (logp + 0.1).detach()
    grad2, m2 = _grad("ppo", logits, mask, adv, old=old2)
    assert m2["clip_frac"] == 0.0 and torch.any(grad2[mask] != 0)


def test_awr_caps_its_weights_and_sft_ignores_advantages():
    logits, mask, adv = _tensors()
    big = adv * 100
    _, m = _grad("awr", logits, mask, big, max_weight=5.0)
    assert m["awr_weight_max"] == pytest.approx(5.0)
    g1, _ = _grad("sft", logits, mask, adv)
    g2, _ = _grad("sft", logits, mask, -adv * 7)
    torch.testing.assert_close(g1, g2)


def test_filtered_sft_keeps_the_top_fraction():
    adv = np.array([0.1, -1.0, 3.0, 2.0, -0.5])
    assert keep_filter(adv, {"keep": "top_frac", "frac": 0.4}).tolist() == [0, 0, 1, 1, 0]
    assert keep_filter(adv, {"keep": "positive"}).tolist() == [1, 0, 1, 1, 0]
    assert set(OBJECTIVES) == {"ppo", "gspo", "reinforce", "awr", "filtered_sft", "sft"}


def test_kl_to_reference_is_zero_at_the_reference():
    logits, mask, adv = _tensors()
    logp = torch.nn.functional.logsigmoid(logits)
    _, m = objective_loss(logp, None, logp.clone(), adv, mask, _cfg("reinforce", kl={"coef": 0.1, "estimator": "k3"}))
    assert m["kl_ref"] == pytest.approx(0.0)


def test_estimators_reduce_to_one_step():
    v_before = np.array([10.0, 8.0, 5.0, 3.0])
    v_after = np.array([8.0, 5.0, 3.0, 1.0])
    costs = np.array([1.0, 2.0, 1.5, 0.5])
    deltas = td_errors(v_before, v_after, costs)
    one = estimate(deltas, {"estimator": "one_step"})
    np.testing.assert_allclose(one, v_before - costs - v_after)
    np.testing.assert_allclose(estimate(deltas, {"estimator": "gae", "lam": 0.0}), one)
    np.testing.assert_allclose(estimate(deltas, {"estimator": "n_step", "n": 1}), one)
    np.testing.assert_allclose(estimate(deltas, {"estimator": "gae", "lam": 1.0}), np.cumsum(one[::-1])[::-1])
    assert td_errors(v_before, v_after, costs, terminal=False)[-1] == pytest.approx(3.0 - 0.5)


def test_advantage_sources():
    ep = build_episode(synthetic_frames(), 12)
    eps = [{**ep, "fps": 10.0, "success": True}, {**ep, "fps": 10.0, "success": False}]
    base = {"normalize": "none", "clip": None}
    adv = compute_advantages(eps, {**base, "source": "success"})
    assert adv[0].tolist() == [1, 1, 1] and adv[1].tolist() == [-1, -1, -1]
    with pytest.raises(ValueError, match="critic"):
        compute_advantages(eps, {**base, "source": "critic"})
    values = lambda episode, frames: np.array(frames, dtype=float) * -0.1 + 5  # noqa: E731
    adv = compute_advantages(eps, {**base, "source": "critic", "estimator": "one_step", "time_cost": 1.0,
                                   "compute_cost": 0.0, "terminal": True}, values=values)
    np.testing.assert_allclose(adv[0], [0.0, 0.1, 0.0])
    norm = compute_advantages(eps, {"source": "random", "normalize": "batch", "clip": 0.5})
    assert max(np.abs(np.concatenate(norm))) <= 0.5


class _LengthAgent:
    """encode() by message count: 100 tokens per message; over a budget one turn fewer fits."""

    def encode(self, sample, max_tokens=None):
        n_turns = len(sample["turns"])
        length = 100 * len(sample["messages"])
        fit = n_turns - 1 if max_tokens and length > max_tokens else n_turns
        return {"length": length, "n_turns": n_turns, "fit_turns": fit, "turn_tokens": torch.ones(n_turns)}


def test_over_budget_errors_by_default_and_cut_skip_are_opt_in():
    from thesis.experiments.agent.finetune import _encode_all

    ep = {**build_episode(synthetic_frames(), 12), "episode": "ep0", "cut": 0}
    source = [ep]
    length = 100 * len(ep["messages"])
    episodes, encs, skipped = _encode_all(_LengthAgent(), source, None, lambda *a: None)
    assert encs[0]["length"] == length and not skipped
    with pytest.raises(ValueError, match=f"ep0 is {length} tokens"):
        _encode_all(_LengthAgent(), source, length - 1, lambda *a: None)
    episodes, encs, _ = _encode_all(_LengthAgent(), source, length - 1, lambda *a: None, over_budget="cut")
    assert encs[0]["length"] < length and episodes[0]["cut"] > 0
    _, encs, skipped = _encode_all(_LengthAgent(), source, length - 1, lambda *a: None, over_budget="skip")
    assert not encs and skipped[0]["episode"] == "ep0"


def test_offload_plan_gives_ram_to_checkpoints_first():
    from thesis.algorithms.vlm_backends import placement_plan
    from thesis.algorithms.vlm_backends.offload_plan import plan

    assert [plan(t)["pinned_layers"] for t in (8192, 16384, 24576)] == [34, 18, 9]
    assert plan(4096)["disk_layers"] == 0 and "UNSLOTH_OFFLOAD_HOST_LIMIT" not in plan(4096)["env"]
    assert plan(24576)["env"]["UNSLOTH_OFFLOAD_HOST_LIMIT"] == "5.4GB"
    assert "UNSLOTH_GC_STASH_DIR" not in plan(8192)["env"]
    assert plan(8192, stash_dir="/x")["env"]["UNSLOTH_GC_STASH_DIR"] == "/x"
    assert placement_plan({"placement": {"plan": None, "plan_seq_length": 8192}}) == {}
    planned = placement_plan({"placement": {"plan": {"host_gib": 60}, "plan_seq_length": 24576}})
    assert planned["disk_layers"] == 0



def test_a_shown_array_comes_back_from_its_saved_file():
    tool = json.dumps({"output": "shown depth", "error": None, "status": "s", "elapsed_s": 0.1, "think_s": 0.1,
                       "shown": [{"label": "depth", "path": "views/aa.jpg"}, {"label": "zed_left", "path": "views/bb.jpg"}]})
    first = [{"label": "goal", "path": "views/cc.jpg"}, {"label": "zed_left", "path": "views/dd.jpg"}]
    opening = json.dumps({"text": "go", "images": first})
    frames = [(0, [_row("system", "doc"), _row("user", opening), _row("assistant", None, [_call("show(d)")])]),
              (1, [_row("tool", tool)])]
    ep = build_episode(frames, 2, stored=lambda path: f"file:{path}")
    opening = ep["messages"][1]["content"]
    assert opening[0]["text"] == "go" and [c.get("image") for c in opening[1:]] == [None, "file:views/cc.jpg", None,
                                                                                    "file:views/dd.jpg"]
    items = ep["messages"][-1]["content"]
    assert [c.get("text") for c in items if c["type"] == "text"] == ["[depth]", "[zed_left]"]
    assert [c["image"] for c in items if c["type"] == "image"] == ["file:views/aa.jpg", "file:views/bb.jpg"]


def _outcome_dataset(tmp_path, done, success):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps(
        {"fps": 30, "features": {"next.done": {"dtype": "bool"}, "next.success": {"dtype": "bool"}}}))
    n = len(done)
    pq.write_table(pa.table({"episode_index": [0] * n, "frame_index": list(range(n)),
                             "next.done": done, "next.success": success}), tmp_path / "data" / "f.parquet")
    return tmp_path


def test_episode_outcomes_reads_the_last_frame(tmp_path):
    from thesis.datasets.agent_transcripts import episode_outcomes

    root = _outcome_dataset(tmp_path, [False, False, True], [False, False, True])
    assert episode_outcomes(root) == {0: True}


def test_an_episode_saved_without_a_verdict_has_no_outcome(tmp_path):
    from thesis.datasets.agent_transcripts import episode_outcomes

    assert episode_outcomes(_outcome_dataset(tmp_path, [False, False, False], [False, False, False])) == {}


@pytest.mark.parametrize("done, success", [
    ([False, True, True], [False, False, True]),
    ([True, False, False], [True, False, False]),
    ([False, False, True], [True, False, False]),
])
def test_episode_outcomes_rejects_a_broken_recording(tmp_path, done, success):
    from thesis.datasets.agent_transcripts import episode_outcomes

    with pytest.raises(ValueError):
        episode_outcomes(_outcome_dataset(tmp_path, done, success))
