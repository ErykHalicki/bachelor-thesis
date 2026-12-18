import pytest
import torch

from thesis.algorithms.attention import CrossAttention, SelfAttention
from thesis.algorithms.block import TransformerBlock, block_mlp
from thesis.algorithms.masking import block_causal_flex_mask, block_causal_mask, block_intervals
from thesis.algorithms.rope import RopeND, axes_from_positions, make_pos_ids

HIDDEN, HEADS, N = 64, 4, 6


def time_freqs(scale):
    pos = make_pos_ids(torch.arange(N).float() * scale)
    axes = axes_from_positions(pos, {"time": {"share": 1.0, "period": "auto"}})
    return RopeND(HIDDEN // HEADS, axes)(pos)


def x_and_cond(b=2):
    torch.manual_seed(0)
    return torch.randn(b, N, HIDDEN), torch.randn(b, HIDDEN)


def test_self_attention_respects_causal_mask():
    torch.manual_seed(0)
    sa = SelfAttention(HIDDEN, HEADS)
    mask = block_causal_mask(*block_intervals(range(N), fps=1.0))
    x = torch.randn(1, N, HIDDEN)
    perturbed = x.clone()
    perturbed[0, 4] += 1.0
    out, out_p = sa(x, attn_mask=mask), sa(perturbed, attn_mask=mask)
    assert torch.allclose(out[0, :4], out_p[0, :4], atol=1e-6)
    assert not torch.allclose(out[0, 4:], out_p[0, 4:], atol=1e-6)


@torch.no_grad()
def test_self_attention_flex_matches_dense():
    """flex_attention has no CPU backward, so this parity check runs without grad."""
    torch.manual_seed(0)
    sa = SelfAttention(HIDDEN, HEADS)
    start, end = block_intervals(range(N), fps=1.0, block_size=2)
    x = torch.randn(2, N, HIDDEN)
    dense_out = sa(x, attn_mask=block_causal_mask(start, end))
    flex_out = sa(x, attn_mask=block_causal_flex_mask(start, end, flex_block_size=1))
    assert torch.allclose(dense_out, flex_out, atol=1e-5)


def test_self_attention_with_rope_freqs():
    sa = SelfAttention(HIDDEN, HEADS)
    x = torch.randn(2, N, HIDDEN)
    out = sa(x, freqs=time_freqs(0.5))
    assert out.shape == (2, N, HIDDEN)
    assert not torch.allclose(out, sa(x))


@pytest.mark.parametrize("with_lang", [True, False], ids=["both", "none_skipped"])
def test_cross_attention_multiple_sources(with_lang):
    ca = CrossAttention(HIDDEN, HEADS, source_dims=[4, 6])
    x = torch.randn(2, N, HIDDEN)
    lang = torch.randn(2, 5, 6) if with_lang else None
    assert ca(x, [torch.randn(2, 1, 4), lang]).shape == (2, N, HIDDEN)


def test_cross_attention_padding_masked_out():
    torch.manual_seed(0)
    ca = CrossAttention(HIDDEN, HEADS, source_dims=[4, 6])
    x = torch.randn(2, N, HIDDEN)
    state = torch.randn(2, 1, 4)
    lang = torch.randn(2, 5, 6)
    pad = torch.zeros(2, 5, dtype=torch.bool)
    pad[:, -2:] = True
    out = ca(x, [state, lang], source_masks=[None, pad])
    lang_altered = lang.clone()
    lang_altered[:, -2:] += 10.0
    out_altered = ca(x, [state, lang_altered], source_masks=[None, pad])
    assert torch.allclose(out, out_altered, atol=1e-6)


def test_cross_attention_kv_cache():
    torch.manual_seed(0)
    ca = CrossAttention(HIDDEN, HEADS, source_dims=[4])
    x = torch.randn(1, N, HIDDEN)
    out = ca(x, [torch.randn(1, 3, 4)], use_kv_cache=True)
    garbage = [torch.randn(1, 3, 4)]
    assert torch.allclose(ca(x, garbage, use_kv_cache=True), out)
    assert torch.allclose(ca(x, None, use_kv_cache=True), out)
    ca.clear_cache()
    assert not torch.allclose(ca(x, garbage, use_kv_cache=True), out)


def test_identity_at_init_without_sources():
    x, cond = x_and_cond()
    assert torch.allclose(TransformerBlock(HIDDEN, HEADS, cond_dim=HIDDEN)(x, cond), x, atol=1e-6)


def test_cross_attention_ignores_rope():
    """At init the zero-init adaRMS gates close the self-attention and MLP branches, so the
    output is exactly `x + cross_attention`. Passing `freqs` into cross-attention used to
    rotate Q against unrotated K, encoding the query's absolute position."""
    x, cond = x_and_cond()
    block = TransformerBlock(HIDDEN, HEADS, cond_dim=HIDDEN, source_dims=[4]).eval()
    sources = [torch.randn(2, 5, 4)]
    run = lambda scale: block(x, cond, sources=sources, freqs=time_freqs(scale))
    assert torch.equal(run(1.0), run(7.0))


def test_cross_attention_branch_active_at_init():
    x, cond = x_and_cond()
    block = TransformerBlock(HIDDEN, HEADS, cond_dim=HIDDEN, source_dims=[4, 6])
    out = block(x, cond, sources=[torch.randn(2, 1, 4), torch.randn(2, 5, 6)])
    assert out.shape == x.shape
    assert not torch.allclose(out, x, atol=1e-6)


def test_full_forward_with_rope_and_mask():
    x, cond = x_and_cond()
    block = TransformerBlock(HIDDEN, HEADS, cond_dim=HIDDEN, source_dims=[4])
    mask = block_causal_mask(*block_intervals(torch.arange(N), fps=2.0))
    out = block(x, cond, sources=[torch.randn(2, 3, 4)], freqs=time_freqs(0.5), attn_mask=mask)
    assert out.shape == (2, N, HIDDEN)


def test_gates_open_after_training_step():
    x, cond = x_and_cond()
    block = TransformerBlock(HIDDEN, HEADS, cond_dim=HIDDEN)
    opt = torch.optim.SGD(block.parameters(), lr=0.1)
    (block(x, cond) - torch.ones_like(x)).pow(2).mean().backward()
    opt.step()
    assert not torch.allclose(block(x, cond), x, atol=1e-6)


def test_kv_cache_through_block():
    x, cond = x_and_cond(b=1)
    block = TransformerBlock(HIDDEN, HEADS, cond_dim=HIDDEN, source_dims=[4])
    out = block(x, cond, sources=[torch.randn(1, 3, 4)], use_kv_cache=True)
    garbage = [torch.randn(1, 3, 4)]
    assert torch.allclose(block(x, cond, sources=garbage, use_kv_cache=True), out)
    assert torch.allclose(block(x, cond, sources=None, use_kv_cache=True), out)
    block.clear_cache()
    assert not torch.allclose(block(x, cond, sources=garbage, use_kv_cache=True), out)


def test_a_block_with_no_cond_is_a_plain_pre_norm_block():
    """No cond_dim: nothing to modulate, so there is no adaLN layer, the norms carry their
    own scale, and the block moves its input from the first step."""
    x, _ = x_and_cond()
    block = TransformerBlock(HIDDEN, HEADS)
    assert block.adaLN_modulation is None
    assert block.norm1.weight is not None and block.norm2.weight is not None
    assert not torch.allclose(block(x), x, atol=1e-6)
    modulated = TransformerBlock(HIDDEN, HEADS, cond_dim=HIDDEN)
    assert modulated.norm1.weight is None and modulated.norm2.weight is None


def test_plain_block_reads_cross_sources_and_a_view_bias():
    torch.manual_seed(0)
    x, _ = x_and_cond()
    block = TransformerBlock(HIDDEN, HEADS, source_dims=[4], view_bias=3)
    sources = [torch.randn(2, 5, 4)]
    out = block(x, sources=sources)
    assert not torch.allclose(out, block(x), atol=1e-6)
    ids = torch.tensor([[0, 0, 1, 1, 2, -1]]).expand(2, -1)
    assert torch.equal(block(x, sources=sources, view_ids=ids), out), "the bias table starts at zero"
    torch.nn.init.normal_(block.view_bias.weight)
    assert not torch.allclose(block(x, sources=sources, view_ids=ids), out, atol=1e-6)


@pytest.mark.parametrize("hidden", [64, 96, 1024])
def test_swiglu_mlp_matches_a_gelu_mlp_s_parameters(hidden):
    """`mlp_ratio: 4` means what it does for Linear -> GELU -> Linear: 8 d^2 weights."""
    weights = sum(p.numel() for p in block_mlp(hidden, 4.0).parameters() if p.dim() == 2)
    assert abs(weights - 8 * hidden ** 2) <= 3 * hidden
    assert block_mlp(hidden, 4.0, mlp_dim=40)[-1].in_features == 40
