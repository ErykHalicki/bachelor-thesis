import torch

from thesis.algorithms.layers import FinalLayer, InputLayer, MLPFinalLayer, TimestepEmbedder

DIM = 32


def test_input_layer_projects_and_conditions():
    layer = InputLayer(in_dim=6, hidden_size=DIM)
    x = torch.randn(2, 5, 6)
    out = layer(x, torch.randn(2, DIM))
    assert out.shape == (2, 5, DIM)
    assert not torch.allclose(out, layer(x, torch.randn(2, DIM)))


def test_final_layer_zero_at_init():
    layer = FinalLayer(hidden_size=DIM, out_dim=6)
    assert torch.equal(layer(torch.randn(2, 5, DIM), torch.randn(2, DIM)), torch.zeros(2, 5, 6))


def test_mlp_final_layer_zero_at_init_and_trainable():
    """DreamZero's decoder departs from theirs here: an A2A arm starts with x0 near x1, so a
    nonzero velocity at init pushes the endpoint off an answer that is already nearly right."""
    layer = MLPFinalLayer(hidden_size=DIM, out_dim=6, mlp_dim=4)
    x = torch.randn(2, 5, DIM)
    assert torch.equal(layer(x), torch.zeros(2, 5, 6))

    opt = torch.optim.SGD(layer.parameters(), lr=1.0)
    torch.nn.functional.mse_loss(layer(x), torch.ones(2, 5, 6)).backward()
    opt.step()
    assert not torch.equal(layer(x), torch.zeros(2, 5, 6))


def test_sinusoidal_features_resolve_the_unit_interval():
    """DiT's max_period=10000 assumes t in [0, 1000]; fed t in [0, 1] most channels sit
    near-constant and the timestep signal silently vanishes."""
    feats = TimestepEmbedder.timestep_embedding(torch.linspace(0, 1, 101), 512)
    swing = feats.max(0).values - feats.min(0).values
    assert (swing > 0.1).float().mean() > 0.95
    assert swing.mean() > 1.0
