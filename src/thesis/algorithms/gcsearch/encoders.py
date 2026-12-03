"""Observations -> one feature vector z per world. Value, policy and world model only ever see z.

`StateEncoder` uses the env's own state features; its goals are the env's `goal_dims` of z
and it can check success on predicted features. `PixelEncoder` runs a frozen pretrained
backbone (any `thesis.algorithms.encoders` spec, e.g. levjepa) on every camera, mean-pools
its tokens, and appends the robot's proprioception; a goal is the image part of a goal
observation's z, so it says nothing about the arm's joints.
"""

import torch
from torch import nn


class StateEncoder(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.dim = env.feature_dim
        self.goal_dims = list(env.goal_dims)

    @torch.no_grad()
    def forward(self, obs):
        return self.env.features(obs)

    def feature_success(self, z, g):
        return self.env.feature_success(z, g)


class PixelEncoder(nn.Module):
    def __init__(self, spec, env, batch=64):
        super().__init__()
        from ..encoders import build_encoder

        self.backbone = build_encoder({**spec, "frozen": True}).eval()
        self.backbone.requires_grad_(False)
        self.batch = batch
        self.cameras = len(env.cameras)
        self.device = env.device
        self.backbone.to(self.device)
        size = env.image_size
        probe = self._embed(torch.zeros(1, size, size, 3, dtype=torch.uint8, device=self.device))
        self.image_dim = self.cameras * probe.shape[-1]
        self.proprio_dim = 2 * 14
        self.dim = self.image_dim + self.proprio_dim
        self.goal_dims = list(range(self.image_dim))

    @torch.no_grad()
    def _embed(self, frames):
        out = []
        for lo in range(0, len(frames), self.batch):
            x = frames[lo: lo + self.batch].permute(0, 3, 1, 2)[:, None]
            with torch.autocast("cuda", dtype=torch.float16, enabled=frames.is_cuda):
                tokens = self.backbone(x)
            out.append(tokens.float().mean(1))
        return torch.cat(out)

    @torch.no_grad()
    def forward(self, obs):
        pix = obs["pixels"].to(self.device)
        lead = pix.shape[:-4]
        feats = self._embed(pix.reshape(-1, *pix.shape[-3:])).reshape(*lead, self.image_dim)
        return torch.cat([feats, obs["proprio"].to(self.device).float()], -1)

    feature_success = None


def build_encoder(cfg, env):
    kind = (cfg or {}).get("type", "state")
    if kind == "state":
        assert env.observation == "state", "the state encoder needs a state-observation env"
        return StateEncoder(env)
    if kind == "pixels":
        assert env.observation == "pixels", "the pixel encoder needs a pixel-observation env"
        return PixelEncoder(cfg["backbone"], env, cfg.get("batch", 64))
    raise ValueError(f"unknown encoder '{kind}'; known: state, pixels")
