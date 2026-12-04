"""Push-T camera frames on the GPU, drawn the way stable-worldmodel's `swm/PushT-v1` draws
them (the env LeWM's Push-T dataset, quentinll/lewm-pusht, was rendered in), batched.

The reference paints a 512 x 512 pygame canvas and shrinks it with cv2's bilinear resize:

    white background
    the goal T, filled LightGreen, at the env's fixed goal pose (256, 256, pi/4)
    the walls: 2 px-radius LightGray segments along 5..506
    the agent: a RoyalBlue disc of radius 15 with a lighter disc of radius 11 inside
    the block T: filled 1.2x lighter than LightSlateGray, edged in LightSlateGray 2 px thick

Pixel (x, y) of the canvas is world point (x, y), y pointing down the image. Shapes are
rasterized at pixel centres with integer-rounded vertices, as pygame draws them; the canvas
is then resized to `size` with the same bilinear filter. The goal outline is the dataset's
decoration, not the task: a Push-T goal is a whole state, given as its own frame.
"""

import math

import torch
import torch.nn.functional as F

WINDOW = 512
GOAL_POSE = (256.0, 256.0, math.pi / 4)
WHITE = (255, 255, 255)
GOAL = (144, 238, 144)
WALL = (211, 211, 211)
AGENT = (65, 105, 225)
BLOCK = (119, 136, 153)
AGENT_RADIUS, AGENT_INNER, EDGE_RADIUS, WALL_RADIUS = 15, 11, 2.0, 2.0
WALLS = (((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506)))
T_PARTS = (((-60.0, 30.0), (60.0, 30.0), (60.0, 0.0), (-60.0, 0.0)),
           ((-15.0, 30.0), (-15.0, 120.0), (15.0, 120.0), (15.0, 30.0)))


def light(color):
    """pymunk's debug-draw fill: 1.2x the colour, capped at 255."""
    return tuple(int(min(1.2 * c, 255.0)) for c in color)


def t_corners(pose):
    """(n, 3) poses (x, y, angle) -> (n, 2 parts, 4, 2) T corners in canvas pixels, rounded."""
    c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    parts = torch.tensor(T_PARTS, dtype=pose.dtype, device=pose.device)
    x = pose[:, None, None, 0] + c[:, None, None] * parts[..., 0] - s[:, None, None] * parts[..., 1]
    y = pose[:, None, None, 1] + s[:, None, None] * parts[..., 0] + c[:, None, None] * parts[..., 1]
    return torch.stack([x, y], -1).round()


def inside_quads(corners, px, py):
    """(n, k, 4, 2) convex quads -> (n, H, W) bool: the pixel lies in any of them, edges included."""
    a = corners
    b = torch.roll(corners, -1, dims=2)
    cross = ((b[..., 0] - a[..., 0])[..., None, None] * (py - a[..., 1, None, None])
             - (b[..., 1] - a[..., 1])[..., None, None] * (px - a[..., 0, None, None]))
    inside = (cross >= 0).all(2) | (cross <= 0).all(2)
    return inside.any(1)


def near_segments(a, b, px, py, radius):
    """(n, k, 2) segment ends -> (n, H, W) bool: within `radius` of any of them."""
    d = b - a
    length2 = (d ** 2).sum(-1).clamp_min(1e-9)
    t = (((px - a[..., 0, None, None]) * d[..., 0, None, None]
          + (py - a[..., 1, None, None]) * d[..., 1, None, None]) / length2[..., None, None]).clamp(0, 1)
    dx = px - (a[..., 0, None, None] + t * d[..., 0, None, None])
    dy = py - (a[..., 1, None, None] + t * d[..., 1, None, None])
    return ((dx ** 2 + dy ** 2) <= radius ** 2).any(1)


def paint(canvas, mask, color):
    """canvas (n, 3, H, W) uint8, mask (n, H, W): fill the masked pixels with `color`."""
    col = torch.tensor(color, dtype=torch.uint8, device=canvas.device)[None, :, None, None]
    return torch.where(mask[:, None], col, canvas)


class PushTRenderer:
    """rows (n, 7) -> (n, 3, size, size) uint8 frames. The background (the goal T and the
    walls) is drawn once; every frame adds the block and the agent."""

    def __init__(self, size=224, device="cpu", chunk=32):
        self.size, self.device, self.chunk = int(size), torch.device(device), int(chunk)
        grid = torch.arange(WINDOW, dtype=torch.float32, device=self.device)
        self.py, self.px = torch.meshgrid(grid, grid, indexing="ij")
        canvas = torch.full((1, 3, WINDOW, WINDOW), 255, dtype=torch.uint8, device=self.device)
        goal = torch.tensor([GOAL_POSE], device=self.device)
        canvas = paint(canvas, inside_quads(t_corners(goal), self.px, self.py), GOAL)
        walls = torch.tensor(WALLS, dtype=torch.float32, device=self.device)[None]
        canvas = paint(canvas, near_segments(walls[:, :, 0], walls[:, :, 1], self.px, self.py, WALL_RADIUS), WALL)
        self.background = canvas

    def _canvas(self, rows):
        n = len(rows)
        canvas = self.background.expand(n, -1, -1, -1)
        corners = t_corners(rows[:, 2:5])
        canvas = paint(canvas, inside_quads(corners, self.px, self.py), light(BLOCK))
        edges_a = corners.reshape(n, 8, 2)
        edges_b = torch.roll(corners, -1, dims=2).reshape(n, 8, 2)
        canvas = paint(canvas, near_segments(edges_a, edges_b, self.px, self.py, EDGE_RADIUS), BLOCK)
        centre = rows[:, :2].round()
        d2 = (self.px - centre[:, 0, None, None]) ** 2 + (self.py - centre[:, 1, None, None]) ** 2
        canvas = paint(canvas, d2 <= AGENT_RADIUS ** 2, AGENT)
        return paint(canvas, d2 <= AGENT_INNER ** 2, light(AGENT))

    @torch.no_grad()
    def __call__(self, rows):
        rows = rows.to(self.device, torch.float32).reshape(-1, rows.shape[-1])
        out = []
        for part in rows.split(self.chunk):
            canvas = self._canvas(part).float()
            if self.size != WINDOW:
                canvas = F.interpolate(canvas, size=(self.size, self.size), mode="bilinear",
                                       align_corners=False, antialias=False)
            out.append(canvas.round().clamp(0, 255).to(torch.uint8))
        return torch.cat(out) if out else torch.zeros(0, 3, self.size, self.size, dtype=torch.uint8,
                                                     device=self.device)
