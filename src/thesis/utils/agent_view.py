"""Drawing an agent episode as the cameras beside a scrolling transcript: the text styles,
the font, the image rows set into the text, and the glyph cache, for the recorded videos
(scripts/agent_video.py)."""

import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAM_W, CAM_H = 672, 376
PANEL_W = 800
FONT_SIZE = 14
LINE_H = 19
MARGIN = 12
TASK_LINES, GOAL_ROWS = 4, 6
COLORS = {"reasoning": "#9A9A9A", "content": "#FFFFFF", "code": "#E2DFFE", "output": "#B5C2AC",
          "error": "#DC98AC", "rule": "#6B855A", "task": "#FFFFFF", "dim": "#6E6E6E"}
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
RESULT_LINES = 14
VIEW_W, VIEW_ROWS, VIEW_GAP, VIEW_ZOOM = 340, 9, 10, 2.0


def load_font(size=FONT_SIZE):
    for path in (Path.home() / "projects/paper-figures/fonts").glob("RobotoMono*Regular*.ttf"):
        return ImageFont.truetype(str(path), size)
    for path in ("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def split_reasoning(content):
    content = content or ""
    if THINK_CLOSE in content:
        head, tail = content.split(THINK_CLOSE, 1)
        return head.split(THINK_OPEN, 1)[-1].strip("\n"), tail.strip("\n")
    return "", content.strip("\n")


def call_code(tool_calls):
    parts = []
    for call in tool_calls or []:
        call = json.loads(call) if isinstance(call, str) else call
        args = call.get("function", {}).get("arguments", "")
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
            if isinstance(parsed, dict):
                intent = (parsed.get("intent") or "").strip()
                code = parsed.get("code", json.dumps(parsed))
                parts.append("".join(f"# {line}\n" for line in intent.splitlines()) + code if intent else code)
            else:
                parts.append(str(parsed))
        except json.JSONDecodeError:
            parts.append(str(args))
    return "\n".join(parts)


def parse_result(content):
    try:
        result = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        result = {"output": str(content)}
    return result if isinstance(result, dict) else {"output": str(result)}


def result_chunks(result):
    """[(style, text)] for one execute_code result: its output (cut to RESULT_LINES), the
    tail of its error, or a note that it printed nothing."""
    chunks = []
    output = (result.get("output") or "").rstrip("\n")
    if output:
        lines = output.split("\n")
        if len(lines) > RESULT_LINES:
            lines = lines[:RESULT_LINES] + [f"... {len(lines) - RESULT_LINES} more lines"]
        chunks.append(("output", "\n".join(lines)))
    error = (result.get("error") or "").rstrip("\n")
    if error:
        chunks.append(("error", "\n".join(error.split("\n")[-6:])))
    if not chunks:
        chunks.append(("dim", "(no output)"))
    return chunks


class Views:
    """A row of labelled images inside the text, at most `rows` text lines tall. Each view is
    (label, source, (width, height)): `source()` gives the pixels, and is not called until the
    row is first drawn."""

    def __init__(self, views, font, rows=VIEW_ROWS):
        self.views, self.font = views, font
        self.slot = min(VIEW_W, (PANEL_W - 2 * MARGIN - VIEW_GAP * (len(views) - 1)) // len(views))
        self.sizes = []
        for _, _, (w, h) in views:
            scale = min(self.slot / w, rows * LINE_H / h, VIEW_ZOOM)
            self.sizes.append((max(1, round(w * scale)), max(1, round(h * scale))))
        self.rows = 2 + -(-max(h for _, h in self.sizes) // LINE_H)
        self.pixels = None

    def strip(self, k):
        if self.pixels is None:
            canvas = Image.new("RGB", (PANEL_W - 2 * MARGIN, self.rows * LINE_H))
            draw = ImageDraw.Draw(canvas)
            cell, x = self.font.getlength("M"), 0
            chars = int(self.slot / cell)
            for (label, source, _), size in zip(self.views, self.sizes):
                label = label if len(label) <= chars else label[:chars - 1] + "…"
                draw.text((x, 0), label, font=self.font, fill=COLORS["rule"])
                canvas.paste(Image.fromarray(source()).resize(size, Image.LANCZOS), (x, LINE_H))
                draw.rectangle((x, LINE_H, x + size[0] - 1, LINE_H + size[1] - 1), outline=COLORS["dim"])
                x += max(size[0], round(len(label) * cell)) + VIEW_GAP
            self.pixels = np.asarray(canvas)
        return self.pixels[k * LINE_H:(k + 1) * LINE_H]


class Glyphs:
    """Monospace text drawn into a numpy image one character at a time, from a cache."""

    def __init__(self, font):
        self.font = font
        self.cell = font.getlength("M")
        self.columns = int((PANEL_W - 2 * MARGIN) / self.cell)
        self.cache = {}

    def glyph(self, char, style):
        key = (char, style)
        if key not in self.cache:
            mask = Image.new("L", (int(self.cell) + 2, LINE_H), 0)
            ImageDraw.Draw(mask).text((0, 0), char, font=self.font, fill=255)
            color = np.array([int(COLORS[style][i:i + 2], 16) for i in (1, 3, 5)], np.float32)
            self.cache[key] = (np.asarray(mask, np.float32)[:, :, None] / 255 * color).astype(np.uint8)
        return self.cache[key]

    def write(self, image, y, column, text, style):
        for n, char in enumerate(text):
            if char == " ":
                continue
            glyph = self.glyph(char, style)
            x = MARGIN + round((column + n) * self.cell)
            cell = image[y:y + LINE_H, x:x + glyph.shape[1]]
            np.maximum(cell, glyph[:cell.shape[0], :cell.shape[1]], out=cell)

    def wrap(self, text):
        """`text` as display lines [(piece, offset of the piece in text)]."""
        lines, offset = [], 0
        for raw in text.split("\n"):
            pieces = textwrap.wrap(raw, self.columns, replace_whitespace=False, drop_whitespace=False,
                                   break_long_words=True) or [""]
            for piece in pieces:
                lines.append((piece, offset))
                offset += len(piece)
            offset += 1
        return lines
