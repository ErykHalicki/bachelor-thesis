"""The erykstyle look for the project's web pages (the rollout stream page, the agent GUI):
the paper figures' palette (~/projects/paper-figures, erykstyle.py) on white, black outlines,
a hard black drop shadow, Roboto Mono (vendored in external/, OFL).

Only the palette's colours are used, plus black ink. Lavender is too pale to read as a line
on white, so chart series are green, pink and ink, solid and then dashed and dotted.
"""

LAVENDER, PINK, GREEN = "#E2DFFE", "#DC98AC", "#6B855A"
LAVENDER_TINT, PINK_TINT, GREEN_TINT = "#F0EFFE", "#EECCD6", "#B5C2AC"
INK, GRID = "#111111", "#D8D8D8"

# (stroke, uPlot dash) per series, in order
SERIES = [(c, d) for d in (None, [6, 3], [2, 3]) for c in (GREEN, PINK, INK)]

CSS = f"""
@font-face {{ font-family: "Roboto Mono"; src: url("/external/RobotoMono-Regular.ttf") format("truetype"); font-weight: 400; }}
@font-face {{ font-family: "Roboto Mono"; src: url("/external/RobotoMono-Medium.ttf") format("truetype"); font-weight: 500 800; }}
:root {{
  color-scheme: light;
  --ink: {INK}; --grid: {GRID};
  --lavender: {LAVENDER}; --pink: {PINK}; --green: {GREEN};
  --lavender-tint: {LAVENDER_TINT}; --pink-tint: {PINK_TINT}; --green-tint: {GREEN_TINT};
}}
body {{ margin: 0; padding: 16px; background: #fff; color: var(--ink);
       font: 12px/1.45 "Roboto Mono", ui-monospace, Menlo, monospace; }}
.card {{ background: #fff; border: 1.2px solid var(--ink); border-radius: 6px;
        box-shadow: 3px 3px 0 var(--ink); padding: 10px 12px; }}
h1, h2, h3 {{ margin: 0 0 8px; font-weight: 600; }}
h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
button {{ font: inherit; color: var(--ink); background: var(--green-tint); border: 1.2px solid var(--ink);
         border-radius: 5px; box-shadow: 2px 2px 0 var(--ink); padding: 5px 10px; cursor: pointer; }}
button:active:not(:disabled) {{ transform: translate(2px, 2px); box-shadow: none; }}
button.primary {{ background: var(--green); color: #fff; }}
button.danger {{ background: var(--pink); }}
button.quiet {{ background: #fff; }}
button:disabled {{ opacity: .4; cursor: default; }}
input, select, textarea {{ font: inherit; color: var(--ink); background: #fff; border: 1.2px solid var(--ink);
                          border-radius: 4px; padding: 4px 6px; box-sizing: border-box; }}
input:focus, select:focus, textarea:focus {{ outline: 2px solid var(--lavender); }}
img {{ border: 1.2px solid var(--ink); border-radius: 4px; background: #fff; }}
.note {{ color: #555; }}
.dot {{ width: 10px; height: 10px; border-radius: 50%; border: 1.2px solid var(--ink); display: inline-block;
       background: #fff; vertical-align: middle; }}
.dot.ok {{ background: var(--green); }}
.dot.bad {{ background: var(--pink); }}
.chart {{ background: #fff; border: 1.2px solid var(--ink); border-radius: 6px; box-shadow: 3px 3px 0 var(--ink);
         padding: 6px 8px; }}
.uplot, .u-wrap {{ width: 100% !important; }}
.u-title {{ font-size: 12px; font-weight: 600; }}
.u-legend {{ font-size: 11px; }}
.u-legend .u-marker {{ width: 10px; height: 3px; border-radius: 0; }}
"""

# uPlot axis colours, as the page's javascript wants them
AXIS = {"stroke": INK, "grid": {"stroke": GRID}, "ticks": {"stroke": GRID}}
