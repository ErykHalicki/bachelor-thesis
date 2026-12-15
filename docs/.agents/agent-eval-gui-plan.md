# Agent evaluation GUI: plan

Status: approved 2026-12-13 with the notes below folded in; built 2026-12-13 (experiments/agent/gui.py,
gui_page.py, claude_code.py; scripts/agent/run_evaluation_gui.sh). Differences from the plan: the watch feed
was already JPEG on the wire (only all cameras + state were new); the harness gained a `control` session
kind, since the wire serves one client per kind and the GUI must interrupt, capture and judge while the
`agent` session runs an episode; the budget line uses `|`, not `·`. Not yet run against a real harness:
Genesis needs a GPU job 3241 holds, and pose-by-hand (gripper compliance) needs a physical test.

`./src/thesis/scripts/agent/run_evaluation_gui.sh` starts the runner as a local web page and prints
its link. From the page you set the servers, the dataset, the directive and the goal
images, run episodes one at a time, judge them, and watch them live. Nothing in it knows about the
B601: cameras, state channels and abilities come from what the harness reports for its robot.

## Episode loop

1. Pick a dataset (repo id) and write a directive, optionally with goal images.
2. **Start**: the harness homes the arm, starts recording, and the model runs.
3. The episode ends (the model calls `done`, a limit is hit, or you press **Abort**).
   - The harness stops recording, holds the episode unsaved, and homes the arm.
   - After an abort the page asks: **save as failure**, **discard**, or **save without a verdict**.
4. The page asks **Success / Fail / Skip** (Skip saves no verdict). A robot that judges itself
   (`privileged.task_success`, Genesis) skips this step.
5. Reset the scene, then press **Next episode**. The directive and goals carry over until you change
   them. Or press **Stop**.

There is no episode count in the GUI. The command-line runner keeps `--episodes` / `--seeds` for
Slurm jobs, and asks Success / Fail / Skip in its own terminal.

## The page

Light erykstyle: white background, black outlines, hard black drop shadow, Roboto Mono,
lavender / pink / green only.

- **Servers**: harness and endpoint addresses, each with a dropdown of past ones and a reachable dot.
  It only checks them, never starts them.
- **Dataset**: a repo id field with a dropdown. The dropdown lists the datasets already in the harness
  machine's LeRobot cache, plus repo ids you used before. A new id creates a dataset; an existing one
  appends to it. You can switch only between episodes.
- **Directive**: a text box with a dropdown of past directives.
- **Goal images**: an ordered list. Add **any number**, in **any order**, each from:
  - a capture from any of the robot's cameras;
  - an uploaded file;
  - `render` from a camera, on a robot that provides `privileged.goal_image.<cam>`.

  Each has an editable tag, pre-filled from its source (e.g. "goal, seen from wrist_cam"). Items can
  be reordered and removed. **Pose by hand** (only on a robot that can, see below) makes the arm go
  limp, so you can move it into the goal pose and capture. Press it again to hold.
- **Model**: a backend and a model name, the name with a dropdown of past ones.
  - **llama.cpp**: the endpoint above (the Qwen4 server), model `qwen4`.
  - **OpenRouter**: one OpenAI-compatible API in front of many providers, at
    `https://openrouter.ai/api/v1`. You make a key at openrouter.ai/keys, buy credits, and send it as
    `Authorization: Bearer <key>`. Models are named `vendor/model`, e.g. `qwen/qwen3-vl-235b-a22b-instruct`.
    The key comes from env `OPENROUTER_API_KEY`, or `~/.config/thesis/openrouter_key` (mode 600). It is
    never written to the GUI's settings file. llama.cpp-only fields (`chat_template_kwargs`) are not
    sent; the effort goes as OpenRouter's `reasoning: {"effort": "xhigh"}` where the model has it. The
    camera images go to that provider.
  - **Claude Code**: for quick checks without the Qwen4 server.
    - The GUI starts the episode, then runs `claude -p` headless with this repo's MCP server
      (`scripts/agent_mcp.py --execute-only`, a new flag that serves `execute_code` alone).
    - Claude's own tools are off, and the harness's system prompt is passed as its system prompt.
    - The first message goes in as stream-json, with the images.
    - Its streamed output feeds the live view and `log_message`, like Qwen's.
    - Model: sonnet, opus or haiku, or a full id.
  - Every episode records which backend and model played it, so training can filter.
- **Advanced**: token budget, max turns, max text-only replies, max reply tokens, sampling.
- **Live**:
  - every camera of the robot;
  - the reasoning, reply, code and results streaming in, with shown images;
  - one chart per state channel group (position, velocity, torque on the B601), grouped by
    feature-name suffix as the rollout page does. A toggle hides them;
  - the current turn and tokens against their limits.
- **Session history**: one row per episode: repo id and episode index, directive, number of goals,
  how it ended, verdict, turns, context tokens, wall time.
- **Dataset**: the open dataset as a whole: repo id, path on the harness machine, episodes, frames,
  fps, and its features. Below that, every episode in it (index, task, frames, verdict, model),
  tinted lavender for this session's episodes and left white for earlier ones. The harness serves
  this as `dataset_info()`.

Remembered across sessions in `~/.config/thesis/agent_gui.json`: server addresses, directives, repo
ids, models, and the advanced settings.

## Harness changes (experiments/agent/server.py, api.py)

- **No console prompts.** The ENTER-to-reset prompt and the y/n judge go. The episode stays unsaved
  until the client calls `finish_episode(verdict)` with True / False / None (skip), or
  `discard_episode()`. A robot that judges itself saves at once. `agent.operator_reset`,
  `agent.judge: operator` and the console `prompt()` calls are removed.
- **Homing moves to the end.** The arm homes when an episode ends, so you reset the scene while it is
  out of the way. `start_episode` still homes it if it is elsewhere, e.g. after posing by hand.
- **Datasets by repo id.**
  - The harness starts with none open, and `start_episode` refuses until there is one.
  - `datasets()` lists the repo ids in its LeRobot cache.
  - `open_dataset(repo_id)` opens `HF_LEROBOT_HOME/<repo_id>`: it resumes an existing one after
    checking its features match the robot's (and refuses with the differences if not), and creates
    one otherwise.
  - `agent.record_root` and `agent.repo_id` are removed. `agent_eval.sbatch` passes repo ids
    through the runner instead.
- **Goals.**
  - `start_episode(directive, goals=[...])`, where each goal is `{"tag", "capture": id}`,
    `{"tag", "jpeg": bytes}` (upload) or `{"tag", "render": camera}`.
  - `capture(camera)` returns `{id, jpeg}`; the harness keeps the frame, so the recorded JPEG is the
    one you saw.
  - The model gets them first in the first message, each labelled `goal 1: <tag>`, ..., then the
    cameras. `goal_image` and `agent.goal_camera` are removed.
- **Pose by hand.** `pose_by_hand(True | False)`, between episodes only. True: the arm goes compliant
  and the controller follows its measured position. False: it holds where it is.
  The gripper goes limp too, so you can open and close it by hand: kp 0 and a little damping, like
  the joints. If its gearing turns out too stiff to back-drive that way, it is disabled instead
  (motor off, free-wheeling) and re-enabled at its measured opening. Tested with you at the rig.
- **What the robot reports.** The session's opening reply adds:
  - `provides` (keys and capabilities);
  - the state feature names;
  - every camera.

  `watch` returns all cameras as JPEG (it sends raw arrays now) plus the latest `observation.state`.
- **Budget line.** `execute_code(code, budget=None)`: the runner passes
  `turn 7 of at most 60 · context 12,340 of at most 32,768 tokens`. It is appended to the status
  line, so the model sees it and the transcript records it.
- **Joint speed stays 45 deg/s.**

## Gravity compensation into the LeRobot fork

`RebotB601Follower` gets `set_compliant(on)`.
- **On:** kp goes to 0 on the arm joints and the gripper, and the goal tracks the measured position.
- **Off:** the goal is set to the measured position and the configured gains are restored.

The follower already feeds gravity torque forward on every command, so this is the only missing
piece. `scripts/b601/gravity_compensation.py` calls it instead of its own gain logic (done
2026-12-13: its `hold` mode is the fork's `compliant_kp`/`compliant_kd`; its `joints` subset was
dropped, since set_compliant floats the whole arm).
`thesis.envs.robots.provides` declares `control.compliant` for a robot that has `set_compliant`; the
GUI shows **Pose by hand** only then.

## Model and prompt

- The runner always sends `reasoning_effort: low` (xhigh before 2026-12-14) (the Qwen4 template's own setting, a line at the
  top of the system prompt). `configs/algorithm/vlm_agent_qwen4_35b.yaml` gets the same template
  kwarg, so training renders the same prompt.
- `agent_servers.sbatch`: the hard thinking cutoff (`THINK`) goes from 4096 to 16384.
- System prompt adds: the status line shows the turn and context used against their limits; those
  are ceilings, not targets, and finishing in fewer turns is better.

## Code layout

- `experiments/agent/gui.py`: the web server and episode loop. It reuses `runner.run_episode`,
  `ChatClient` and the `utils/stream` server and chart panels.
- `utils/stream/page.py`: restyled light. It is shared with the rollout page, so that page changes
  too.
- `scripts/agent/run_evaluation_gui.sh`: starts the GUI and prints its link. Listed in
  `scripts/README.md`.
- `debug/agent_live.py` (the OpenCV viewer) is deleted. Its job, including following an
  `agent_eval.sbatch` job over ssh, moves to a watch-only mode of the page.
- Tests: the harness's new session methods against Genesis-free fakes, the GUI's loop against fake
  harness and endpoint, and `set_compliant` against the fork's mock bus if it has one.

## Done already

The 2 episodes from 2026-12-12 moved to the cache as `local/agent_real_20261212`.
