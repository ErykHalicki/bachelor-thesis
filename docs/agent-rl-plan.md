# Code-writing robot agent that learns from its own practice: plan

**Changed 2026-12-23:** the learned value function is dropped as the reward (results under Value model). The plan is now to learn from dense written feedback on the agent's own episodes, by self-distillation (see Learning from practice).

## Question

Can a local VLM that controls a robot by writing code improve from its own practice on the real robot, when the only learning signal is its own written feedback on each episode? The method can't use a simulator's success signal, rewards written by hand, or identical resets.

We compare agents on the same tasks and harness:
- the base local model,
- a frontier model over an API,
- the local model after practice.

## Contribution

Self-distillation from hindsight feedback for a code-writing robot agent, practising on the real arm. One model acts, reflects and teaches. There is no reward function, critic, simulator state or simulated twin. Human verdicts are kept for evaluation only.

In a literature search on 2026-12-23, every system found that post-trains a code- or tool-calling robot agent does its RL or distillation in simulation. The feedback-distillation methods found (SDPO, RESD, HinT-SD) are tested on text tasks. The new parts are long multi-turn episodes, feedback grounded in images and robot measurements, and practice on a real arm.

## Harness

A long-lived **harness server**, one per robot: on zima for the real arm, on the Mac or eryk-pc for Genesis. It's a server rather than a library for three reasons:
- the robot connection has to persist, since the follower homes whenever it connects;
- the code namespace has to persist between calls;
- every client's sessions should be recorded the same way.

**The server holds:**
- the robot connection, and a control thread that executes the trajectories code queues. When idle, it keeps sending the hold target at fps, to a real arm and a sim alike;
- the subprocess namespace (see Agent);
- the recorder, which records each episode from `start_episode` to its end (see Time).

**API.** `experiments/agent/api.py` is the exact contract: every session method, what the model's code can call, the system prompt and the tool schema. An episode goes:

1. `open_dataset(repo_id)`: the client picks the LeRobot dataset to record into.
2. `start_episode(directive, goals, seed, hardware_notes, player)`: a sim resets its scene; the real arm homes, and the client makes sure the scene is ready first. It returns the system prompt, the tool schema and the first user message.
3. `execute_code(...)`, once per model call.
4. The episode ends when the model calls `done()` or the client calls `end_episode`. Recording stops, the arm homes, and the episode waits unsaved.
5. `finish_episode(verdict)` saves it, or `discard_episode()` drops it. The verdict comes from the client, and the model never sees it.

Three kinds of session, one client each at a time: `agent` plays the episode, `control` can interrupt, capture goals, pose the arm and judge while a call runs, and `watch` only looks. Transport is the repo's msgpack-over-TCP layer (`utils/wire.py`).

**Clients:**

| User | Client |
|---|---|
| Qwen / frontier API | The agent loop: `experiments/agent/runner.py` calls the model and the server, handles the nudge and the token budget, and loops over episodes |
| A person running episodes | The evaluation GUI (`experiments/agent/gui.py`, started by `scripts/agent/run_evaluation_gui.sh`): sets the servers, dataset, model, directive and goal images, shows the episode live and asks for the verdict |
| Claude Code | An MCP server exposing `start_episode`, `execute_code` and `end_episode` as tools. MCP results carry images, so `show()` views reach Claude directly |
| A person writing code | A REPL: type code, see output; `show()` images open in a window or on the camera stream page |

Claude Code sessions are recorded like any other client's. Claude's hidden reasoning isn't available, so it isn't captured.

## Agent

- **One tool: `execute_code(intent, code)`.** `intent` comes first and is required: four labelled lines, Check (did the last call work), State (the object and what it touches), Goal (the change this call makes) and Motion (what the code does). The model calls the tool through the OpenAI-compatible tool-calling API; llama.cpp needs `--jinja`.
- **The code runs in a namespace that persists across calls within an episode.** `NAMESPACE_DOC` in `api.py` is the full list, exactly as the model reads it. In short:
  - **State:** joints, gripper, end effector pose, velocity, torque and limits.
  - **Seeing:** camera frames, stereo depth and 3D points, camera intrinsics, and for calibrated cameras the pose and conversions between pixels and base-frame points.
  - **Finding objects by name:** `arm.locate` and `arm.segment` (SAM3).
  - **Moving:** joint moves, straight steps and moves to a pose, with IK that can leave some pose dimensions free; the gripper, with a grip force.
  - **Images and ending:** `show()`, `arm.annotate` and `done(success, summary)`.
  - numpy, OpenCV and SciPy are already imported.
- **What comes back after a call:**
  - whatever the code printed, plus any traceback;
  - a short status line (gripper, end effector pose, and the turns and context used against their limits);
  - the images it `show()`ed, downscaled, with a fixed number allowed per call;
  - if the call moved the arm or gripper, each camera's view as it ended (`agent.call_views`).

  Images go in a `user` message after the tool result. The first message has the directive, the arm's state, the hardware notes, any goal images and one view from each camera.
- **No endless looking:** after two calls in a row that leave the arm still, a call can't read a camera until it has moved the arm or gripper (`agent.max_still_calls`).
- **Turn rules:**
  - **A tool call that doesn't call `done()`:** its result goes back and the model continues, whatever the code did. Calls that only compute need nothing special.
  - **A text-only reply:** the model gets "The task isn't marked complete. Call `done()` when finished, otherwise continue." It counts as a turn.
  - **Too many text-only replies in a row (e.g. 3):** the episode ends as a failure.
  - **`done()`:** ends the episode.
- **Safety lives in the `arm` API.** It enforces joint limits, per-joint speed, and a workspace box checked by FK at every waypoint, and keep-out boxes no part of the arm may enter (`agent.keepout`, e.g. around the ZED mount). A violation raises before anything moves. Code runs in a subprocess with a wall-clock timeout per call, and the robot object itself is never exposed to it.
- **Context is append-only, with a token budget per episode.** The KV prefix cache is then always reused, and a whole episode is one sequence for training. Running out of budget ends the episode as a timeout.
- **Thinking tokens must not be edited.** Either keep them in the history or turn thinking off. Chat templates that strip earlier `<think>` blocks make the sequence the model was trained on differ from the one it generated.

**Directive and goal images.** The system prompt is the same for every episode and says nothing about the task, scene or rig. Clients get it from the harness with each `start_episode`, so the prompt sent and the prompt recorded can't drift. Everything task-specific is in the first user message: a required text directive (stored as the episode's LeRobot task) and, optionally, an ordered list of labelled goal images, which the directive explains. Each episode's outcome is LeRobot's own `next.success` on its last frame: a sim's own check, or the verdict a person gives in the GUI or the runner's terminal. It stays empty when nobody is asked.

**Calibrated cameras.** A camera whose pose has been measured (`agent.camera_poses`, written by the calibration tools) gives base-frame points and pixel conversions. The wrist camera's pose comes from its mount and the arm's joints. The model is told these positions are rough and to close the loop by looking. The risk is a knocked camera: its pose is then silently wrong until it's calibrated again.

**Hardware notes.** Each embodiment config has a `hardware_notes` block: where the cameras sit and point, what the arm can't reach, and how it behaves. It goes in each episode's first message, not the system prompt, so the model doesn't spend tokens working out the rig. `start_episode(..., hardware_notes=)` replaces it for one episode.

## Time

- **On the real arm every tick is recorded, thinking included (2026-12-12).** The scene doesn't stop while the model thinks: a weak grasp slips, a dynamic scene moves. So the dataset is the episode as it happened, one frame per control tick. `agent.record_thinking` sets it; by default it is on for the real arm and off for Genesis, which freezes while the model thinks and records only motion ticks (stepping it through the thinking kept the RTX 2060 41% busy per harness, for a proof of concept that doesn't need it). Either way of recording loads the same: without thinking frames a thinking span is just empty.
- **The transcript separates thinking from robot time.** Its rows mark both kinds of span: a call's frames run from its assistant row to its tool row, and the frames between a tool row and the next assistant row are thinking. Keeping only the call spans gives robot time, the control ticks that execute a motion, gripper move or `wait`.
- **The model isn't told about time:** `arm.state()` and the status line carry none.

## Data: transcripts live in the LeRobot dataset

- **Every episode is recorded as a LeRobot dataset,** from `start_episode` to its end: every control tick with `record_thinking` (the real arm), only motion ticks without it (Genesis).
- **The transcript goes in the `language_events` column.** Each event is stored on the next frame after it fired, so its frame is when it happened. A call's robot time is the frame gap between its assistant row (the model's call) and its tool row (the harness's result); the thinking before it is the gap from the previous tool row. Each tool row also logs wall-clock `elapsed_s` and `think_s`, the only record of thinking time when thinking isn't recorded. The `execute_code` schema goes in `meta/info.json["tools"]`. Goal images are stored in `views/` with the first observation.
- **Every image the model got is stored as the JPEG it was sent** (`views/<hash>.jpg`), and the transcript refers to it by path.
- **The live recorder didn't accept `language_events`** (it dropped them), so our lerobot fork now keeps the rows at record time.

## Value model (dropped as the reward, 2026-12-23)

**Results.** `run=value_oxe` (wandb gxs2ylpk) was stopped at step 143.6k.
- **Held-out Open-X episodes:** VOC, the rank correlation between value and time, was flat at 0.70–0.77 from step 50k to 88k. On four episodes over 60 s it was 0.82, 0.80, 0.22 and 0.00.
- **A successful real rollout** (Opus 5.5, episode 3, moving frames only, step 138k): the value fell as the task was completed.

  | Goal shown | VOC |
  |---|---|
  | the goal photos the agent was given | −0.72 |
  | the `zed_left` goal photo only | −0.80 |
  | the episode's own last frame | +0.62 |
  | a black image | −0.05 |

- **Likely reasons:** a hindsight goal is one exact frame, so arm pose and framing count as much as the objects do, and the B601 isn't in the training data. This is one episode, and it doesn't separate the two.

The design, for reference:

- **V(s, g) = robot seconds from s to the goal g** (frames / fps). Inputs are camera images plus joints; the goal is an image. V doesn't see the transcript.
- **Trained by hindsight relabeling on every recorded trajectory:**
  - scripted Genesis demos and teleop data can give it coverage from the start, though that isn't required;
  - agent rollouts are added as they come in.

  No reward labels.
- **The objective is TRL** (Transitive RL, Park et al., ICLR 2026, arXiv 2510.22512). It learns V(s, g) = γ^d(s, g) from a triangle inequality instead of TD or Monte Carlo:
  - sample a trajectory and indices i ≤ k ≤ j, so the subgoal s_k always comes from the same trajectory;
  - regress V(s_i, s_j) toward V̄(s_i, s_k)·V̄(s_k, s_j) with an expectile loss (BCE), using a target network, and γ^(j−i) as the base case when j − i ≤ 1;
  - weight each pair by 1/(1 + log_γ V)^λ, so that short segments are learned first.

  Robot seconds to the goal are log_γ V / fps. The expectile max over in-trajectory subgoals learns the fastest route the data shows rather than the average one. That matters because recorded robot time still reflects how efficiently the collecting agent moved. TRL's divide-and-conquer backup also suits long episodes at control rate. We use V(s, g), not TRL's Q(s, a, g), because the action is a block of code.
- **It's a GenericModel config:** `configs/algorithm/gc_trl.yaml`, the `trl` loss in `algorithms/rl_losses.py` with hindsight goals and `between` waypoints from `datasets/samples.py`. `configs/algorithm/observation/{b601,oxe}.yaml` say what a state and a goal are. `run=value_oxe` trains it on the Open-X conversions through the mixture backend, which serves any LeRobot v3 datasets on one step clock with sampled rows, so B601 data can join as more members.

## Learning from practice

RESD (Reflection-Enhanced Self-Distillation, arXiv 2605.12741) applied to the robot agent. Steps 1 and 2 are built, step 3 isn't. Qwen plays every role:

1. **Practise:** run an episode with the current weights.
2. **Reflect:** Qwen rereads the whole episode (images, tool results, timing, how it ended). It doesn't see the human verdict. In one reply it writes its own verdict (success, failure or unsure) and feedback on the calls worth changing. This is the judge, `experiments/agent/judge.py`. Its output is saved in a `judge` row on the episode's last frame, never in `next.success`, which holds only the human's or the simulator's verdict.
3. **Distil:** at each call that got feedback, train the model without the feedback to match the same model with the feedback in context. The target is the token distribution over the call the agent actually made.
4. Repeat.

- **Practising alone:** with `--no-ask` (runner) or "ask me for the verdict" off (GUI), nobody is asked for a verdict and the next episode starts by itself. Nothing resets the scene yet.
- **Every episode gets feedback, successes included,** since a call that worked can still be made faster or safer. Calls that need no change get no feedback and no loss.
- **No playbook to start with.** RESD also keeps a list of lessons that carry across episodes. We start with per-call feedback only and add a playbook if that isn't enough. In RESD's ablation, dropping it cost accuracy (per-test-case mean@4 from 76.95 to 60.65 on Manufactoria, 78.98 to 77.42 on FiNER) but still beat plain SDPO (37.66 and 71.27).
- **What feedback says:** whether the call worked, why (the root cause), and what to do instead, as in RESD's reflection prompt. It is written in hindsight and may use anything in the episode, later results included.
- **Why not outcome reward alone:** a real episode takes minutes and gives one bit. In simulation, CaPtain's GRPO baseline without its per-call critic ended below its SFT starting point.
- **Why reflect instead of using raw feedback:** RESD found that plain SDPO degrades with one rollout per prompt, and that reflections and a playbook recover it.
- **Differences from RESD:** no success/failure branch, no cache of solutions (scenes don't repeat), and no playbook for now.
- **Main assumption, to check first:** Qwen writes a better call when it has the feedback. It can only learn from mistakes it can recognise afterwards, so a misread image becomes a wrong lesson. Reflections should lean on tool results, gripper state and arm pose.
- **Baselines:** the base model, and outcome-only RL on the same episodes.
- **Log-probs have a noise floor of about 0.06 nats per token.** The model sends each token to its top 8 of 256 experts at every layer, and many tokens sit near that cutoff, so any small difference between two passes changes some routes. This is the model, not a bug, and we don't freeze routing. The gap between teacher and student has to stand out above this floor.

## Models and compute

- **Base model:** Qwen4-35B-A3B, about 55B parameters total including its n-gram table.
  - Serving and training use the same file: Unsloth's UD-Q4_K_XL GGUF (24.7 GB of weights, an 11.5 GB n-gram table and a 0.9 GB vision projector). A trained adapter then drops straight onto the served model.
  - On eryk-pc llama.cpp serves it, with the layers that don't fit on the V100 in system RAM.
- **Training:** LoRA through Unsloth on that GGUF. The hardware measurements and Unsloth setup are in `agent-training-plan.md`.
  - **eryk-pc:** the V100 runs every layer. Gradient checkpoints and the layers that don't fit share the V100, pinned RAM and the disk, planned from the longest episode. The RTX 2060 holds the vision tower and the output head. About 500 tokens/s, linear in length, on episodes up to 24k tokens.
  - **One 80 GB card** (a rented A100): everything on the GPU, about 3,400 tokens/s, episodes up to 65k tokens.
  - **Episode length is unresolved:** the runner allows 65,536 context tokens per episode by default, but eryk-pc trains at most 24k. Practice needs a smaller budget or the 80 GB card.
  - **A Slurm node with V100s** takes the eryk-pc placement. Not run yet.
  - **Backprop always covers the whole episode.** Episodes are never truncated or chunked to save compute. Long episodes are a memory-placement problem.
  - **The LoRA follows Unsloth's Qwen4 recipe:** rank 16 on the attention and Gated DeltaNet projections, 14.3M parameters. The experts, vision tower and n-gram table stay frozen. LoRA on the experts as well ("LoRA Without Regret" argues for MLP coverage) is an option, off by default: it adds 942M parameters and 9.4 GiB.
  - **Precision:** fp16 on the V100, bf16 on newer cards. The expert routers score in fp32, as llama.cpp's do.
- **Serving trained models:** keep the adapter unmerged with llama.cpp `--lora` on the quantized base. Merging and re-quantizing to Q4 can wipe out small RL updates. Unsloth's exporter writes the GGUF LoRA.
- **Fallback:** Guava-style SFT + RL on a 4–9B model that fits on one V100.

## Code layout

| Piece | Where |
|---|---|
| Agent as a trainable policy: chat template, token log-probs, LoRA, update rules | `algorithms/vlm_agent.py`, `vlm_objectives.py`, `vlm_backends/` |
| Recorded episodes as chats | `datasets/agent_transcripts.py` |
| Value model (dropped as the reward) | `configs/algorithm/gc_trl.yaml` (GenericModel) |
| URDF kinematics chain | `utils/kinematics.py` |
| Generic subprocess Python runner | `utils/sandbox.py` |
| Harness contract: session API, system prompt, namespace doc, tool schema | `experiments/agent/api.py` |
| Harness server, `arm` API, control thread and recording | `experiments/agent/server.py`, `arm.py`, `controller.py`, launched through `main.py` with a run config |
| Policy update task and advantage estimators | `experiments/agent/finetune.py`, `advantages.py` |
| Agent runner (Qwen / frontier loop) | `experiments/agent/runner.py`; `scripts/slurm/local/agent_eval.sbatch` starts llama-server, one harness per task and the runners; `agent_servers.sbatch` starts eryk-pc's side of a real-arm session |
| Evaluation GUI | `experiments/agent/gui.py`, `gui_page.py` |
| Judge: verdict and per-call feedback on an ended episode | `experiments/agent/judge.py`; `scripts/agent_judge.py` runs it on recorded episodes |
| The distillation step of the practice loop, not built yet | `experiments/agent/` |
| MCP client for Claude Code; REPL for people | `scripts/agent_mcp.py`, `scripts/agent_repl.py` |
| Robots, Genesis scenes, goal images | `envs` (plus an `effectors:` block in the embodiment configs) |

`effectors:` gives each arm its URDF, base and tool link, the map from URDF joints to action keys, its gripper and its workspace. It's popped off the embodiment config before lerobot decodes the robot. There is one arm for now, and the format leaves room for a second arm or a humanoid.

## Steps

1. **Harness:** done. The GUI, the Qwen runner, Claude Code and the REPL all drive the same server, on Genesis and on the real arm.
2. **Benchmark Qwen4-35B (base model) on the real arm:** started. As of 2026-12-23 there are 18 Qwen episodes with a human verdict, 4 of them successes, across different tasks and harness versions. A fixed task suite is still needed.
3. **Fine-tuning pipeline** (`agent-training-plan.md`): built and timed on eryk-pc and on a rented A100.
4. **Test the main assumption** on recorded Qwen episodes: does the model write a better call when it's given feedback on the one it made?
5. **Build the practice loop:** the judge writes the reflection (built, 2026-12-23); the distillation loss on whole episodes comes next.

## Related work to cite

Each line gives what the work does and how this project differs.

- **Learning from written feedback:**
  - SDPO (arXiv 2601.20802): distils a model toward itself with feedback in context;
  - RESD (arXiv 2605.12741): adds reflections and a playbook, on single-answer text tasks. Our starting point;
  - HinT-SD (arXiv 2605.17873): reads the whole trajectory and distils only the calls that caused a failure. The closest algorithm, on text agents.
- **Code and tool-calling agents for manipulation:**
  - CaPtain (arXiv 2610.40799): SFT, then RL with a critic that reads simulator state and credits each call. It runs on two real arms after fine-tuning in simulated twins. The closest system;
  - AgenticRoboRL (arXiv 2610.28589) and Robo-MOPD (arXiv 2611.30997): outcome RL, and distillation from specialist models, both in simulation;
  - Code as Policies, CaP-X/CaP-RL, Make Code as Policy Great Again;
  - Guava and RoboHarness-RL: GRPO with the simulator's success signal;
  - PEAR (Tang et al., arXiv 2611.18562): critic-free GRPO with the simulator's success signal on a 27B reasoning model that writes the next end-effector pose as text, trained only in simulation (LIBERO, RoboDojo) and transferred zero-shot to a real dual-arm robot (18/30). We need neither a success signal nor identical resets, so we can train on the real arm. PEAR's algorithm details come from a summary of its blog and still need checking against the paper;
  - Experience-time Scaling and the Dawn of Post-weight Robotics (2026, blog post for now, paper expected; https://experience-time-scaling.github.io/): GPT-6 Astra keeps its weights frozen while an outer agent edits a Python skill library and markdown notes between practice rounds. RoboDojo rises from 22.5% to 99.26%, with staged practice and a binary per-stage check that may read privileged simulator state. Every result appears to be in simulation: the simulator gives the success verdict, and a learned value function is named for real hardware but not tried. We update the weights instead, from practice on the real arm. The blog's numbers still need checking against the paper;
  - VoLo and PAT: a VLM orchestrating VLAs.
- **Critic-based RL on language agents:** MiRA (goal-conditioned critics for web agents), AgentPRM, DigiRL / Digi-Q, ArCHer. These critics are trained on returns from task rewards. DigiRL, Digi-Q and ArCHer are cited from memory and still need checking.
- **Autonomous practice on real robots:** FIND (arXiv 2609.32069) trains a residual policy on a frozen VLA, with a VLM picking tasks and judging success.
- **Value or reward learning for real-robot VLAs:** DistAL, Learning from Hindsight, RL Token, ALOE.
- **Goal-conditioned critics:** HER, Actionable Models, ViNG/RECON, contrastive RL, QRL, HILP, HIQL, TRL (the objective of the value model we dropped).
- **Quantized and low-rank fine-tuning:** QLoRA, LoRA Without Regret.

## Out of scope for now

- Diffusion subgoal tools
- A tool library that grows across episodes
- Multiple arms
- Whole-body IK
