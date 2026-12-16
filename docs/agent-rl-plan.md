# Code-writing robot agent with goal-conditioned RL: plan

## Question

Can RL improve a local VLM that controls a robot by writing code, on goal-image tasks, when the only reward is a learned value function? The method has to work on the real robot, so it can't use a simulator's success signal, rewards written by hand, or identical resets.

We compare agents on the same tasks and harness:
- the base local model,
- a frontier model over an API,
- the local model after RL.

## Contribution

RL fine-tuning of a robot agent with no hand-engineered reward. The only learning signal is a goal-conditioned value, learned by hindsight relabeling from unlabeled robot data. There are no success labels, no reward function, and no simulator.

Current RL fine-tuning of VLM and VLA agents for robots always has a reward from somewhere:
- the simulator's success check (Guava, RoboHarness-RL),
- a person giving +1 (RL Token),
- sparse task rewards (ALOE),
- distance in an embedding space (DistAL).

Hindsight-relabeled goal-conditioned critics themselves aren't new (Actionable Models, ViNG/RECON, contrastive RL, QRL). They haven't been used as the sole reward for fine-tuning a pretrained VLM agent.

## Harness

A long-lived **harness server**, one per robot: on zima for the real arm, on the Mac or eryk-pc for Genesis. It's a server rather than a library for three reasons:
- the robot connection has to persist, since the follower homes whenever it connects;
- the code namespace has to persist between calls;
- every client's sessions should be recorded the same way.

**The server holds:**
- the robot connection, and a control thread that executes the trajectories code queues. When idle, it keeps sending the hold target at fps, to a real arm and a sim alike;
- the subprocess namespace (see Agent);
- the recorder, which records every control tick from `start_episode` to the episode's end, the model's thinking included.

**API:**

```
start_episode(directive, goal_image?) -> the system prompt and tool schema to send, then the first user message (directive, state, camera notes, goal image if any, camera views)
                                     sim: resets the scene; real: waits for the operator's reset
execute_code(code)                -> {output, traceback, status, images}
end_episode(success?)             -> saves the episode
stop()                            -> halts motion immediately (also Ctrl-C / a key on the server)
```

One client at a time holds a lock on it. Transport is the repo's msgpack-over-TCP layer (`utils/wire.py`, as in `envs/remote.py`).

**Clients:**

| User | Client |
|---|---|
| Qwen / frontier API | The agent loop: `experiments/agent/runner.py` calls the model and the server, handles the nudge and the token budget, and loops over episodes |
| Claude Code | An MCP server exposing `start_episode`, `execute_code` and `end_episode` as tools. MCP results carry images, so `show()` views reach Claude directly |
| A person | A REPL: type code, see output; `show()` images open in a window or on the camera stream page |

Claude Code sessions are recorded like any other client's. Only the code and results are captured, not Claude's reasoning.

## Agent

- **One tool: `execute_code(code)`.** The model calls it through the OpenAI-compatible tool-calling API.
  - llama.cpp needs `--jinja`; vLLM needs `--enable-auto-tool-choice --tool-call-parser hermes`.
- **The code runs in a namespace that persists across calls within an episode.** It contains:

  ```python
  arm.state()                     # joints, gripper opening, end effector pose (nothing about time)
  arm.velocity() / arm.torque()   # per-joint velocity and torque, when the motors report them
  arm.limits()                    # joint limits, workspace box, max joint speed
  arm.camera(name)                # latest frame as numpy, for the code to process
  arm.depth(name) / arm.points(name, frame)   # stereo depth and a 3D point per pixel, camera or base frame (ZED pair, real or Genesis)
  arm.camera_matrix(name)         # intrinsics
  arm.camera_pose(name) / arm.project(name, xyz) / arm.pixel_to_plane(name, u, v, z)   # calibrated cameras (agent.camera_poses)
  arm.fk(q=None)                  # end effector pose for joints q (or current)
  arm.ik(pose, seed=None)         # the closest joints, reached, residuals, at-limit flags
  arm.ik_line(start, end, n)      # n joint waypoints along a straight Cartesian line
  arm.move_joints(q_or_waypoints, relative=False)
  arm.move_ee(dxyz, drpy, frame="gripper")   # a straight step from where the end effector was commanded, in the gripper's or the base frame
  arm.move_to(pose, path="line", approach=0, clearance=None)   # to a pose in one motion: lift to clearance, cross, descend, approach along the fingers
  arm.set_gripper(opening)        # 0 closed, 1 open
  arm.wait(seconds)
  show(view, crop=None, label=None)   # put a camera view or any image array the code made into the model's context
  done(success, summary)          # end the episode
  np, cv2, scipy                  # already imported
  ```

- **What comes back after a call:**
  - whatever the code printed, plus any traceback;
  - a short status line (gripper, end effector pose);
  - the images it `show()`ed, sent as a `user` message after the tool result. They're downscaled, with a fixed number allowed per call.

  Nothing else is attached automatically. The first message has the task, the goal image and one view from each camera.
- **Turn rules:**
  - **A tool call that doesn't call `done()`:** its result goes back and the model continues, whatever the code did. Calls that only compute need nothing special.
  - **A text-only reply:** the model gets "The task isn't marked complete. Call `done()` when finished, otherwise continue." It counts as a turn.
  - **Too many text-only replies in a row (e.g. 3):** the episode ends as a failure.
  - **`done()`:** ends the episode.
- **Safety lives in the `arm` API.** It enforces joint limits, per-joint speed, and a workspace box checked by FK at every waypoint. A violation raises before anything moves. Code runs in a subprocess with a wall-clock timeout per call, and the robot object itself is never exposed to it.
- **Context is append-only, with a token budget per episode.** The KV prefix cache is then always reused, and a whole episode is one sequence for training. Running out of budget ends the episode as a timeout.
- **Thinking tokens must not be edited.** Either keep them in the history or turn thinking off. Chat templates that strip earlier `<think>` blocks make the sequence the model was trained on differ from the one it generated.

## Time

- **On the real arm every tick is recorded, thinking included (2026-12-12).** The scene doesn't stop while the model thinks: a weak grasp slips, a dynamic scene moves. So the dataset is the episode as it happened, one frame per control tick. `agent.record_thinking` sets it; by default it is on for the real arm and off for Genesis, which freezes while the model thinks and records only motion ticks (stepping it through the thinking kept the RTX 2060 41% busy per harness, for a proof of concept that doesn't need it). Either way of recording loads the same: without thinking frames a thinking span is just empty.
- **Which clock the critic learns is a training choice.** The transcript rows mark both kinds of span: a call's frames run from its assistant row to its tool row, and the frames between a tool row and the next assistant row are thinking. Training on all frames measures time with thinking; keeping only the call spans gives robot time, the control ticks that execute a motion, gripper move or `wait`.
- **Why robot time is the default for the cost.** If thinking counted, a call that thinks for 20 s and moves for 3 s would spend most of its cost on thinking, and RL would mostly learn to emit fewer tokens, the same collapse as an overly strong length penalty. Compute cost is a separate, explicitly weighted term instead (see RL).
- **The model isn't told about time:** `arm.state()` and the status line carry none.

## Data: transcripts live in the LeRobot dataset

- **Every episode is recorded as a LeRobot dataset,** from `start_episode` to its end: every control tick with `record_thinking` (the real arm), only motion ticks without it (Genesis).
- **The transcript goes in the `language_events` column.** Each event is stored on the next frame after it fired, so its frame is when it happened. A call's robot time is the frame gap between its assistant row (the model's call) and its tool row (the harness's result); the thinking before it is the gap from the previous tool row. Each tool row also logs wall-clock `elapsed_s` and `think_s`, the only record of thinking time when thinking isn't recorded. The `execute_code` schema goes in `meta/info.json["tools"]`. The goal image is stored in `views/` with the first observation.
- **Every image the model got is stored as the JPEG it was sent** (`views/<hash>.jpg`), and the transcript refers to it by path.
- **The live recorder didn't accept `language_events`** (it dropped them), so our lerobot fork now keeps the rows at record time.

## Value model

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
- **It's a GenericModel config:** `configs/algorithm/gc_trl.yaml`, the `trl` loss in `algorithms/rl_losses.py` with hindsight goals and `between` waypoints from `datasets/samples.py`. An env file says what a state and a goal are (`gc_env/b601`, `gc_env/oxe`). `run=value_oxe` trains it on the Open-X conversions through the mixture backend, which serves any LeRobot v3 datasets on one step clock with sampled rows, so B601 data can join as more members.
- **Check it before RL depends on it:**
  - in sim, it should correlate with the true time to go;
  - it should rank successful episodes above failed ones;
  - V(s_final, g) should agree with the privileged success check.
- **Watch for the agent exploiting it during RL:** the gap between V's predicted time and the time actually spent on agent rollouts. Retraining V on agent rollouts corrects it; a KL penalty on the policy slows the exploitation down.

## RL

- **Each `execute_code` call is one decision**, with advantage
  `A = V(s_before, g) − V(s_after, g) − k − λ·cost`,
  where k is the robot seconds the call used and cost is the call's compute: a constant per call, its tokens, or its measured thinking seconds. Start λ at 0 or small, and sweep it as an experiment. Thinking seconds with λ = 1 is the "faster computer → more thinking" setting, worth running as an ablation, not as the default. The last call also pays a terminal term, V(s_final, g). With no success labels, "reached" means V falls below a threshold.
- **Credit across calls.** Start with this one-step advantage.
- **The update:** policy gradient on the call's tokens, with a clipped ratio, a KL penalty to the starting model, and advantages normalized across the batch. V is the baseline, so there are no groups and no identical resets.
- **The two halves alternate:** roll out, retrain V on the new data, update the policy.
- **Ablate the KL term.** The penalty ties the policy to the base model, so it could cap how far the agent improves over it. Run the loop with the KL coefficient at 0 and at a few larger values, and compare the improvement over the base model. The early stop on KL to the previous policy (`target_kl`) is a separate knob and gets its own sweep.
- **Log-probs have a noise floor of about 0.06 nats per token.** The model sends each token to its top 8 of 256 experts at every layer, and many tokens sit near that cutoff, so any small difference between two passes changes some routes. After even a tiny update the PPO ratio reads about 0.07 in |log ratio|, and about 5% of tokens fall outside a 0.2 clip by chance. This is the model, not a bug, and we don't freeze routing. `target_kl` has to sit above this floor.

## Models and compute

- **Base model:** Qwen4-35B-A3B, about 55B parameters total including its n-gram table.
  - Serving and training use the same file: Unsloth's UD-Q4_K_XL GGUF (24.7 GB of weights, an 11.5 GB n-gram table and a 0.9 GB vision projector). A trained adapter then drops straight onto the served model.
  - On eryk-pc llama.cpp serves it, with the layers that don't fit on the V100 in system RAM.
- **Training:** LoRA through Unsloth on that GGUF. The measurements and the setup are in `agent-training-plan.md`.
  - **eryk-pc:** the V100 runs every layer. Gradient checkpoints and the layers that don't fit share the V100, pinned RAM and the disk, planned from the longest episode. The RTX 2060 holds the vision tower and the output head. About 500 tokens/s, linear in length, on episodes up to 24k tokens.
  - **One 80 GB card** (a rented A100): everything on the GPU, about 3,400 tokens/s, episodes up to 65k tokens.
  - **A Slurm node with V100s** takes the eryk-pc placement. Not run yet.
  - **Backprop always covers the whole episode.** Episodes are never truncated or chunked to save compute. Long episodes are a memory-placement problem.
  - **The LoRA follows Unsloth's Qwen4 recipe:** rank 16 on the attention and Gated DeltaNet projections, 14.3M parameters. The experts, vision tower and n-gram table stay frozen. LoRA on the experts as well ("LoRA Without Regret" argues for MLP coverage) is an option, off by default: it adds 942M parameters and 9.4 GiB.
  - **Precision:** fp16 on the V100, bf16 on newer cards. The expert routers score in fp32, as llama.cpp's do.
- **Serving trained models:** keep the adapter unmerged with llama.cpp `--lora` on the quantized base. Merging and re-quantizing to Q4 can wipe out small RL updates. Unsloth's exporter writes the GGUF LoRA.
- **Fallback:** Guava-style SFT + RL on a 4–9B model that fits on one V100.

## Evaluation

- **The same task suite and harness for every agent.**
- **Success** comes from the privileged check in sim and from human labels on the real arm.
- **Also reported:** wall-clock time to the goal, control steps to the goal, number of calls, tokens.

**Base-model baseline in Genesis (2026-12-12).** Qwen4-35B-A3B through llama.cpp on eryk-pc, 4 tasks × 10 seeds, tabletop room scene, 32k context tokens and 40 turns per episode, 4,096 thinking tokens per reply. Success is the simulator's check.

| Task | Success | Calls | Context tokens | Wall-clock (s) |
|---|---|---|---|---|
| place: red cube onto the green square | 7/10 | 21.5 | 24.3k | 448 |
| stack: red cube onto the blue cube | 7/10 | 26 | 25.1k | 426 |
| bin: red cube into the grey bin | 6/10 | 27 | 31.8k | 776 |
| color: named cube onto the square, two distractors | 6/10 | 23 | 25.3k | 701 |

- Calls, tokens and wall-clock are medians per episode. Bin and color ran two at a time, which is why their wall-clock is higher.
- One place episode died on a harness bug (a 16 KB limit on one logged string). With the fix, the same seed succeeded, which would make place 8/10.
- **The token budget is the binding limit.** 13 of 40 episodes ran out of it. 6 of those never grasped the cube, and 4 grasped it but ran out while placing it. One of the 13 still counts as a success: the cube was in the bin, but the model never called `done`.
- **Claims of success are reliable:** 25 of 26 were correct. The wrong one (color) left the cube 4.2 cm from the centre against a 3 cm tolerance.
- **What the budget goes on:** locating objects from the camera (the model back-projects pixels by hand and gets the camera axes wrong), and many small corrections to a grasp or a placement.
- **For training:** episodes reach 11k–33k context tokens. eryk-pc trains up to 24k, so the longer ones need the 80 GB card or a smaller budget. The 40 episodes load through `datasets/agent_transcripts.py` (967 turns). Reasoning is stored as a leading `<think>` block in the content, which the chat template splits back out.
- Rerun: `agent_eval.sbatch` with `TASKS`, `SEEDS`, `BUDGET`, `MAX_TURNS`, `THINK`. Results: `~/School/thesis/scratch/agent_eval/{full,full2,rerun}` on eryk-pc, one LeRobot dataset per task.

**With depth and the camera API (2026-12-12): 35/40.** Same model, seeds and limits, with four changes: a simulated stereo pair with `arm.points(..., frame="base")`; calibrated cameras with `arm.project` and `arm.pixel_to_plane`; a random HDRI backdrop per episode; and a role paragraph, the installed libraries and the call limits in the system prompt. The release check also accepts fingers open wider than the cube.

| Task | Success | Calls | Context tokens | Wall-clock (s) |
|---|---|---|---|---|
| place | 9/10 | 18.5 | 22.7k | 424 |
| stack | 7/10 | 18 | 16.0k | 454 |
| bin | 10/10 | 18 | 14.2k | 355 |
| color | 9/10 | 19.5 | 21.8k | 546 |

- All 5 failures ran out of tokens. All 35 claims of success were correct.
- The model locates objects with `arm.points` in its first few calls instead of back-projecting pixels by hand.
- Results: `~/School/thesis/scratch/agent_eval/full5` on eryk-pc. Videos: `full5/streamed/` (`scripts/agent_video.py`).
- This run is a privileged upper bound: the model got the sim's instruction sentence, notes on the scene (table height, cube size, calibrated cameras) and exact camera extrinsics.

**Directive and goal image (2026-12-12, not yet run).** The system prompt is the same for every episode and says nothing about the task, scene or rig; clients get it from the harness with each `start_episode`, so the prompt sent and the prompt recorded can't drift. Everything task-specific is in the first user message: a required text directive (stored as the episode's LeRobot task) that says what to do and, with a goal image, what the image shows and what to do with it. No task notes, and no camera extrinsics (`arm.camera_pose`, `arm.project`, `arm.pixel_to_plane` and `points(frame="base")` are gone; intrinsics and camera-frame points remain). For autonomous practice there is no person to write an instruction, a knocked scene camera or a loose wrist mount would make extrinsics silently wrong, and the critic is V(s, g) with g an image. Each episode's outcome is LeRobot's own `next.success` on its last frame, set by a judge: the sim's check, or the operator at the harness console on the real arm.

**Rough camera notes (2026-12-12).** So the model doesn't spend tokens working out the rig's layout, `agent.camera_notes` gives each camera one line of words, no numbers (e.g. zed_left: in front of the arm, facing it from above, tilted down). They go in each episode's first observation, not the system prompt, and `start_episode(..., camera_notes=)` can replace them for one episode, so a moved camera only needs new words. Words this coarse stay true when a camera is nudged, unlike measured extrinsics. (2026-12-16: folded into `hardware_notes`, one block of words per embodiment config, which also says what the arm can't reach; `start_episode(..., hardware_notes=)` replaces it for one episode.)

## Code layout

| Piece | Where |
|---|---|
| Agent as a trainable policy: chat template, token log-probs, LoRA, update rules | `algorithms/vlm_agent.py`, `vlm_objectives.py`, `vlm_backends/` |
| Recorded episodes as chats | `datasets/agent_transcripts.py` |
| Value model (and the goal-conditioned policy, if used) | `configs/algorithm/gc_*` (GenericModel) |
| URDF kinematics chain | `utils/kinematics.py` |
| Generic subprocess Python runner | `utils/sandbox.py` |
| Harness server (`arm` API, control thread, recording) | `experiments/agent/server.py`, launched through `main.py` with a run config |
| Policy update task and advantage estimators | `experiments/agent/finetune.py`, `advantages.py` |
| Agent runner (Qwen / frontier loop) | `experiments/agent/runner.py`; `scripts/slurm/local/agent_eval.sbatch` starts llama-server, one harness per task and the runners |
| The RL loop, not built yet | `experiments/agent/` |
| MCP client for Claude Code; REPL for people | `scripts/agent_mcp.py`, `scripts/agent_repl.py` |
| Robots, Genesis scenes, goal images | `envs` (plus an `effectors:` block in the embodiment configs) |

`effectors:` gives each arm its URDF, base and tool link, the map from URDF joints to action keys, its gripper and its workspace. It's popped off the embodiment config before lerobot decodes the robot. There is one arm for now, and the format leaves room for a second arm or a humanoid.

## Steps

1. **Write the harness code only.** End goal: a person, Claude Code, or a model like Qwen4-35B can drive the harness on the real robot. Build order:
   1. the server on Genesis, plus the REPL, to debug the API by hand;
   2. the MCP client, so Claude Code drives Genesis;
   3. the Qwen runner against the llama.cpp server;
   4. the server on zima for the real arm. The clients stay the same.
2. **Benchmark Qwen4-35B (base model)** on simple pick-and-place tasks through the harness. Done in Genesis on 2026-12-12; see Evaluation.
3. **Fine-tuning pipeline** (`agent-training-plan.md`): built and timed on eryk-pc and on a rented A100. The critic and the outer loop come next.

## Related work to cite

Each line gives what the work does and how this project differs.

- **Code and tool-calling agents for manipulation:**
  - Code as Policies, CaP-X/CaP-RL, Make Code as Policy Great Again;
  - Guava and RoboHarness-RL: GRPO with the simulator's success signal;
  - PEAR (Tang et al., arXiv 2611.18562): critic-free GRPO with the simulator's success signal on a 27B reasoning model that writes the next end-effector pose as text, trained only in simulation (LIBERO, RoboDojo) and transferred zero-shot to a real dual-arm robot (18/30). We need neither a success signal nor identical resets, so RL can run on the real arm. PEAR's algorithm details come from a summary of its blog and still need checking against the paper;
  - Experience-time Scaling and the Dawn of Post-weight Robotics (2026, blog post for now, paper expected; https://experience-time-scaling.github.io/): GPT-6 Astra keeps its weights frozen while an outer agent edits a Python skill library and markdown notes between practice rounds. RoboDojo rises from 22.5% to 99.26%, with staged practice and a binary per-stage check that may read privileged simulator state. Every result appears to be in simulation: the simulator gives the success verdict, and a learned value function is named for real hardware but not tried. We learn that value function from unlabelled real data and use it on the real arm. The blog's numbers still need checking against the paper;
  - VoLo and PAT: a VLM orchestrating VLAs.
- **Critic-based RL on language agents:** MiRA (goal-conditioned critics for web agents), AgentPRM, DigiRL / Digi-Q, ArCHer. These critics are trained on returns from task rewards. DigiRL, Digi-Q and ArCHer are cited from memory and still need checking.
- **Value or reward learning for real-robot VLAs:** DistAL, Learning from Hindsight, RL Token, ALOE.
- **Goal-conditioned critics:** HER, Actionable Models, ViNG/RECON, contrastive RL, QRL, HILP, HIQL, TRL (our V objective; it extracts a low-level policy offline, whereas we use V as the only reward for RL on a VLM agent).
- **Quantized and low-rank fine-tuning:** QLoRA, LoRA Without Regret.

## Out of scope for now

- Diffusion subgoal tools
- A tool library that grows across episodes
- Multiple arms
- Whole-body IK
