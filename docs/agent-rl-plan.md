# Code-writing robot agent with goal-conditioned RL: plan

## Question

Can RL improve a local VLM that controls a robot by writing code, on goal-image tasks, when the only reward is a learned value function? The method has to work on the real robot, so it can't use a simulator's success signal, rewards written by hand, or identical resets.

We compare agents on the same tasks and harness:
- the base local model,
- a frontier model over an API,
- the local model after SFT on frontier transcripts,
- the local model after RL, with and without that SFT first.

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
- the robot connection, and a control thread that executes the trajectories code queues. When idle, a real arm keeps being sent its hold target and a sim doesn't step;
- the subprocess namespace (see Agent);
- the recorder, which records the episode's motion ticks (robot time) from `start_episode` to its end.

**API:**

```
start_episode(task, goal_image?)  -> first observation (camera views, state)
                                     sim: resets the scene; real: waits for the operator's reset
execute_code(code)                -> {output, traceback, status, images}
end_episode(success?)             -> saves the episode
stop()                            -> halts motion immediately (also Ctrl-C / a key on the server)
```

One client at a time holds a lock on it. Transport is the repo's msgpack-over-TCP layer (`utils/wire.py`, as in `envs/remote.py`).

**Clients:**

| User | Client |
|---|---|
| Qwen / frontier API | The agent loop: the `algorithms/agent.py` policy plus a runner that calls the server, handles the nudge and the token budget, and loops over episodes |
| Claude Code | An MCP server exposing `start_episode`, `execute_code` and `end_episode` as tools. MCP results carry images, so `show()` views reach Claude directly |
| A person | A REPL: type code, see output; `show()` images open in a window or on the camera stream page |

Claude Code sessions are recorded like any other client's, so they double as frontier transcripts for SFT. Only the code and results are captured, not Claude's reasoning.

## Agent

- **One tool: `execute_code(code)`.** The model calls it through the OpenAI-compatible tool-calling API.
  - llama.cpp needs `--jinja`; vLLM needs `--enable-auto-tool-choice --tool-call-parser hermes`.
- **The code runs in a namespace that persists across calls within an episode.** It contains:

  ```python
  arm.state()                     # joints, gripper opening, fingertip pose (nothing about time)
  arm.camera(name)                # latest frame as numpy, for the code to process
  arm.fk(q=None)                  # fingertip pose for joints q (or current)
  arm.ik(pose, seed=None)         # joints, residual, at-limit flags; raises if unreachable
  arm.ik_line(start, end, n)      # n joint waypoints along a straight Cartesian line
  arm.move_joints(q_or_waypoints, relative=False)
  arm.set_gripper(opening)        # 0 closed, 1 open
  arm.wait(seconds)
  show(camera, crop=None)         # put a camera view into the model's context
  done(success, summary)          # end the episode
  np
  ```

- **What comes back after a call:**
  - whatever the code printed, plus any traceback;
  - a short status line (gripper, fingertip pose);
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

- **Time is robot time:** the control ticks that execute a motion, gripper move or `wait`. Thinking costs nothing on this clock, and it doesn't depend on the hardware.
- **Why not wall-clock time.** If thinking counted, a call that thinks for 20 s and moves for 3 s would spend most of its cost on thinking, and RL would mostly learn to emit fewer tokens, the same collapse as an overly strong length penalty. Compute cost is a separate, explicitly weighted term instead (see RL).
- **Genesis freezes while the model thinks**, and steps as fast as it can during a motion, so how fast the sim computes never changes an episode.
- **The real arm** keeps being sent its hold target while the model thinks, but those ticks aren't recorded.
- **The model isn't told about time:** `arm.state()` and the status line carry none.

## Data: transcripts live in the LeRobot dataset

- **Every episode is recorded as a LeRobot dataset in robot time:** only ticks that execute a motion become frames, so one frame is 1/fps of the arm acting, the same in sim and on the real arm.
- **The transcript goes in the `language_events` column.** Each event is stored on the next recorded frame after it fired. Calls that don't move stack on the same frame, and rows after the last motion land on one final held frame. Robot time needs no logging: it's frames / fps, and a call's share is the frame gap between its assistant row (the model's call) and its tool row (the harness's result). Wall-clock time can't be recovered from frames, so each tool row logs the call's run time (`elapsed_s`) and the thinking time before it (`think_s`). The `execute_code` schema goes in `meta/info.json["tools"]`. The goal image is stored once per episode.
- **A `show()` is stored as a reference** (frame, camera, crop), since the pixels are already in the video.
- **The live recorder didn't accept `language_events`** (it dropped them), so our lerobot fork now keeps the rows at record time.

## Value model

- **V(s, g) = robot seconds from s to the goal g** (frames / fps). Inputs are camera images plus joints; the goal is an image. V doesn't see the transcript.
- **Trained by hindsight relabeling on every recorded trajectory:**
  - scripted Genesis demos and teleop data can give it coverage from the start, though that isn't required;
  - agent rollouts are added as they come in.

  No reward labels.
- **It's a GenericModel config** (`gc_*` with `samples: hindsight`, a QRL-style quasimetric or contrastive objective), not new code, unless the existing heads turn out to be insufficient.
- **Prefer a shortest-path objective.** Recorded robot time still reflects how efficiently the collecting agent moved. A shortest-path (QRL-style) objective learns the fastest route seen rather than the average.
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
- **SFT data:** successful frontier transcripts, including Claude Code sessions recorded through the harness.

## Models and compute

- **Base model:** Qwen4-35B-A3B, about 55B parameters total including its n-gram table.
  - On eryk-pc it runs in llama.cpp as Q4_K_M (~33 GB), with a Q8_0 vision encoder and a q8_0 KV cache. Experts that don't fit on the V100 live in system RAM.
  - This is the baseline setup. NF4 in transformers doesn't fit on eryk-pc.
- **Training:** QLoRA on Sockeye, 4× V100 32 GB, with NF4 weights at about 33 GB.
  - **No FlashAttention 2:** use PyTorch's memory-efficient attention (SDPA).
  - **LoRA on every layer, MLP and experts included.** Attention-only LoRA underperforms ("LoRA Without Regret"). Use a learning rate about 10× the full fine-tuning one.
- **Serving trained models:** keep the adapter unmerged with llama.cpp `--lora` on the quantized base. Merging and re-quantizing to Q4 can wipe out small RL updates.
- **Fallback:** Guava-style SFT + RL on a 4–9B model that fits on one V100.

## Evaluation

- **The same task suite and harness for every agent.**
- **Success** comes from the privileged check in sim and from human labels on the real arm.
- **Also reported:** wall-clock time to the goal, control steps to the goal, number of calls, tokens.

## Code layout

| Piece | Where |
|---|---|
| Agent policy: prompt, history, model client, log-probs | `algorithms/agent.py` |
| Value model (and the goal-conditioned policy, if used) | `configs/algorithm/gc_*` (GenericModel) |
| URDF kinematics chain | `utils/kinematics.py` |
| Generic subprocess Python runner | `utils/sandbox.py` |
| Harness server (`arm` API, control thread, recording) | `experiments/agent/server.py`, launched through `main.py` with a run config |
| Agent runner (Qwen / frontier loop) and, later, the RL loop | `experiments/agent/` |
| MCP client for Claude Code; REPL for people | `scripts/agent_mcp.py`, `scripts/agent_repl.py` |
| Robots, Genesis scenes, goal images | `envs` (plus an `effectors:` block in the embodiment configs) |

`effectors:` gives each arm its URDF, base and tool link, the map from URDF joints to action keys, its gripper and its workspace. It's popped off the embodiment config before lerobot decodes the robot. There is one arm for now, and the format leaves room for a second arm or a humanoid.

## Steps

1. **Write the harness code only.** End goal: a person, Claude Code, or a model like Qwen4-35B can drive the harness on the real robot. Build order:
   1. the server on Genesis, plus the REPL, to debug the API by hand;
   2. the MCP client, so Claude Code drives Genesis;
   3. the Qwen runner against the llama.cpp server;
   4. the server on zima for the real arm. The clients stay the same.
2. **Benchmark Qwen4-35B (base model)** on simple pick-and-place tasks through the harness.

## Related work to cite

Each line gives what the work does and how this project differs.

- **Code and tool-calling agents for manipulation:**
  - Code as Policies, CaP-X/CaP-RL, Make Code as Policy Great Again;
  - Guava and RoboHarness-RL: GRPO with the simulator's success signal;
  - VoLo and PAT: a VLM orchestrating VLAs.
- **Critic-based RL on language agents:** MiRA (goal-conditioned critics for web agents), AgentPRM, DigiRL / Digi-Q, ArCHer. These critics are trained on returns from task rewards. DigiRL, Digi-Q and ArCHer are cited from memory and still need checking.
- **Value or reward learning for real-robot VLAs:** DistAL, Learning from Hindsight, RL Token, ALOE.
- **Goal-conditioned critics:** HER, Actionable Models, ViNG/RECON, contrastive RL, QRL, HILP, HIQL.
- **Quantized and low-rank fine-tuning:** QLoRA, LoRA Without Regret.

## Out of scope for now

- Diffusion subgoal tools
- A tool library that grows across episodes
- Multiple arms
- Whole-body IK
