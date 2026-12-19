# Agent harness: changes under consideration

Status: applied 2026-12-13 (items 1–6), with the follow-ups listed under item 8.

Source: the first real-robot Qwen4 episode run through the evaluation GUI (stack three cups, two goal images). It ended on the token budget at turn 14 of 60 without grasping anything. Each item below is something in the harness or the system prompt that misled the model. None of them are about the task itself. Ordered by how many turns each cost.

## 1. Commanded and measured joints can differ, and the docs don't say so

What happened (turns 10–14):
- `move_joints` to a top-down pose ended with `wrist_flex` at 82.7° instead of 86.1° and `elbow_flex` 2° short.
- Re-sending the same target moved nothing at all.
- Joints asked to move by less than 1° (`shoulder_pan`, `wrist_yaw`, `wrist_roll`) never moved.
- The model concluded `move_joints` was "silently refusing" and spent its last turns working out why.

Cause:
- `Arm` plans from the *commanded* joints (`controller.commanded()`), but `arm.state()` reports the *measured* ones.
- The re-send was a zero-length path, because the command already sat at the target.
- `_execute` plays the trajectory and returns; it never checks arrival. The docs say "blocks until the arm arrives", which isn't true.

Changes:
- **Docs only.** Replace "blocks until the arm arrives" with: "blocks until the commanded motion finishes. The arm's measured joints (arm.state()) can differ from the commanded ones by a few degrees, more under load. A move starts from where the arm was commanded, not where it was measured, so sending the same target again moves nothing: to correct, command the target plus the difference." The model already sees the measured joints and knows what it commanded, so it can work out the difference itself.
- **Hardware, check separately:** the wrist position gains are low (`mit_kp` 8–9, against 45 on the shoulder and elbow). With the arm folded and the wrist near its 90° limit, a steady 3–4° error is plausible. Measure the steady-state error at a few top-down poses before deciding whether to raise the wrist gains or add an integral term.

## 2. IK raises instead of explaining

What happened (turns 6–9):
- `move_ee(drpy=[0, 90, 0])` and `arm.ik` failed with "IK did not converge (residual …)".
- The model guessed "the threshold is tight", then scanned a 5×4 grid to find which top-down poses are reachable.

Cause:
- Top-down (fingers straight down) is out of reach above z ≈ 0.20 m: `wrist_flex` hits its 89.95° limit.
- Random-restart IK with 300 seeds confirms it's a genuine reach limit, not the solver.
- `arm.ik` has `residual_m` and `at_limit` fields, but it raises before returning them.

Changes:
- **Return a result for misses too.** `arm.ik` returns the closest solution with `reached: False`, `residual_m`, `residual_deg` and `at_limit`, and raises only on bad input. `move_ee` / `move_to` still refuse to move to an unreached pose.
- **Name the cause in the error.** When a joint is at its limit, the move error says which one, and that the pose is out of reach rather than that the solver failed: e.g. `out of reach: wrist_flex at its limit (89.95) at point 16 of 19; residual 2.3 cm, 5.0 deg`.
- **Prompt, one line:** the workspace box from `arm.limits()` bounds the end-effector *position*; not every orientation reaches all of it (fingers-down reaches less high).
- **Optional:** loosen the convergence tolerance from 0.1 mm / 0.06° to about 1 mm / 0.5°. It only matters at the edge of reach.

## 3. rpy near pitch ±90° reads as a wrong pose

What happened (turns 10–13):
- The model read `[-25, 88, -26]` as "off by 20° in roll and 21° in yaw".
- Later `[-132, 89, -134]` made it suspect a convention mismatch between `fk` and `ik`.
- Both are within about 2° of `[0, 90, 0]`. At pitch ±90°, roll and yaw are one degree of freedom (gimbal lock), so only roll − yaw matters.
- The prompt tells it to use `rpy [0, 90, yaw]` for top-down grasps, so it lands here every time.

Changes:
- **Report the approach vector.** Add to every reported end-effector pose (`state()`, `fk`, the status line) the unit vector the fingers point along, named after the standard n-o-a "approach" vector, e.g. `"approach": [0, 0, -1]`. It stays readable at any pitch.
- **Prompt, one line:** near pitch ±90° roll and yaw trade off against each other; compare poses by the finger direction, or by `ik` residuals, rather than by rpy numbers.
- **Optional:** make the reported rpy canonical near the singularity (put all of the rotation into yaw when |pitch| > 85°), so a top-down pose always reads `[0, ~90, yaw]`.

## 4. Camera channel order and image size

What happened (turns 2–4):
- `arm.camera` doesn't state a channel order.
- The `show()` docs say "Arrays are … in RGB order (cv2 gives BGR)", which the model read as "camera frames are BGR".
- It used `COLOR_BGR2HSV`, got nonsense masks, and needed three turns to work out that frames are RGB.
- It also picked pixel coordinates as if images were 640×480; the ZED frames are 672×376.

Changes:
- **`arm.camera` doc:** "numpy uint8 HxWx3, RGB (convert with cv2.COLOR_RGB2…)". Also add RGB to the `arm.camera` line in the first message.
- **`show()` doc:** drop "(cv2 gives BGR)", or reword it to "arrays from arm.camera are already RGB".
- **Size in image labels:** every image the harness sends (camera views, goal images, `show()` output) carries its pixel size in the label, e.g. `zed_left (672x376)`. This covers the case where the model sees a resized copy.

## 5. Gripper wording

What happened: the status line `gripper 0.01 (1 open)` confused the model ("is confusing").

Change: write `(0 closed, 1 open)` in the status line (`server.py`) and in the `arm.state()` docs (`api.py`, `arm.py`).

## 6. Camera extrinsics: give them

What happened:
- The prompt offers `arm.points()` in the camera frame but tells the model not to work out camera poses.
- With no transform to the base frame, the depth is of little use for targeting a move.
- The model spent large parts of turns 1, 5 and 6 reasoning about this (camera-to-base guesses, a hand-eye calibration scheme it then talked itself out of) before settling on move-look-correct.

Decision (2026-12-13): give the model the extrinsics.

Change:
- **Restore the camera-pose API** that 14a291e added and 7d371f0 removed:
  - `arm.calibrated_cameras()`;
  - `arm.camera_pose(name)`: camera-to-base 4×4, or for a wrist camera camera-to-link composed with FK at the current joints;
  - `arm.points(name, frame="base")`;
  - `arm.project(name, xyz)`;
  - `arm.pixel_to_plane(name, u, v, z)`.

  Recover them from `git show 14a291e -- src/thesis/experiments/agent/arm.py`.
- **Where the pose lives:** `configs/calibration/cameras.yaml` on the harness machine, which git ignores (`{camera: {calibrated, pose}}`, `# @package agent.camera_poses`). `run=agent_real` includes it as an optional default, so without the file there are simply no calibrated cameras. The harness writes it itself when a calibration is saved (`Harness.save_camera_pose`) and gives the model the pose from the next call on, so nothing has to be synced or restarted. Genesis knows its camera poses already.
- **Measuring the real ZED (done, 2026-12-13): click calibration.**
  - Close the gripper and pose the arm by hand. Take a frame, then click the point between the fingertips, which is the end effector whose base-frame position the harness knows.
  - Repeat at 6+ poses spread over the workspace and its heights. `cv2.solvePnP` (SQPnP, then LM refinement) uses the ZED's raw left K and distortion, the frame `arm.points()` is in.
  - The solve reports per-point reprojection errors (px and mm). The pink cross on any new frame is the check that the pose is right.
  - Where it lives:
    - `experiments/agent/calibration.py` (solve, write into the config);
    - `Harness.calibration_sample` (a frame and the end effector from one observation);
    - the GUI's **Calibrate camera** button;
    - `src/thesis/scripts/agent/calibrate_camera.py` (an OpenCV window, 2× zoom).

    Both front ends run on the Mac; Save hands the pose to the harness.
- **Knocked camera:** recalibrate when targets start missing; it takes a minute. If wanted, a one-click check at episode start can compare against the projected end effector.
- **Still to do:** load `agent.camera_poses` in the harness and expose the restored API to the model.
- **Prompt:** replace the "do not work out camera poses or calibrate" paragraph with the calibrated API. Keep "check what you do against the images as you go", since extrinsics drift and grasps still need visual confirmation.

## 7. Thinking budget (configuration, not code)

- The context budget stays at 32,768 tokens (raised to 65,536 on 2026-12-14).
- `agent_servers.sbatch` / `agent_eval.sbatch` already set THINK 16384, but the running server (job 3241) was started with 4096; resubmitting it applies that.

## 8. Follow-ups made while applying them

- `move_ee` is documented as stepping from where the end effector was *commanded* to be, matching item 1.
- `pixel_to_plane` takes `z` explicitly. The prompt makes no claim about what lies at any height.
- The prompt gives no IK tolerance numbers: `reached` is "within the harness's tolerance" (`agent.ik_tol_m` 3 cm and `agent.ik_tol_deg` 15°; raised from 5 mm and 1° to 3 cm and 5° on 2026-12-16, then to 15° the same day because fingers-down hovers above z ≈ 0.15–0.20 m were 24 of 41 move errors).
- `camera_matrix` says K leaves out lens distortion, and points to `project` / `pixel_to_plane`, which include it.
- Image labels: a `show()` crop names its box in the full frame (`zed_left, crop [x0, y0, x1, y1] of 672x376 (100x50)`), and any image scaled down to be sent names the size it came from.
- Camera notes in words give way to a calibrated camera's measured pose.

## 9. The intent is structured: check, state, goal, motion (2026-12-18)

- The `intent` argument now asks for four parts in order, about a sentence each: whether the last call did what it was meant to (judged from its images and output), the state of the object being worked on and what it touches, the change this call should make, and the motion that makes it.
- Source: pi1's motion-level reasoning (after EgoLAP: object state and contact relations, the desired change, the motion) plus its task-level check of the last step against visual evidence. In the Qwen4 prototype episodes the budget went on motion-level failures (IK sweeps, grasps closing on air noticed many turns late), not on losing track of the plan.
- It stays one string in `intent`, not separate schema fields: `intent` is the one reasoning field every client sends and the harness records verbatim, and separate fields would make the tool-call JSON more fragile and be empty on the first call.
- `INTENT_PARTS` in `api.py` is the one-line summary shared by the system prompt, the missing-intent note and the runner's malformed-call error.
- Episodes recorded before this date have the old free-form intent ("1 to 6 sentences on what you see and why").
- Labelled from later on 2026-12-18: the four parts are lines starting `Check:`, `State:`, `Goal:`, `Motion:`, all four on every call (`Check: none, first call.` on the first), each one or two full sentences. The unlabelled version gave terse intents from Opus 5.5 (mostly 1-2 sentences, a check in about 8 of 19 calls). The labels also make the parts parseable from transcripts.
- Not yet done: a pi1/MEM-style plan and memory block that replaces old turns in context.

## 10. Calls that leave the arm still are capped (2026-12-18)

Qwen4 spent 16 calls re-measuring one ring-on-peg scene from the same static camera (depth profiles, colour masks, circle fits), and only made progress once it moved. `agent.max_still_calls` (default 2): after that many model calls in a row that leave the arm and gripper still, the next call's camera reads (`arm.camera`, `depth`, `points`, `segment`, `locate`, `annotate`, `show` of a camera) raise until the call has moved something. Computation, `ik`, `project`, `state` and `torque` stay allowed, so a call can plan and then move. The call that reaches the cap gets a `[harness]` note saying the next one must move, and the prompt says so. A person at a REPL (no intent) is never held; 0 turns it off.
