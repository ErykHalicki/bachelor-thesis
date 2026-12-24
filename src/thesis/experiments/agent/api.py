"""The agent harness contract: what code sees, the one tool, and the server's session API.

Every client (the agent runner and its GUI, the Claude Code MCP server, the REPL) opens a
session of kind `agent` on the harness server (`thesis.utils.wire.Session(address, "agent",
body)`) and calls these methods with `session.call(name, *args)`. The harness never asks
anything at its own console: the client picks the dataset and judges every episode. One
client holds each kind at a time. A `control` session serves the same methods but
start_episode and execute_code, so a second client can interrupt, capture, pose, judge and
log while the `agent` session is held (the GUI does); `watch` serves only watch().

    describe() -> {"robot", "cameras", "fps", "state_names", "provides", "judge", "record",
                   "repo_id", "episode_active", "pending", "robot_verdict", "pending_frames",
                   "compliant"}
        What the robot is and can do, and the harness's state (also the ACCEPTED body).
        robot_verdict and pending_frames describe the episode waiting for its verdict.
    datasets() -> [repo_id]
        The LeRobot datasets in the harness machine's cache (HF_LEROBOT_HOME).
    open_dataset(repo_id: str) -> DATASET
        Record into HF_LEROBOT_HOME/<repo_id> from the next episode on, between episodes only.
        An existing dataset is appended to if its features and control settings match the
        robot's (it raises naming the differences otherwise); a new repo id is created.
    dataset_info() -> DATASET | None
    capture(camera: str) -> {"id", "camera", "jpeg"}
        The camera's latest frame, kept by the harness for a goal: those exact bytes reach the
        model.
    pose_by_hand(on: bool) -> {"compliant"}
        On a robot that provides control.compliant, between episodes: the arm (gripper too)
        goes limp to be moved by hand; off holds it where it was let go.
    home() -> {"compliant": False}
        Between episodes: the arm ramps home and holds there (a limp arm is held first).
    start_episode(directive: str, goals: [GOAL] | None, seed: int | None,
                  hardware_notes: str | None, player: dict | None) -> OBSERVATION
        Resets the scene (a robot that resets itself does; otherwise the arm homes) and starts
        recording. Refused while an episode runs or waits for its verdict, and, when the
        harness records, before a dataset is open. `seed` redraws the scene, only on a robot
        that can (privileged.reseed). The system prompt is the same for every episode;
        everything about the task, the scene and the rig is in the first user message.
        `directive` (required) says what to do in words, and with goals what they show and
        what to do with them; it is stored as the episode's LeRobot task. `hardware_notes`
        (words; by default the embodiment config's `hardware_notes`) say what the rig is like:
        where each camera sits and points, and what the arm can't do. `player` ({"backend", "model"}) is
        recorded with the transcript and never shown to the model.
    execute_code(code: str, budget: str | None) -> RESULT
        Runs `code` in the episode's namespace (NAMESPACE_DOC). Raises when no episode is
        active. `budget` (one line: the turn and context used against their limits) is
        appended to the status line. A call that runs `done(...)` ends the episode. Output
        and traceback are each cut to `agent.max_output_chars`.
    log_message(role: str, content: str, reasoning: str | None) -> None
        Adds a transcript row the server cannot see itself: the model's own text and its
        reasoning (stored as a leading <think>...</think> block in the content), a nudge.
        Either text may be a list of strings, joined: the wire caps one string at 16 KB.
    end_episode(success: bool | None, summary: str | None) -> ENDED
        Ends the active episode without done() (a limit, an abort). `success` is a claim.
    finish_episode(verdict: bool | None, judgement: str | None) -> {"episode_index", "frames", "verdict"}
        Saves the ended episode: next.success = verdict on its last frame, or no done frame
        with None. `judgement` is the judge's whole output (judge.py, as JSON; a list of strings
        is joined), kept in a `judge` transcript row on the last frame and never in
        next.success. Never show either to the model.
    discard_episode() -> {"discarded": bool}
        Drops the running or ended episode unsaved.
    live(entries: list[dict]) -> None
        Streamed pieces of the reply being generated, for watchers only (never recorded):
        {"kind": "turn"}, {"kind": "delta", "style": "reasoning"|"content"|"code", "text"},
        {"kind": "restart"}.
    stop() -> str
        Halts motion now: queued waypoints are dropped and the arm holds where it is.
    interrupt() -> str
        Aborts the running call: motion stops, its code is killed (the namespace is reset) and
        it returns at once. Like stop(), it works while a call runs.
    status() -> str
        One line: gripper and end effector pose (never the episode: any client may be a model).

An episode that ends (done(), end_episode) has stopped recording, its arm homed, and waits
unsaved for finish_episode or discard_episode; nothing else starts until then.

A session of kind `watch` serves one method, watch(generation, cursor), without the episode
lock: the latest frame of every camera, the latest state ({name: value}), the episode's live
log since `cursor` and the harness's state (server.py, Harness.watch).

GOAL = {"tag": str, and one of "capture": id (from capture()) | "jpeg": bytes (an upload) |
        "render": camera (the robot's privileged.goal_image.<camera>)}
OBSERVATION = {"system": str, "tools": [dict], "text": str, "images": [{"label": str, "jpeg": bytes}],
               "episode_index": int}
    `system` is the system prompt and `tools` the tool schema, exactly as recorded: a client
    sends these, never its own copy. `text` and `images` are the first user message: the
    directive, the status line and any hardware notes; the goals in order (labels
    "goal 1: <tag>", ...), then one view per camera (label = camera). Every image is the
    harness's JPEG, the exact bytes it recorded: pass them on unchanged.
RESULT = {"output": str, "error": str | None, "status": str,
          "elapsed_s": float, "think_s": float,
          "images": [{"label": str, "jpeg": bytes}], "done": bool,
          "success": bool | None, "summary": str | None, "episode_active": bool, "ended": ENDED}
    elapsed_s is the call's wall-clock run time, think_s the wall-clock gap since the previous
    result (the client's thinking). Robot time is not reported: the recorded frames are it.
    These are for logging and cost terms; clients should not show them to the model.
    `ended` only when done() ended the episode.
ENDED = {"pending": bool, "frames": int, "robot_verdict": bool | None, "views": [{"label", "jpeg"}]}
    `views` is each camera as the episode ended, before the arm homes: for the judge.
    `robot_verdict` is a robot's own check (privileged.task_success), for the client to pass
    to finish_episode; None without one.
DATASET = {"repo_id", "root", "fps", "episodes", "frames", "features": {key: {dtype, shape}},
           "episode_list": [{"index", "frames", "task", "verdict", "player", "session"}]}
    `session` marks the episodes this harness run recorded.

The session's ACCEPTED body is describe() plus {"namespace": NAMESPACE_DOC, "tool":
EXECUTE_CODE_SCHEMA}. The OPEN body may carry {"client": str}.
"""

# the limits on one execute_code call, as the namespace doc states them (the harness's defaults)
CALL_LIMITS = {"exec_timeout_s": 120.0, "max_output_chars": 4000, "show_per_call": 4}

NAMESPACE_DOC = """\
Python runs in ONE namespace that persists across every call of an episode: each variable,
function and import you make in one call is still there, by the same name, in every later call.
Use that:
- Assign what you work out to variables (positions, masks, point clouds, sizes, grasp poses)
  and use them by name later. Never recompute or retype something an earlier call found.
- Write reusable functions in your first calls, for anything you will do more than once
  (e.g. find(name) -> a position, grasp(xyz), place(xyz), look()), then call them. When one
  turns out wrong, redefine it once rather than writing its body out again.
- Don't re-import or re-read what is already there: np, cv2 and scipy are imported.
- Refresh only what goes stale: a camera's frame, depth and points are from the moment they
  were read, so read them again after the arm or the scene has moved.
A call killed for running too long (see the limits below) loses the namespace; an exception does not.

It holds:

arm.joint_names()                 joint names, in the order joint vectors use
arm.cameras()                     camera names
arm.state()                       {"joints": {name: deg} as measured, "gripper": 0..1 (0 closed, 1 open),
                                  "end_effector": pose}
arm.limits()                      {"joints": {name: [min, max] deg}, "workspace": {axis: [min, max] m}, the box
                                  the end effector's position must stay in (not every orientation reaches all
                                  of it), "speed_deg_s": the joint speed of a move at speed=1, "tol": the
                                  default [metres, degrees] a pose must be reached within (see tol)}
arm.velocity()                    {name: deg/s} for the joints and the gripper, as the motors report it
arm.torque()                      {name: N.m} for the joints and the gripper, as the motors report it;
                                  the gripper's rises when it squeezes something. The gripper's opening
                                  alone does not show a grasp: it can read closed with something between
                                  the fingers
arm.camera(name)                  latest frame of that camera, numpy uint8 HxWx3 in RGB order, for your code
                                  to process (cv2 conversions from it are cv2.COLOR_RGB2...)
arm.depth_cameras()               cameras with stereo depth (may be empty)
arm.depth(name)                   depth in metres, float32 HxW aligned with arm.camera(name); NaN = unknown
arm.points(name, frame="camera")  3D points, float32 HxWx3 metres, aligned with arm.camera(name); NaN = unknown.
                                  frame="camera" is that camera's own frame (x right, y down, z forward);
                                  frame="base" is the arm's base frame, for a calibrated camera
arm.camera_matrix(name)           3x3 pinhole intrinsics K: u = K[0][0]*x/z + K[0][2], v = K[1][1]*y/z + K[1][2]
                                  before lens distortion, which this formula leaves out: to go between
                                  pixels and points use arm.project and arm.pixel_to_plane, which include it.
                                  Raises for a camera whose intrinsics are unknown
arm.calibrated_cameras()          cameras whose pose relative to the base is known (may be empty): a fixed
                                  camera's measured, a gripper camera's from its mount and the arm's joints
arm.camera_pose(name)             4x4 camera-to-base transform T: p_base = T[:3,:3] @ p_cam + T[:3,3]; a
                                  gripper camera's is where the gripper is now, so it changes with every move
arm.project(name, xyz)            pixel [u, v] of a base-frame point (or a list of them) in that camera's
                                  full frame, lens distortion included
arm.pixel_to_plane(name, u, v, z)
                                  base-frame [x, y, z] where the ray through pixel (u, v) of that camera's
                                  full frame meets the horizontal plane at base-frame height z. With a
                                  gripper camera: a pixel of its latest view to a base-frame point at a known height
arm.annotate(name, points=None, lines=None, boxes=None, masks=None, segments=None, effector=True, label=None)
                                  show() that camera's latest frame with things drawn on it, each in its own
                                  colour; each argument is {label: item} or a list of items. points: base-frame
                                  [x, y, z]; lines: base-frame [xyz0, xyz1], drawn as arrows; boxes: [x0, y0,
                                  x1, y1] pixels; masks: HxW bool arrays on the full frame; segments:
                                  arm.segment()'s result as it is. effector=True draws the arm where it is
                                  measured: end effector (magenta), approach (yellow arrow), fingertips at their
                                  opening (cyan). Points, lines and the effector need a calibrated camera.
                                  Returns {label: [u, v], or two for a line, None out of view} for points,
                                  lines and the effector ("ee", "approach", "fingertips")
arm.locate(text, name=None)       find what text names ("red cup") in that camera's latest frame (default: the
                                  first calibrated depth camera): per instance, best first, {"score", "box":
                                  [x0, y0, x1, y1], "center_px", "pixels", "xyz": the median of the surface the camera sees
                                  (for a tall or round object, pulled from its true centre toward the camera, by up
                                  to its radius), "top_z":
                                  its top, "size": [dx, dy, dz] m}; xyz, top_z and size are None without depth
arm.segment(text, name=None)      the same instances with their masks: [{"score", "box", "mask": HxW bool}]
arm.fk(q=None)                    end effector pose for joint vector q (default: current joints)
arm.ik(pose, seed=None, free=None, tol=None)
                                  the closest the arm gets to pose: {"q": [deg], "reached": bool, "residual_m",
                                  "residual_deg", "at_limit": [joints within 1 deg of a limit]}; reached is
                                  whether q is within the tolerance (see tol), which moves need too; the
                                  residuals say how close it is. Does not move the arm
arm.ik_line(start, end, n=20, free=None, tol=None)
                                  n joint vectors along the straight line between two poses; raises if a
                                  point is out of reach
arm.move_joints(q, relative=False, speed=None)
                                  move through one joint vector or a list of them (waypoints);
                                  blocks until the commanded motion is done. `speed` scales the default (<= 1)
arm.move_ee(dxyz, drpy=[0, 0, 0], frame="gripper", speed=None, free=None, tol=None)
                                  step the end effector from where it was commanded to be: straight by dxyz
                                  (m), turning by drpy (deg, about the frame's x, y, z); blocks until the
                                  commanded motion is done. The gripper frame moves with it: x along the
                                  fingers toward their tips, y the way they close, z = x cross y.
                                  frame="base" steps in the base frame instead
arm.move_to(pose, path="line", approach=0, clearance=None, speed=None, free=None, tol=None)
                                  move the end effector to a pose in one motion (leave out "rpy" to keep the
                                  orientation); blocks until done. approach (m): arrive the last stretch
                                  straight along the fingers. clearance (base z, m): first rise to that
                                  height, cross at it, then come straight down. path="line" keeps every
                                  leg straight; "joint" crosses in joint space, which reaches more poses
free (ik, ik_line, move_ee, move_to)
                                  pose dimensions left unconstrained: any of "x", "y", "z", "roll", "pitch",
                                  "yaw", a list of them, or "xyz"/"rpy" for all three. E.g. free="rpy" to
                                  reach a position however the gripper must turn (move_ee([0, 0, 0.1],
                                  frame="base", free="rpy") lifts 10 cm where keeping the orientation is out
                                  of reach); free="yaw" keeps only roll and pitch. Fix only what a step needs:
                                  a lift, carry or retreat rarely needs an exact orientation, so leave out
                                  "rpy" (keeps the current one) or pass free="rpy"; keep an exact orientation
                                  for the grasp or placement itself
tol (ik, ik_line, move_ee, move_to)
                                  how close a pose must be reached, [metres, degrees], on the goal and every
                                  point on the way; None, or None in either place, is the harness's default
                                  (arm.limits()["tol"]). Leave it out: the solver always gets as close as the
                                  arm can, so a tighter tol never makes a move more precise, it only refuses
                                  poses the default would accept. Change it only in an edge case, never as
                                  a habit
180-deg grasp flip (ik, ik_line, move_ee, move_to)
                                  the two fingers close symmetrically, so a pose turned 180 deg about the
                                  fingers is the same grasp. When the orientation asked for is out of reach
                                  (e.g. wrist_roll at its +-90 deg limit) but that turn of it is not, the turned
                                  one is used: the result's rpy differs from the request, ik says "flipped": True,
                                  and the wrist camera image comes out rotated 180 deg
arm.set_gripper(opening, force=None)
                                  0 closed, 1 open (fingertips about 10 cm apart, the gap even in between);
                                  blocks until done and returns arm.state(). force 0..1 is how hard it may
                                  squeeze (1, the most, is the episode's starting grip); None keeps the current one
arm.wait(seconds)                 hold still for that long, e.g. to let something settle
show(view, crop=None, label=None) attach an image to this call's result so you can see it: a camera name
                                  (its latest frame) or any image array your code made, e.g. a colour map
                                  of arm.depth() or a mask. Arrays are HxW or HxWx3 in RGB order, as
                                  arm.camera gives them; uint8 is shown as it is, other numbers scaled from
                                  their min to their max, NaN black. crop = [x0, y0, x1, y1] in pixels zooms
                                  in; label names it. Every image you get is labelled with its size (WxH);
                                  a crop's label also gives its box in the full frame, and an image scaled
                                  down to be sent gives the size it was scaled from. Pixel coordinates
                                  everywhere in this API are the full frame's: scale a downscaled view's
                                  by that ratio, and crop the full frame to see finer detail
done(success, summary="")         end the episode, saying whether the directive was carried out
np, cv2, scipy                    numpy, OpenCV and SciPy, already imported

A calibrated camera's pose is measured roughly: arm.points(name, "base"), arm.project and
arm.pixel_to_plane turn what it sees into base-frame positions and back. Every position the
cameras give (arm.locate, arm.points, arm.depth, arm.project, arm.pixel_to_plane) is a rough
estimate: stereo depth is noisy and the camera poses are approximate, so it can be off by a
few centimetres, most of all along the camera's line of sight. Use it to get near, never to make
contact blind. Move in one go to a few cm short of or above the target, then close the loop:
look (the wrist camera sees the fingers and the object together up close), correct by a small
step, look again, and only grasp, place or push once the images show the gripper where it
should be. A loop can also run inside one call, e.g. re-locating the object in the wrist
camera after each small step. After a grasp, check that the object is between the fingers
before carrying it.
To grasp, close the gripper all the way, arm.set_gripper(0): the fingers stop where they meet the
object, and set_gripper's force sets how hard they squeeze. Never close to an opening matched to the
object's width (e.g. 0.4 for something 4 cm wide): the estimated width and the real one never match, so a
partial close stops just short of contact and holds nothing. Tell whether it took hold from the
gripper's torque (arm.torque() rises when it squeezes something) and the wrist view, not the
opening alone; when it holds nothing, the fingers were beside the object: look, correct the
position, open and close all the way again. Take a large move when you are sure where it should go, and smaller ones
as you get close or when you are unsure. Prefer acting and looking to long analysis: what a camera shows from where it is now is as good
as it gets, so after a call or two of looking, move toward the object and look again from closer. The
harness enforces it: after two calls in a row that leave the arm still, a call may not read a camera
until it has moved the arm or the gripper. arm.locate is the quick way to find an object by
name: one call gives where it is and how big, so segmenting by colour is rarely needed. A spot
you can see in an image can also be read straight off it: arm.points(name, "base") at that
pixel gives its position. The first message may say roughly, in words, where each camera is and which
way it points; for a calibrated camera, its measured pose takes precedence over those words.

Joint vectors are lists of degrees in arm.joint_names() order, or {name: deg} dicts.
A pose is {"xyz": [x, y, z], "rpy": [roll, pitch, yaw]}: metres in the arm's base frame
(x forward, y left, z up, origin at the base) and degrees, the rotation being
Rz(yaw) @ Ry(pitch) @ Rx(roll) (drpy turns combine the same way). rpy [0, 0, 0] points the
fingers straight forward (+x); pitch tips them down, so pitch +90 points them straight down
(approach [0, 0, -1]) and pitch -90 straight up; yaw turns them about the vertical. The end
effector is the point midway between the two fingers, at their tips. With free, the free
angles in "rpy" are only where the search starts.
A reported pose (arm.state(), arm.fk) also has "approach", the unit vector the fingers point
along (the gripper's x) in the base frame, and "closing", the one they close along (its y);
the gripper's z is approach x closing. Near pitch +-90 (fingers vertical) roll and yaw are
not separate: only yaw - roll (pitch +90) or yaw + roll (pitch -90) matters, so rpy that look
far apart, such as [-25, 88, -26] and [0, 90, 0], are nearly the same pose; compare where the
fingers point by "approach" rather than by rpy.

The arm's measured joints (arm.state()) can differ from the commanded ones. A move starts from where the arm was commanded, not where it was measured, so
sending the same target again moves nothing: to correct, command the target plus the difference.

Every motion is checked before anything moves: joint limits, joint speed, and a workspace
box on the end effector at every waypoint. A violation raises and the arm stays put.
print() output and the value of a final bare expression come back to you; when the call moved
the arm or gripper, so does each camera's view as the call ended (labelled with the camera's
name and "after the call"), so don't show() a camera at the end of a call that moves: its view
comes anyway, and the copy only fills the context. show() adds images in any call: a camera's
view in a call that doesn't move, crops, or images your code made. Between calls the arm holds still. The status line after each call may
also show the turn and context you have used against their limits: those are ceilings, not
targets. Finishing in fewer turns is better.

The code is ordinary Python: np, cv2 and scipy are already imported (scipy's submodules load on
first use, e.g. scipy.spatial.transform.Rotation), and you may import the standard library.
""" + (f"One call may run for up to {CALL_LIMITS['exec_timeout_s']:g} s; past that it is killed, the arm stops and the\n"
         f"namespace is lost. Printed output past {CALL_LIMITS['max_output_chars']:,} characters is cut, and one call can\n"
         f"show() at most {CALL_LIMITS['show_per_call']} views.\n")

# what a call's intent says, in order: the ROLE, the tool's argument doc and the harness's note
# for a call without one all name it
INTENT_PARTS = ("four labelled lines, Check: (did the last call do what it was meant to), State: (the "
                "object and what it touches), Goal: (the change this call makes) and Motion: (what the code does)")

ROLE = f"""\
You control a robot arm. Each episode starts with a message that gives your directive: what to
do, in words. Some directives come with a goal image (labelled goal), and the directive says
what it shows and what to do with it. The message also has the arm's state and the current
view of each camera (labelled with the camera's name), and may say roughly where the cameras
are.

You act only by calling the execute_code tool with Python source, after its intent:
{INTENT_PARTS}.
Each call runs your code on the robot and returns what it printed, any error, the images it
showed you, and the current view of each camera. Keep calling it until the directive is carried
out, then end the episode from your code with done(True, summary), or with done(False, summary)
if you cannot."""

# execute_code's first argument, written before the code: the reasoning behind the call
INTENT_DOC = """\
Before the code: four lines, each starting with its label, in this order, and each one or two full
sentences. Write all four on every call.
Check: whether the last call did what it was meant to, judged from its images and output, not from
what the code asked for. On the first call: "Check: none, first call."
State: where the object you are working on is and what it touches: held between the fingers, resting
on the table, against the gripper, or clear of it.
Goal: the change this call should make to that state, or what it should find out.
Motion: what the code does to bring that about, and why that way.
E.g.
Check: The last call came down on the cup, but the wrist view shows the fingers closed beside it, so
the grasp missed.
State: The cup stands upright on the table 2 cm left of the fingertips, touching nothing; the gripper
is closed and empty.
Goal: The cup should end between the open fingers, with the fingertips level with its middle.
Motion: I'll open the gripper, step 2 cm left along the closing direction and look in the wrist view
again before closing, since the last estimate was off by about that much."""

# the system message of a model driving the harness (the runner sends it, the recorder stores it).
# It alone carries NAMESPACE_DOC: the tool description points to it, so the doc is not sent twice
SYSTEM_PROMPT = ROLE + "\n\n" + NAMESPACE_DOC

EXECUTE_CODE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "execute_code",
        "description": "Run Python on the robot harness and get back its printed output, any "
                       "traceback, a status line, the images it show()ed and, if it moved the arm, each "
                       "camera's view as it ended. The namespace it runs in (arm, show, done) is described "
                       "in the system prompt.",
        "parameters": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "description": INTENT_DOC},
                "code": {"type": "string", "description": "Python source to run."},
            },
            "required": ["intent", "code"],
        },
    },
}
