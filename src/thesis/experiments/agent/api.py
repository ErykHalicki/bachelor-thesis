"""The agent harness contract: what code sees, the one tool, and the server's session API.

Every client (the agent runner, the Claude Code MCP server, the REPL) opens a session of
kind `agent` on the harness server (`thesis.utils.wire.Session(address, "agent", body)`)
and calls these methods with `session.call(name, *args)`:

    start_episode(task: str | None, goal_image: ndarray | None, seed: int | None) -> OBSERVATION
        Resets the scene (a sim resets itself; a real arm homes and waits for the operator
        at the server's console) and starts recording. With no goal image given, a sim's
        own goal render is used when the server is configured with `goal_camera`. A sim
        draws its scene from `seed`; with `task` None it supplies the instruction itself.
    execute_code(code: str) -> RESULT
        Runs `code` in the episode's namespace (NAMESPACE_DOC). Raises when no episode is
        active. A call that runs `done(...)` ends and saves the episode. Output and
        traceback are each cut to `agent.max_output_chars`.
    log_message(role: str, content: str, reasoning: str | None) -> None
        Adds a transcript row the server cannot see itself: the model's own text and its
        reasoning (stored as a leading <think>...</think> block in the content), a nudge.
        Either text may be a list of strings, joined: the wire caps one string at 16 KB.
    end_episode(success: bool | None, summary: str | None) -> {"episode_index", "root", "frames",
                                                               "task_success"?, "report"?}
        Saves the episode without `done` (an operator abort). A no-op with none active.
    live(entries: list[dict]) -> None
        Streamed pieces of the reply being generated, for watchers only (never recorded):
        {"kind": "turn"}, {"kind": "delta", "style": "reasoning"|"content"|"code", "text"},
        {"kind": "restart"}.
    stop() -> str
        Halts motion now: queued waypoints are dropped and the arm holds where it is.
    status() -> str
        One line: episode, gripper, fingertip pose.

A session of kind `watch` serves one method, watch(generation, cursor), without the episode
lock: the latest frames of the model's first two cameras and the episode's live log since
`cursor` (server.py, Harness.watch).

OBSERVATION = {"text": str, "images": [{"label": str, "image": uint8 HxWx3}], "episode_index": int}
    `images` holds the goal (label "goal") first, then one view per camera (label = camera).
RESULT = {"output": str, "error": str | None, "status": str,
          "elapsed_s": float, "think_s": float,
          "images": [{"label": str, "image": uint8 HxWx3}], "done": bool,
          "success": bool | None, "summary": str | None, "episode_active": bool}
    elapsed_s is the call's wall-clock run time, think_s the wall-clock gap since the previous
    result (the client's thinking). Robot time is not reported: the recorded frames are it.
    These are for logging and cost terms; clients should not show them to the model.

The session's ACCEPTED body is {"robot": str, "cameras": [str], "fps": float,
"namespace": NAMESPACE_DOC, "tool": EXECUTE_CODE_SCHEMA, "episode_active": bool}. The OPEN
body may carry {"client": str, "jpeg_quality": int | None}; images cross as JPEG.
"""

# the limits on one execute_code call, as the namespace doc states them (the harness's defaults)
CALL_LIMITS = {"exec_timeout_s": 120.0, "max_output_chars": 4000, "show_per_call": 4}

NAMESPACE_DOC = """\
Python runs in a namespace that persists across calls within an episode. It holds:

arm.joint_names()                 joint names, in the order joint vectors use
arm.cameras()                     camera names
arm.state()                       {"joints": {name: deg}, "gripper": 0..1 (1 open), "tcp": pose}
arm.limits()                      {"joints": {name: [min, max] deg}, "workspace": {axis: [min, max] m}, the box
                                  the fingertip must stay in, "speed_deg_s": the joint speed of a move at speed=1}
arm.velocity()                    {name: deg/s} for the joints and the gripper, as the motors report it
arm.torque()                      {name: N.m} for the joints and the gripper, as the motors report it;
                                  the gripper's rises when it squeezes something
arm.camera(name)                  latest frame of that camera, numpy uint8 HxWx3, for your code to process
arm.depth_cameras()               cameras with stereo depth (may be empty)
arm.depth(name)                   depth in metres, float32 HxW aligned with arm.camera(name); NaN = unknown
arm.points(name, frame="camera")  3D points, float32 HxWx3 metres, aligned with arm.camera(name); NaN = unknown.
                                  frame="camera": that camera's frame (x right, y down, z forward);
                                  frame="base": the arm's base frame (a calibrated camera only)
arm.calibrated_cameras()          cameras whose pose and intrinsics are known (may be empty)
arm.camera_pose(name)             4x4 camera-to-base transform T: p_base = T[:3,:3] @ p_cam + T[:3,3]
                                  (camera axes x right, y down, z forward); a gripper camera's is at the current joints
arm.camera_matrix(name)           3x3 pinhole intrinsics K: u = K[0][0]*x/z + K[0][2], v = K[1][1]*y/z + K[1][2]
arm.project(name, xyz)            pixel [u, v] of a base-frame point (or a list of points) in that camera
arm.pixel_to_plane(name, u, v, z=0.0)
                                  base-frame [x, y, z] where that pixel's ray meets the horizontal plane at height z
arm.fk(q=None)                    fingertip pose for joint vector q (default: current joints)
arm.ik(pose, seed=None)           {"q": [deg], "residual_m": float, "at_limit": [joint names]};
                                  raises if the pose is unreachable. Does not move the arm
arm.ik_line(start, end, n=20)     n joint vectors along the straight line between two poses
arm.move_joints(q, relative=False, speed=None)
                                  move through one joint vector or a list of them (waypoints);
                                  blocks until the arm arrives. `speed` scales the default (<= 1)
arm.set_gripper(opening)          0 closed, 1 open; blocks until done
arm.wait(seconds)                 hold still for that long, e.g. to let something settle
show(camera, crop=None)           attach a view of `camera` to this call's result so you can see it;
                                  crop = [x0, y0, x1, y1] in pixels zooms in
done(success, summary="")         end the episode, saying whether the goal was reached
np                                numpy

Joint vectors are lists of degrees in arm.joint_names() order, or {name: deg} dicts.
A pose is {"xyz": [x, y, z], "rpy": [roll, pitch, yaw]}: metres in the arm's base frame
(x forward, y left, z up, origin at the base on the table) and degrees. The fingertips are
the tool point. A top-down grasp is rpy [0, 90, yaw], fingers closing along the yawed y axis.

Every motion is checked before anything moves: joint limits, joint speed, and a workspace
box on the fingertip at every waypoint. A violation raises and the arm stays put.
print() output and the value of a final bare expression come back to you; images only
when you call show(). Between calls the arm holds still.

The code is ordinary Python. Besides np, OpenCV (cv2) and SciPy are installed, and you may
import them and the standard library.
""" + (f"One call may run for up to {CALL_LIMITS['exec_timeout_s']:g} s; past that it is killed, the arm stops and the\n"
         f"namespace is lost. Printed output past {CALL_LIMITS['max_output_chars']:,} characters is cut, and one call can\n"
         f"show() at most {CALL_LIMITS['show_per_call']} views.\n")

ROLE = """\
You control a robot arm. The user gives you a task and, usually, a goal image: the scene as it
should look when the task is done. Move the arm so that the real scene reaches that state.

You act only by calling the execute_code tool with Python source. Each call runs your code on
the robot and returns what it printed, any error, and the camera views it showed you. Keep
calling it until the scene matches the goal, then end the episode from your code with
done(True, summary), or with done(False, summary) if you cannot get there."""

# the system message of a model driving the harness (the runner sends it, the recorder stores it)
SYSTEM_PROMPT = ROLE + "\n\n" + NAMESPACE_DOC

EXECUTE_CODE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "execute_code",
        "description": "Run Python on the robot harness and get back its printed output, any "
                       "traceback, a status line, and the camera views it show()ed.\n\n" + NAMESPACE_DOC,
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Python source to run."}},
            "required": ["code"],
        },
    },
}
