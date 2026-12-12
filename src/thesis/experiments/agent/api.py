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
    stop() -> str
        Halts motion now: queued waypoints are dropped and the arm holds where it is.
    status() -> str
        One line: episode, gripper, fingertip pose.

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

NAMESPACE_DOC = """\
Python runs in a namespace that persists across calls within an episode. It holds:

arm.joint_names()                 joint names, in the order joint vectors use
arm.cameras()                     camera names
arm.state()                       {"joints": {name: deg}, "gripper": 0..1 (1 open), "tcp": pose}
arm.camera(name)                  latest frame of that camera, numpy uint8 HxWx3, for your code to process
arm.depth_cameras()               cameras with stereo depth (may be empty)
arm.depth(name)                   depth in metres, float32 HxW aligned with arm.camera(name); NaN = unknown
arm.points(name)                  3D points, float32 HxWx3 metres in that camera's frame
                                  (x right, y down, z forward), aligned with arm.camera(name); NaN = unknown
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
"""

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
