"""The B601's end-effector chain as the agent harness takes it (thesis.utils.kinematics,
experiments/agent/arm.py), for tests that drive a simulated arm of that shape."""

EFFECTOR = {
    "urdf": "assets/rebot_urdf/urdf/ReBot_Arm_DM.urdf",
    "tool_link": "end_link",
    "joints": {"joint1": "shoulder_pan.pos", "joint2": "shoulder_lift.pos",
               "joint3": "elbow_flex.pos", "joint4": "wrist_flex.pos",
               "joint5": "wrist_yaw.pos", "joint6": "wrist_roll.pos"},
    "gripper": {"key": "gripper.pos", "closed": 0.0, "open": -270.0, "width_m": 0.10},
    "workspace": {"x": [0.05, 0.8], "y": [-0.4, 0.4], "z": [-0.005, 0.5]},
}
# a camera mounted on the gripper, behind the fingers and looking along them
WRIST_CAMERA = {"pos": [-0.1088, 0.0010, 0.0717], "lookat": [-0.0644, 0.001, 0.0486],
                "up": [0.462, 0.0, 0.887], "fov": 28.6}
