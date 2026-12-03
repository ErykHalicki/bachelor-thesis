"""The reBot B601-DM in Genesis, commanded like the real follower.

Actions and observations use the follower's keys and units: `{motor}.pos` in
degrees, `.vel` in deg/s, `.torq` in N.m. Arm joints are the raw motor angles,
which equal the URDF joint angles (zero at the pose lerobot-calibrate homes to).
The gripper motor runs 0 deg (closed) to -270 deg (open); the sim maps that
linearly onto 0-5 cm of travel per finger.

The arm carries its own weight through Genesis' gravity compensation, as the
real one does through its feedforward, so `.torq` adds back the follower's own
gravity model to report what the motors would.

Colours come from the URDF. URDF cannot say how rough or metallic a part is, so
SURFACES does, and every scene that adds a B601 gets the same finish.
"""

from pathlib import Path

import genesis as gs
import numpy as np
from lerobot.robots.rebot_b601_follower.gravity_model import gravity_torque

URDF = Path(__file__).resolve().parents[3] / "external/rebot_urdf/urdf/ReBot_Arm_DM.urdf"
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
MOTORS = (*ARM, "gripper")
JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "finger_left", "finger_right")
OPEN_DEG = -270.0
TRAVEL_M = 0.05
M_PER_DEG = TRAVEL_M / OPEN_DEG
# The follower's MIT gains for the arm (RebotB601FollowerConfig), stiffer fingers
KP = (45.0, 45.0, 45.0, 8.0, 9.0, 8.0, 400.0, 400.0)
KV = (12.0, 12.0, 12.0, 1.0, 1.0, 1.0, 20.0, 20.0)
# Fingertips sit at the origin of end_link with the fingers along its -x, so
# end_link x pointing down is a top-down grasp. Genesis quats are wxyz.
TOP_DOWN = np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0])
HOME = {f"{m}.pos": 0.0 for m in MOTORS}
# (roughness, metallic) per material, matched on the end of each visual mesh's file name
# (colored_<link>_<part>_<material>.stl); the longest match wins
SURFACES = {
    "silver_trim": (0.3, 1.0),
    "anodized_grey": (0.4, 0.9),
    "plate_metal": (0.4, 0.9),
    "rack_metal": (0.3, 1.0),
    "hardware_black": (0.5, 0.6),
    "matte_black": (0.8, 0.0),
    "finger_black": (0.8, 0.0),
    "c270_b601_mount": (0.8, 0.0),
    "seeed_yellow": (0.4, 0.0),
    "travel_stop_yellow": (0.4, 0.0),
    "carriage_grey": (0.45, 0.0),
}


def surface_of(mesh_path) -> tuple[float, float]:
    stem = Path(mesh_path).stem
    return SURFACES[max((name for name in SURFACES if stem.endswith(name)), key=len)]


class B601:
    def __init__(self, scene, pos=(0.0, 0.0, 0.0)):
        self.entity = scene.add_entity(
            gs.morphs.URDF(file=str(URDF), pos=pos, fixed=True, links_to_keep=("end_link",)),
            material=gs.materials.Rigid(gravity_compensation=1.0, friction=1.5),
        )
        for vgeom in self.entity.vgeoms:
            vgeom.vmesh.surface.roughness, vgeom.vmesh.surface.metallic = surface_of(vgeom.metadata["mesh_path"])

    def configure(self):
        """Call after scene.build()."""
        self.dofs = [self.entity.get_joint(j).dofs_idx_local[0] for j in JOINTS]
        self.tcp = self.entity.get_link("end_link")
        self.entity.set_dofs_kp(np.array(KP), self.dofs)
        self.entity.set_dofs_kv(np.array(KV), self.dofs)

    def _targets(self, action):
        travel = np.clip(action["gripper.pos"] * M_PER_DEG, 0, TRAVEL_M)
        return np.array([*np.radians([action[f"{m}.pos"] for m in ARM]), travel, -travel])

    def send_action(self, action: dict[str, float]):
        self.entity.control_dofs_position(self._targets(action), self.dofs)

    def reset(self, action: dict[str, float] = HOME):
        """Teleport to `action` at rest and hold it there."""
        self.entity.set_dofs_position(self._targets(action), self.dofs, zero_velocity=True)
        self.send_action(action)

    def get_observation(self) -> dict[str, float]:
        q = self.entity.get_dofs_position(self.dofs).cpu().numpy()
        v = self.entity.get_dofs_velocity(self.dofs).cpu().numpy()
        # None right after a reset, until a step runs; the arm is then at rest on target
        f = self.entity.get_dofs_control_force(self.dofs)
        f = np.zeros_like(q) if f is None else f.cpu().numpy()
        pos = [*np.degrees(q[:6]), q[6] / M_PER_DEG]
        vel = [*np.degrees(v[:6]), v[6] / M_PER_DEG]
        torq = [*(f[:6] + gravity_torque(q[:6])), (f[6] - f[7]) * M_PER_DEG / np.radians(1)]
        return (
            {f"{m}.pos": float(x) for m, x in zip(MOTORS, pos)}
            | {f"{m}.torq": float(x) for m, x in zip(MOTORS, torq)}
            | {f"{m}.vel": float(x) for m, x in zip(MOTORS, vel)}
        )

    def solve_ik(self, pos, gripper_deg: float, quat=TOP_DOWN) -> dict[str, float]:
        """Action that puts the fingertips at `pos` with the gripper frame at `quat`."""
        q = self.entity.inverse_kinematics(link=self.tcp, pos=np.asarray(pos), quat=quat, dofs_idx_local=self.dofs[:6])
        arm = np.degrees(q[self.dofs[:6]].cpu().numpy())
        return {f"{m}.pos": float(a) for m, a in zip(ARM, arm)} | {"gripper.pos": gripper_deg}
