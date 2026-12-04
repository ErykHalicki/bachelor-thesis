# ReBot Arm DM Mechanical Description Package

> Copied from [Seeed-Projects/reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm)
> `Rebot_Arm_description/DM` at `a7caa52`, CERN-OHL-W-2.0 (`LICENSE`). Local changes:
> `urdf/ReBot_Arm_DM.urdf` uses the segmented `mujoco_collision/` and `shared/` finger
> meshes as collisions, so the gap between the fingers stays open for physics engines
> that convexify, and adds a fixed `camera_mount` link on the gripper base carrying the
> C270 wrist-camera mount (`meshes/visual/c270_b601_mount.stl`, from LeWAM, placed by hand).
> Used by `src/thesis/envs` (Genesis, and the kinematics behind gravity compensation).

<p align="center">
  <strong>
    <a href="./README_zh.md">简体中文</a> &nbsp;|&nbsp;
    <a href="./README.md">English</a>
  </strong>
</p>

This directory contains the self-contained B601-DM mechanical description resources. See the parent [`README.md`](../README.md) for the overall RS/DM differences and cross-engine reuse guidance.

```text
DM/
├── mjcf/                 # MJCF XML and source metadata
├── urdf/
│   └── ReBot_Arm_DM.urdf
└── meshes/
    ├── visual/             # Parts used only for URDF rendering and colors
    ├── collision/          # Complete URDF collision meshes
    ├── shared/             # Shared by URDF rendering and MuJoCo collision
    └── mujoco_collision/   # Segmented MuJoCo finger-collision meshes
```

- `urdf/ReBot_Arm_DM.urdf` is the current main DM model and defines both the arm and gripper.
- `meshes/visual/` contains 30 material-separated parts used only for URDF rendering and colors.
- `meshes/collision/` contains 10 complete URDF collision meshes.
- `meshes/shared/` contains four finger-carriage and travel-stop meshes shared by URDF rendering and MuJoCo collision.
- `meshes/mujoco_collision/` contains six MuJoCo collision meshes for the front, middle, and rear segments of both fingers.
- The URDF uses `../meshes/...` relative paths and does not depend on ROS package URIs. Copy the complete `DM/` directory to use it.
- The ROS 2 runtime model remains in `reBotArm_ros2_DM/src/rebotarm_bringup/description/`. Compare and synchronize the two locations after model updates.

For example, load it from the repository root with:

```python
from pathlib import Path

urdf_path = Path("Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf")
```

## MJCF / MuJoCo

The complete model and scene XML files are in [`mjcf/`](mjcf/). Copy this entire arm directory to preserve relative mesh references. See the parent [MuJoCo instructions](../README.md#mujoco) for model selection, loading and validation. Source commits and hashes are in [`../source.json`](../source.json). Existing DigitalTwin runtime projects are unchanged.
