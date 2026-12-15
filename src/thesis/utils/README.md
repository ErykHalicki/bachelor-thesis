# utils

Cross-cutting helpers called as hooks by the training loop: wandb logging, checkpoint I/O, viz, sync. `wandb.py` is the only wandb-aware module.

`normalize.py` and `augment.py` are source wrappers rather than loop hooks: `build_dataset` stacks them around a backend, and both operate only on the batch dict, so neither knows which backend produced it.

`cameras.py` is unrelated to the training loop: ZED/webcam device-detection shared by the hardware scripts under `scripts/` and `debug/hardware/` (both under `src/thesis/`).

`cpus.py` pins the process off CPUs it should leave free: on the Pi 5, CPU 0 handles every USB interrupt, and recording threads there make the ZED drop frames (`keep_cpus_free` in the real rig's eval configs).

`kinematics.py` is a URDF chain's forward and inverse kinematics in numpy (an embodiment's `effectors:` entry describes the chain). `sandbox.py` runs model-written Python in a child process with a namespace that persists across calls, calling back into functions the parent injects. `stereo.py` computes depth and 3D points from a calibrated stereo pair, read from a ZED factory calibration file, with NVIDIA's Fast-FoundationStereo (the `external/fast-foundationstereo` submodule, weights from `scripts/fetch_stereo_weights.py`) or OpenCV SGBM, run here or on another machine's `scripts/serve.py` (`server:` in the `stereo:` block) (an embodiment's `stereo:` block names the pair; the agent harness serves it as `arm.depth()`). `charuco.py` calibrates a stereo pair's lenses from a ChArUco board shown full screen on a laptop: the board, the choice of which views to keep, and the fit, written as a ZED-style `.conf` (the agent GUI's lens card, through the harness).
