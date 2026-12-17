# B601 hardware lessons

What we learned debugging teleop and recording on the reBot B601-DM follower (Damiao motors over a CAN serial bridge) and the reBot Arm 102 leader (smart servos on a serial bus). The host was a Raspberry Pi 5 (4 cores) running lerobot v0.6.0. These are facts about the hardware and the failure modes; the fixes all live in our lerobot fork, on the branch the `external/lerobot` submodule tracks. The step-by-step investigation log was retired on 2026-12-04 (see git history).

## How it was isolated

A standalone driver that bypassed lerobot added one layer at a time:

1. a scripted wrist motion
2. one leader servo
3. all 7 leader servos
4. commanding all 7 follower joints
5. reading follower feedback

Every layer ran smoothly, and the full version ran faster than lerobot's loop. That localised the jitter to software overhead, not to the motors, the bus or the leader signal. When a symptom is unclear, rebuilding the loop outside the framework one layer at a time is the fastest route.

## Motors (Damiao, follower)

- **Control mode does not persist unless stored.** Writing the control-mode register only changes the runtime value. A motor left in the wrong mode (POS_VEL instead of MIT) makes connect fail with "control mode verify failed", or misreads command frames. Fix: write the mode, then store parameters to flash. Gravity compensation and teleop both need MIT.
- **Communication watchdog.** Each motor faults (status 0xD, comm-loss) if it gets no traffic for the timeout register's value, which defaults to 600 ms. It fires even when torque is disabled. We raised it to 60 s on all 7 motors and stored it to flash, so pauses (typing a task prompt between episodes) no longer fault the arm. If a motor is replaced or reset, this has to be set again.
- **Enable order.** Enabling motors early and then configuring the others one by one starves the early ones past the watchdog. The bus-wide "enable all" call is also unreliable on this bridge. Fix: configure and verify every motor first, then enable each one individually in a tight loop just before the control loop starts. Anything slow, such as the leader handshake, goes before arming the follower.
- **Latched faults survive an unclean exit.** Enable does not clear a fault. Clear errors on every motor before enabling, on connect and on re-enable, not only on disconnect.
- **Ctrl-C mid-transaction faults a motor.** A KeyboardInterrupt can land inside a CAN write, and repeated Ctrl-C can abort the disconnect cleanup itself. Fix: the first Ctrl-C only sets a stop flag that the loop checks at the top of each tick, and SIGINT is ignored while the disconnect sequence runs. A second Ctrl-C outside that window still force-exits.

## Leader (smart servos)

- **Batch-size limit on sync reads.** One sync read of more than 4 servo ids intermittently stalls for ~100 ms: 7 ids averaged 67 ms per call (max 107 ms), and some servos answered only 2-4% of the time. With 4 or fewer ids per call, every call takes 3-5 ms and is reliable. The ~100 ms is a fixed read timeout inside the compiled servo driver, and Python can't change it. Fix: read the 7 servos in two batches of at most 4.
- The bus comms are marginal: misses were spread across the back half of the chain (gripper always, wrist often). The likely causes are the USB-UART adapter, the trunk cable or connector, and running 1 Mbaud. Batching hides the problem completely, but suspect the cabling if read failures come back.
- Moving the leader read to a background thread did not help. The freeze is leader data that never arrives, not loop timing.

## Control loop

- lerobot's precise sleep busy-spins the last few ms of each tick, starving the serial reader threads. Per-tick terminal printing and DEBUG logging (around 240 writes a second) also stalled the loop. Use plain sleep and don't write to the terminal every tick.
- **macOS oversleeps every short sleep.** Timer coalescing (`kern.timer_coalesce_*`, 75-100 ms of slack) makes `time.sleep`, `select` and lerobot's `precise_sleep` all wake 70-100 ms late on the Mac: 25 ms asked took ~93 ms, so a 30 Hz loop on the Mac ran at ~10 Hz. A kqueue timer flagged NOTE_CRITICAL is exempt and wakes on time without spinning; our fork's `lerobot.utils.robot_utils.precise_sleep` uses it on macOS, so every lerobot loop and our session, remote teleop poll and camera stream hold their rate. On Linux (zima, eryk-pc), both `time.sleep` and lerobot's sleep land within ~0.1 ms (measured 2026-12-04).
- **GIL contention.** Camera reads, JPEG encoding and dataset writes in the same process delayed motor sends. Fix: the follower's motor connection runs in its own process (spawn). That process reads, smooths and sends at 100 Hz, and talks to the caller only through lock-free shared memory (goal position, present position with timestamp, last sent command) plus a small command queue for disable, enable and clear-error. A stall in the caller then holds the arm instead of dropping it.
- **Smoothing.** Sending raw leader targets to MIT joints is audibly jerky, because a step in position is a spike in commanded velocity. Fix: three cascaded first-order filters per joint inside the follower process (time constant 0.08 s by default; can be switched off). A jerk-clamped trajectory was tried first, but it chatters once the clamp saturates. Cascaded filters can't overshoot.
- **Disconnect ramps home.** Instead of cutting torque wherever the arm happens to be, disconnect eases every joint to the zero pose over a fixed 5 s (smoothstep, so every joint arrives at the same time), through the normal smoothed send path.

## Recording on the Pi

- **CPU budget, not scheduling.** One 1280x720 PNG write (compress level 1) takes ~150 ms. Three cameras at 30 fps need ~13.5 CPU-seconds per second, more than three times the Pi's 4 cores. No choice of thread or process count fixes that:
  - 12 writer threads (4 per camera) starved the CAN read: median 85 ms, about 8 Hz loops.
  - 1 thread per camera kept the loop fast but built a backlog that took minutes to drain at episode save.
- **Fix: JPEG as the intermediate frame format.** JPEG quality 85 takes ~11 ms per frame (13 times cheaper than PNG, about 1 CPU-second per second for three cameras). With 1 writer thread per camera, the loop median is 14 ms and the CAN read median 6 ms, as fast as teleop with no dataset attached. Our lerobot fork threads a JPEG option through the image writer, dataset writer and video encoder.
- **Video codec.** AV1 (lerobot's default) is too expensive on 4 ARM cores: streaming encode ran at 144 ms loops with 772 ms spikes. H.264 was 85 ms streaming. Use batch H.264 at episode end. It costs ~25-30 s per 20 s episode, the accepted price for smooth recording.
- **Flaky cameras degrade instead of crashing.** A transient USB camera read error (ENODEV) used to kill the camera's read thread after 10 failures, and then the session died. Camera read threads now retry forever with backoff and throttled warnings, and the follower serves each camera's last good frame on a failed read. It raises only if a camera never produced a frame.
- Control rate can be a whole multiple of the recording rate (e.g. control at 60 Hz, record every second tick). Since the JPEG fix it no longer matters on the Pi, but the option remains.
- **ZED at 1280x720 recorded at 15 fps (found 2026-12-14).** Every other recorded frame repeated the one before, and the video looked like it stuttered. The camera and the driver deliver 30 fps on their own, and the recording loop kept time. Two things caused it:
  - **The Pi 5 handles every USB interrupt on CPU 0.** When the video encoders also ran there, the ZED's USB transfers were serviced late. Frames arrived incomplete (in uvcvideo's debugfs stats, `/sys/kernel/debug/usb/uvcvideo/5-*/stats`, about 58 packets per frame instead of 107, with errors climbing), and the kernel dropped them. Plain CPU or memory load from other processes did not reproduce it. Fix: the real rig's configs set `keep_cpus_free: [0]`, and `main.py` pins the whole run to CPUs 1-3 (`thesis.utils.cpus`).
  - **x264's default preset.** It still cost frames with CPU 0 free: 23.5 fps, against 29.9 with `ultrafast` (`record_preset`, about 0.5 MB/s for three 640x360 streams).
  - Measured with a probe that records like the harness (three cameras, ZEDs downscaled to 640x360, streaming h264), counting the ZED's frame ids per tick: 15.0 fps as it was, 29.9 fps with both fixes. Inside the harness during an arm sweep, the reader thread ran at 29.1 fps.
  - Read the frame rate from frame ids, not from the video. lerobot encodes with a keyframe every 2 frames at CRF 30, so P-frames of slow motion decode almost identical to the frame before them and look like repeats. A real repeat is a P-frame that differs from its predecessor by ~0.01 mean grey level while the arm moves.
- **A lone dropped video frame desyncs the rest of the episode (found 2026-12-16).** lerobot's streaming encoder dropped a camera's frame when its queue (30 frames) was full, and a video's timestamps come from frame positions, so every later frame of that camera showed the scene 1 frame ahead of its row, adding up through the episode (21 frames, 0.7 s, by the end of one agent episode); the last rows had no frame and failed to decode. Nothing records where a drop happened, and a refill aligned from image and joint motion placed the gaps badly: the arm is still ~95% of the time. Fixes: the queue holds 300 frames (`record_encoder_queue_maxsize`), and the fork drops the whole row (all cameras and the state) when any queue is full, so videos always match the data. The ZED also went back to its native VGA (672x376, recorded at 640x360 via the agent's `record_size`): capturing 1280x720 only to downscale cost the Pi's CPU for nothing. Its lens calibration, fitted at HD, serves VGA by the factory's exact HD-to-VGA mapping (`Stereo.from_zed_conf`).
- **Torn ZED frames.** py-zed-open-capture <= 0.1.2 copied the frame after the C++ `getLastFrame()` had released its buffer lock, so a frame arriving mid-copy gave the top of the new frame over the bottom of the old one (rare: a handful in 5 minutes). 0.1.3 copies under the lock (`patches/locked-frame-copy.patch` in that repo), waits on a condition variable instead of polling, and returns `None` instead of the previous frame on timeout.

## ZED camera: lens and pose (2026-12-14)

The agent harness turns ZED depth into base-frame positions (`arm.locate`, `arm.points`). Two errors stacked up there, and each needed its own fix.

- **The factory lens calibration was wrong.** The ZED Mini's own conf (SN 13925480) had k1 −0.130 where a fit gives −0.346. After rectification the left and right rows were misaligned by 1.8 px at VGA and 4.1 px at HD (14 px at the image edges). That bent a flat table into a bowl, with patches 24° apart. Two causes were ruled out: the crop between resolutions (the VGA frame is the HD frame binned 2x2 and shifted) and the stereo matcher (SGBM and FoundationStereo agree to 0.5 px). Fix: the GUI's lens card (`utils/charuco.py`) fits the lens from a ChArUco board shown full screen on a laptop, sized from the screen the OS reports. Result: 26 pairs, 0.19 px rms, 63.05 mm baseline, 0.13 px median row error. It saves `configs/calibration/zed_left_stereo.conf` on zima (git-ignored), and depth prefers that file. Afterwards the table is flat to 0.75 mm rms.
- **The camera pose read heights about 5 cm too high and 4.5° tilted.** The pose came from clicked end-effector points (17 points, 11.7 px rms, about 1 cm). In the arm's frame that put the table 2.5–6.6 cm above z = 0, depending on where in the workspace. A grasp aimed at a T block's mid-height closed about 5 cm above it. The arm's z = 0 is taken to be the table surface, since the base sits on the table. The workspace floor (−0.005) assumes the same.
- **Fix: level the pose to the table.** Only the rotation about the camera's horizontal axes and the height are corrected; x, y and yaw keep the clicked calibration.
  1. Close the GUI so the harness is free. Start a throwaway episode (a scratch dataset, discarded after) and take `pts = arm.points("zed_left", "base")` with the table mostly clear.
  2. Keep the points inside the workspace (x 0.10–0.65, |y| < 0.45, z −0.10 to 0.20) and RANSAC a plane (6 mm inlier band). Refit it by SVD: centroid c, normal n with n_z > 0.
  3. Build the correction C, rotating about c: R is the smallest rotation taking n to +z (Rodrigues: axis n × z), and t = [c_x, c_y, 0] − R c. Each base-frame point p then becomes R p + t.
  4. The new pose is `C @ old_pose`. Save it through the control session's `save_camera_pose("zed_left", pose, note)`. That writes `configs/calibration/cameras.yaml` on zima and takes effect in the running harness at once. Back up the file first.
  5. Check it: refit the table and confirm the tilt is near 0° and z is near 0 across the workspace, then `locate` a known object.
  On 2026-12-14 the fit gave c (0.313, −0.207, 0.050) and n (−0.061, 0.049, 0.997). After the fix the tilt was 0.03° and the table read z within 0.3 mm of 0 everywhere. A T block's top moved from 0.078 to 0.025 m, while its x and y moved 1–2 mm. The camera moved 5 cm and its tilt changed by 3°. The old pose is kept on zima as `configs/calibration/cameras.yaml.bak-2026-12-14-before-table-level`.
- **Redo the levelling whenever the camera is re-clicked or moved.** A clicked calibration can leave the pose a few degrees off, as it did here. A quick table-touch check (not yet run): a fingertip sent to z = 0.01 over the table should stop about 1 cm above it.
- **Unrelated sag at the edge of reach.** Arm sag at full extension is a separate effect: far out (about 0.4–0.48 m) the fingertips sit 2.5–3 cm below where they are commanded. That is the arm, not the camera. Measure it before blaming the extrinsics.
