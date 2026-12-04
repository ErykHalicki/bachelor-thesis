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
