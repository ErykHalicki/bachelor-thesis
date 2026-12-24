"""The control thread: the only code that touches the robot once the harness is up.

A tick reads an observation, keeps a copy as the latest, and sends the next queued
waypoint, or the hold target when nothing is queued. A waypoint becomes the hold target once
sent, so a motion ends held where it was commanded to.

What happens while the model thinks is set by `record_idle`:

    True    every tick is a frame, the thinking included: the scene keeps going meanwhile
            (a weak grasp slips, a person reaches in) and the dataset shows it. The thread
            ticks at `fps` (paced with `precise_sleep`); a simulator steps once per tick, so
            its world runs on as the real one does (one that cannot keep up runs slower than
            the wall clock, and its frames are sim time).
    False   only ticks that execute a motion (a waypoint, a gripper move, a wait) are frames,
            so the dataset is robot time and thinking leaves no frames. A real arm must keep
            being commanded, so it goes on ticking at `fps` without recording; a robot whose
            time stands still between ticks (`pausable`, a simulator's privileged.pause) does
            not tick at all, its world frozen while the model thinks, and steps as fast as it
            can during a motion.

Other threads talk to it through a small API:

    execute(targets)        queue tick-by-tick targets, block until all are sent
    stop()                  drop the queue; if that cut a motion short, hold the measured joints
    hold(target)            replace the hold target
    follow(on)              while on, the hold target is the measured joints, every tick (a
                            compliant arm moved by hand keeps its goal where the hand put it)
    enqueue_events(rows)    transcript rows for the next recorded frame
    call(fn)                run fn(robot) on the control thread between ticks
    reset_scene()           the robot's own reset, or homing for an operator's reset
    set_recorder(recorder)  the dataset frames go to (between episodes)
    begin_recording / end_recording, then save_recording(verdict) or discard_recording()

`call` exists because a simulator is not thread-safe: anything else that reads the robot
(a goal render, a reset) runs on this thread between ticks, and nothing else moves the
arm meanwhile. A real arm homes the same way, so sending pauses while it ramps.

Transcript rows ride on the next recorded frame. Without idle frames, rows queued after an
episode's last motion go on one extra held frame recorded when the episode ends.

An ended episode stays in the recorder's buffer until it is saved or discarded, so its
verdict can come later: with outcome columns every frame is recorded with next.done and
next.success False, and save_recording(verdict) sets them on the last frame (True and the
verdict). An episode saved without a verdict has no done frame.

Errors on the control thread are logged, the motion is dropped and the arm held, and the
thread keeps running unless the robot has disconnected. The error is kept for the next
caller (`take_error`), and an `execute` in flight raises it.
"""

import threading
import time
import traceback
from collections import deque

import cv2
import numpy as np

from thesis.datasets.recording import OUTCOME_FEATURES  # noqa: F401 - re-exported for server.py


class Stopped(RuntimeError):
    """The motion was interrupted by stop() before it finished."""


class ControlError(RuntimeError):
    """The control thread failed while a motion was in flight."""


EVENTS_FEATURE = {"dtype": "language", "shape": (1,), "names": None}


class Controller:
    def __init__(self, robot, fps, obs_features, action_names, recorder=None, outcome=False,
                 record_idle=True, pausable=False, record_sizes=None):
        self.robot = robot
        self.record_idle = bool(record_idle)
        self.frozen = bool(pausable) and not self.record_idle
        self.force_record = False
        self.fps = float(fps)
        self.obs_features = obs_features
        self.record_sizes = dict(record_sizes or {})
        self.action_names = list(action_names)
        self.recorder = recorder
        self.cond = threading.Condition()
        self.queue = deque()
        self.hold_target = None
        self.latest = None
        self.latest_frame = None
        self.generation = 0
        self.halted = False
        self.sent = 0
        self.error = None
        self.alive = True
        self.requests = deque()
        self.events = []
        self.outcome = bool(outcome)
        self.following = False
        self.recording = False
        self.task = None
        self.frames = 0
        self.rec_lock = threading.Lock()
        self._closing = False
        obs = robot.get_observation()
        self.latest = dict(obs)
        self.hold_target = self._measured(obs)
        self.thread = threading.Thread(target=self._loop, name="agent-control", daemon=True)
        self.thread.start()

    def _measured(self, obs, base=None):
        """The target that holds the arm where `obs` measured it (absolute joint targets);
        a key the observation lacks keeps its value in `base`, else 0."""
        base = base or {}
        return {k: float(obs[k]) if k in obs else float(base.get(k, 0.0)) for k in self.action_names}

    def _loop(self):
        period = 1.0 / self.fps
        from lerobot.utils.robot_utils import precise_sleep

        while not self._closing:
            t0 = time.perf_counter()
            with self.cond:
                if self.frozen and not (self.queue or self.requests or self.force_record):
                    self.cond.wait(0.1)
                    continue
                request = self.requests.popleft() if self.requests else None
            if request is not None:
                self._serve_request(request)
                continue
            try:
                self._tick()
            except Exception as err:  # noqa: BLE001 - the thread outlives a bad tick
                traceback.print_exc()
                with self.cond:
                    self.error = err
                    self.queue.clear()
                    self.generation += 1
                    if self.latest is not None:
                        self.hold_target = self._measured(self.latest, self.hold_target)
                    self.cond.notify_all()
                if not getattr(self.robot, "is_connected", True):
                    print("control thread: the robot disconnected; stopping", flush=True)
                    with self.cond:
                        self.alive = False
                        self.cond.notify_all()
                    return
            if not self.frozen:
                precise_sleep(max(0.0, period - (time.perf_counter() - t0)))
        with self.cond:
            self.alive = False
            self.cond.notify_all()

    def _serve_request(self, request):
        fn, done, box = request
        try:
            box["result"] = fn(self.robot)
        except BaseException as err:  # noqa: BLE001 - handed back to the caller
            box["error"] = err
        finally:
            done.set()

    def _tick(self):
        obs = self.robot.get_observation()
        with self.cond:
            popped = bool(self.queue)
            if popped:
                target = self.queue.popleft()
            elif self.following:
                target = self._measured(obs, self.hold_target)
            else:
                target = self.hold_target
            self.hold_target = target
            record = self.recording and (self.record_idle or popped or self.force_record)
            self.force_record = False
            self.latest = dict(obs)
            self.latest_frame = self.frames if record else None
        self.robot.send_action(dict(target))
        with self.rec_lock:
            if record and self.recording:
                with self.cond:
                    events, self.events = self.events, []
                try:
                    added = self.recorder.add_frame(self._frame(obs, target, events))
                except Exception:
                    # one bad frame would fail every tick after it; the episode stops recording
                    self.recording = False
                    raise
                if added is False:
                    # the encoder had no room, so the whole row was dropped (never one camera's
                    # frame alone); its transcript rows ride on the next one
                    with self.cond:
                        self.events[:0] = events
                else:
                    self.frames += 1
        with self.cond:
            self.sent += popped
            self.cond.notify_all()

    def _frame(self, obs, target, events):
        from lerobot.utils.feature_utils import build_dataset_frame

        frame = build_dataset_frame(self.obs_features, obs, "observation")
        for key, (w, h) in self.record_sizes.items():
            frame[key] = cv2.resize(np.asarray(frame[key]), (w, h), interpolation=cv2.INTER_AREA)
        frame["action"] = np.array([target[n] for n in self.action_names], dtype=np.float32)
        frame["task"] = self.task
        frame["language_events"] = list(events)
        if self.outcome:
            frame["next.done"] = np.array([False])
            frame["next.success"] = np.array([False])
        return frame

    def _check_alive(self):
        if self.halted:
            raise ControlError("the harness is shutting down")
        if not self.alive:
            raise ControlError(f"the control thread has stopped ({self.error!r})")

    def halt(self):
        """stop(), and refuse every motion and request from now on (shutdown)."""
        with self.cond:
            self.halted = True
        self.stop()

    def call(self, fn, timeout=None):
        """fn(robot) run on the control thread between ticks; its result, or its error raised."""
        self._check_alive()
        done, box = threading.Event(), {}
        with self.cond:
            self.requests.append((fn, done, box))
            self.cond.notify_all()
        if not done.wait(timeout):
            raise TimeoutError("the control thread did not serve the request in time")
        if "error" in box:
            raise box["error"]
        return box.get("result")

    def latest_observation(self):
        """(observation, recorded frame index or None): a shallow copy of the newest one."""
        self._check_alive()
        with self.cond:
            return dict(self.latest), self.latest_frame

    def commanded(self):
        """The target the arm is being held at (the last one sent)."""
        with self.cond:
            return dict(self.hold_target)

    def take_error(self):
        """The control thread's last error, cleared; None if there was none."""
        with self.cond:
            err, self.error = self.error, None
        return err

    def execute(self, targets):
        """Send `targets` (dicts action key -> value) on consecutive ticks; block until the
        last has gone out and return the newest observation. Raises Stopped when stop() cut
        it short, ControlError when the control thread failed meanwhile."""
        self._check_alive()
        with self.cond:
            self._check_alive()
            generation = self.generation
            self.error = None
            goal = self.sent + len(targets)
            self.queue.extend({k: float(t.get(k, self.hold_target[k])) for k in self.action_names}
                              for t in targets)
            self.cond.notify_all()
            while self.sent < goal and self.generation == generation and self.alive:
                self.cond.wait(0.5)
            if self.generation != generation:
                if self.error is not None:
                    raise ControlError(f"control thread error: {self.error!r}")
                raise Stopped("the motion was stopped before it finished")
            self._check_alive()
            return dict(self.latest)

    def stop(self):
        """Drop queued waypoints. If that cut a motion short, hold the latest measured
        joints; otherwise keep holding the commanded target, so a joint still catching up
        (a slow gripper) finishes its move instead of freezing where it was measured."""
        with self.cond:
            cut = bool(self.queue)
            self.queue.clear()
            self.generation += 1
            if cut and self.latest is not None:
                self.hold_target = self._measured(self.latest, self.hold_target)
            self.cond.notify_all()

    def hold(self, target):
        with self.cond:
            self.hold_target = {**self.hold_target, **{k: float(v) for k, v in target.items()}}

    def follow(self, on):
        """While on, every tick holds the measured joints (a compliant arm moved by hand).
        Turning it off holds where the arm was last measured."""
        with self.cond:
            self.following = bool(on)
            self.queue.clear()
            self.generation += 1
            if self.latest is not None:
                self.hold_target = self._measured(self.latest, self.hold_target)
            self.cond.notify_all()

    def set_recorder(self, recorder, outcome):
        """Record into `recorder` from the next episode on (`outcome`: it has next.done /
        next.success). Only between episodes."""
        with self.rec_lock:
            if self.recording:
                raise RuntimeError("cannot switch datasets while an episode is recording")
            self.recorder, self.outcome = recorder, bool(outcome)

    def enqueue_events(self, rows):
        """Transcript rows stored on the next recorded frame (dropped when not recording)."""
        with self.cond:
            if self.recording:
                self.events.extend(rows)

    def reset_scene(self, self_resetting):
        """Put the scene back and hold the arm at home. A robot that resets its own scene
        does so on its next observation after go_home(); otherwise the arm ramps home while
        sending pauses, for the operator to reset the scene."""
        def reset(robot):
            if self_resetting:
                robot.go_home()
            else:
                from thesis.utils.homing import start_homing

                start_homing(robot, False)()
            obs = robot.get_observation()
            with self.cond:
                self.queue.clear()
                self.generation += 1
                self.latest = dict(obs)
                self.latest_frame = None
                self.hold_target = self._measured(obs, self.hold_target)
                self.cond.notify_all()
            return obs

        return self.call(reset)

    def begin_recording(self, task, events=()):
        """Start appending frames, `events` on the first one."""
        if self.recorder is None:
            return
        with self.rec_lock:
            if self.recorder.has_pending_frames():
                self.recorder.clear_episode_buffer()
            with self.cond:
                self.events = list(events)
                self.latest_frame = None
            self.task, self.frames, self.recording = task, 0, True

    def end_recording(self, flush_timeout=5.0):
        """Stop appending frames, keeping the episode in the buffer for save_recording or
        discard_recording. Waits (briefly) for queued transcript rows to land on a frame
        (without idle frames, an extra held frame carries them), and pads an episode to two
        frames. Returns the frames recorded."""
        if self.recorder is None:
            return 0
        deadline = time.monotonic() + flush_timeout
        with self.cond:
            # at least two frames: lerobot cannot append a one-frame video to a chunk file
            while (self.recording and self.alive and (self.events or self.frames < 2)
                   and time.monotonic() < deadline):
                self.force_record = True
                self.cond.notify_all()
                self.cond.wait(0.1)
        with self.rec_lock:
            self.recording = False
            frames = self.frames
        with self.cond:
            self.events = []
        return frames

    def save_recording(self, verdict=None, events=()):
        """Save the ended episode; with outcome columns its last frame is marked done with
        next.success = `verdict`, or left undone when `verdict` is None. `events` are transcript
        rows added to its last frame. Returns its episode index, None when nothing was recorded."""
        if self.recorder is None or not self.recorder.has_pending_frames():
            return None
        if self.outcome and verdict is not None:
            buffer = self.recorder.writer.episode_buffer
            buffer["next.done"][-1] = np.array([True])
            buffer["next.success"][-1] = np.array([bool(verdict)])
        if events:
            rows = self.recorder.writer.episode_buffer["language_events"]
            rows[-1] = [*(rows[-1] or []), *events]
        index = self.recorder.num_episodes
        self.recorder.save_episode()
        return index

    def discard_recording(self):
        """Drop the ended episode's frames."""
        if self.recorder is not None and self.recorder.has_pending_frames():
            self.recorder.clear_episode_buffer()

    def close(self, timeout=5.0):
        self._closing = True
        self.thread.join(timeout)
