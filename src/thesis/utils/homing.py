"""Walking the B601 follower home on a background thread, shared by the b601 scripts and the
lerobot eval backend so they can't drift on the part that decides whether the arm is left in a
safe state."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from thesis.utils.session import BLUE, announce

if TYPE_CHECKING:
    from lerobot.robots.rebot_b601_follower import RebotB601Follower


class Homing:
    """Handle for a home ramp running on its own thread.

    Call it to wait for the ramp and re-raise anything it hit; check `done` to
    poll instead, for a caller that has to keep servicing the arm meanwhile.
    """

    def __init__(self, thread: threading.Thread, failure: list):
        self._thread = thread
        self._failure = failure

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    def __call__(self) -> None:
        self._thread.join()
        if self._failure:
            raise self._failure[0]


def start_homing(robot: RebotB601Follower, play_sounds: bool) -> Homing:
    """Begin ramping the follower back to its calibration zero pose (gripper
    opened on the way, closed at the end) and return a callable that waits for
    it to finish.

    The ramp runs in the follower process; go_home() only waits on it. This
    thread is so the caller can get on with whatever comes next (video
    encoding, in the rollout session) instead of waiting too -- the ramp itself does not
    care what this process is doing. The caller must not write the goal
    meanwhile.

    The ramp itself is the one disconnect() uses (an eased interpolation at the
    follower's own send rate, so distance doesn't become speed) rather than a
    second implementation that could drift from it."""
    announce("Homing the arm...", BLUE, speak="Homing", play_sounds=play_sounds)
    failure = []

    def ramp() -> None:
        try:
            robot.go_home()
        except Exception as e:
            failure.append(e)

    thread = threading.Thread(target=ramp, name="b601-homing", daemon=True)
    thread.start()
    return Homing(thread, failure)
