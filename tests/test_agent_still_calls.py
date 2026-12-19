"""After agent.max_still_calls calls in a row that leave the arm still, a model's call may not
read a camera until it has moved the arm."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from thesis.experiments.agent.arm import Arm
from thesis.experiments.agent.server import Harness


def _guarded(name, must_move, moved=False):
    arm = SimpleNamespace(must_move=must_move, moved=moved)
    return Arm._until_moved.__get__(arm)(name, lambda *a, **k: "read")


def test_a_camera_read_is_refused_only_while_the_call_must_move_and_has_not():
    with pytest.raises(RuntimeError, match="must move it"):
        _guarded("arm.locate", must_move=2)("cup")
    assert _guarded("arm.locate", must_move=0)("cup") == "read"
    assert _guarded("arm.locate", must_move=2, moved=True)("cup") == "read"


def test_show_is_refused_for_a_camera_but_not_for_an_image_the_code_has():
    with pytest.raises(RuntimeError):
        _guarded("show", must_move=2)("wrist_cam")
    with pytest.raises(RuntimeError):
        _guarded("show", must_move=2)(view="wrist_cam")
    assert _guarded("show", must_move=2)(np.zeros((4, 4), np.uint8)) == "read"


class _Arm:
    def __init__(self, moves):
        self.moves, self.moved, self.must_move, self.required = list(moves), False, 0, []

    def begin_call(self):
        self.moved, self.must_move = False, 0

    def end_call(self):
        return [], None


def _harness(moves, limit=2):
    arm = _Arm(moves)

    def run(code):
        arm.required.append(arm.must_move)
        arm.moved = arm.moves.pop(0)
        return SimpleNamespace(output="ok", error="", timed_out=False)

    fake = SimpleNamespace(
        lock=threading.Lock(), active=True, calls=0, still_calls=0, last_return=None,
        opts={"max_output_chars": 4000, "exec_timeout_s": 60, "call_views": False, "max_still_calls": limit},
        controller=SimpleNamespace(enqueue_events=lambda rows: None, stop=lambda: None),
        sandbox=SimpleNamespace(run=run), arm=arm,
        _surface_control_error=lambda: None, _live=lambda entry: None, _status_line=lambda: "status",
        _encode=lambda shown: ([], []))
    return fake


def test_the_call_after_two_still_ones_must_move_and_a_move_resets_the_count():
    fake = _harness([False, False, False, True, False])
    outs = [Harness.execute_code(fake, "x", intent="Check: ...") for _ in range(5)]
    assert fake.arm.required == [0, 0, 2, 3, 0]
    assert "next one must move" in outs[1]["output"]
    assert "next one must move" not in outs[0]["output"] + outs[2]["output"] + outs[3]["output"]


def test_a_person_at_a_repl_and_a_limit_of_zero_are_never_held():
    fake = _harness([False] * 4)
    for _ in range(4):
        Harness.execute_code(fake, "x")
    assert fake.arm.required == [0, 0, 0, 0]
    fake = _harness([False] * 4, limit=0)
    for _ in range(4):
        Harness.execute_code(fake, "x", intent="Check: ...")
    assert fake.arm.required == [0, 0, 0, 0]
