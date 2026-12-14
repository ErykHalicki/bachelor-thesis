"""Sandbox.interrupt ends a running call at once, keeping what it printed, and the next call
runs in a fresh child."""

import threading
import time

from thesis.utils.sandbox import Sandbox


def test_interrupt_ends_a_running_call_and_the_next_one_runs():
    box = Sandbox({}, preamble="import time", timeout_s=60)
    try:
        threading.Timer(1.0, box.interrupt).start()
        t0 = time.monotonic()
        result = box.run("print('before')\ntime.sleep(30)")
        assert time.monotonic() - t0 < 10
        assert result.timed_out and "Interrupted" in (result.error or "") + (result.output or "")
        assert box.run("print(1 + 1)").output.strip() == "2"
    finally:
        box.close()
