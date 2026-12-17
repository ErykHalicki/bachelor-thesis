"""A row the recorder drops whole (its encoder queue was full) is not counted as a frame, and
the transcript rows that were riding on it land on the next row that is recorded."""

import time

import pytest

pytest.importorskip("lerobot")

from thesis.experiments.agent.controller import Controller  # noqa: E402


class Robot:
    def get_observation(self):
        return {"a.pos": 0.0}

    def send_action(self, action):
        return action


class Recorder:
    """Drops the first `drop` rows, as the fork's writer does when an encoder queue is full."""

    def __init__(self, drop):
        self.drop, self.rows = drop, []

    def add_frame(self, frame):
        if self.drop:
            self.drop -= 1
            return False
        self.rows.append(frame)
        return True

    def has_pending_frames(self):
        return bool(self.rows)


def test_a_dropped_rows_transcript_rides_on_the_next_recorded_row():
    recorder = Recorder(drop=3)
    features = {"observation.state": {"dtype": "float32", "shape": (1,), "names": ["a.pos"]}}
    controller = Controller(Robot(), 100, features, ["a.pos"], recorder)
    try:
        controller.begin_recording("t", events=[{"role": "user", "content": "go"}])
        deadline = time.monotonic() + 5
        while len(recorder.rows) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        frames = controller.end_recording()
    finally:
        controller.close()
    assert recorder.drop == 0
    assert recorder.rows[0]["language_events"] == [{"role": "user", "content": "go"}]
    assert all(row["language_events"] == [] for row in recorder.rows[1:])
    assert frames == len(recorder.rows)
