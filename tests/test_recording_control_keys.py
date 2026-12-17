"""control_differences on the friction feedforward keys: a dataset recorded before they existed
recorded with them off."""

from thesis.datasets.recording import control_differences


def stored(**robot):
    return {"robot": {"mit_kp": [45.0], **robot}}


def test_an_old_dataset_appends_only_with_the_feedforward_off():
    assert control_differences(stored(), stored()) == []
    on = stored(friction_torque={"elbow_flex": 1.15}, friction_travel_deg=1.0, bias_torque={})
    assert control_differences(stored(), on) == ["friction_torque"]


def test_a_changed_table_or_travel_is_a_difference():
    on = stored(friction_torque={"elbow_flex": 1.15}, friction_travel_deg=1.0, bias_torque={"wrist_roll": 0.06})
    assert control_differences(on, on) == []
    assert control_differences(on, {**on, "robot": {**on["robot"], "friction_travel_deg": 0.5}}) == ["friction_travel_deg"]
    assert control_differences(on, {**on, "robot": {**on["robot"], "bias_torque": {}}}) == ["bias_torque"]


def test_no_stored_settings_compares_nothing():
    on = stored(friction_torque={"elbow_flex": 1.15})
    assert control_differences({}, on) == []


def test_record_downscale_halves_a_720p_camera_and_leaves_smaller_ones():
    from thesis.experiments.agent.server import record_downscale

    features = {"observation.images.zed_left": {"shape": (720, 1280, 3)},
                "observation.images.wrist_cam": {"shape": (360, 640, 3)},
                "observation.state": {"shape": (7,)}}
    assert record_downscale(features, 640) == {"observation.images.zed_left": (640, 360)}
    assert record_downscale(features, None) == {}


def test_record_size_takes_the_zed_vga_frame_to_exactly_640x360():
    import pytest

    from thesis.experiments.agent.server import record_downscale

    features = {"observation.images.zed_left": {"shape": (376, 672, 3)},
                "observation.images.wrist_cam": {"shape": (360, 640, 3)}}
    assert record_downscale(features, None, [640, 360]) == {"observation.images.zed_left": (640, 360)}
    with pytest.raises(ValueError, match="aspect"):
        record_downscale({"observation.images.cam": {"shape": (480, 640, 3)}}, None, [320, 180])
