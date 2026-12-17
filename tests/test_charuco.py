"""thesis.utils.charuco: Capture keeps still, new board views, and fit recovers a known stereo
pair from rendered boards; the .conf it writes loads in Stereo with the same baseline."""

import cv2
import numpy as np

from thesis.utils import charuco
from thesis.utils.stereo import Stereo

SQUARE = 0.024
SIZE = (1280, 720)
K = np.array([[780.0, 0, 642.0], [0, 778.0, 352.0], [0, 0, 1]])
BASELINE = 0.063
RLR = cv2.Rodrigues(np.array([0.002, -0.004, 0.001]))[0]
TLR = np.array([-BASELINE, 0.0004, -0.0002])


def render(image, R, t):
    scale = SQUARE * charuco.SQUARES[0] / image.shape[1]
    H = K @ np.c_[R[:, 0], R[:, 1], t] @ np.diag([scale, scale, 1.0])
    return cv2.cvtColor(cv2.warpPerspective(image, H, SIZE, flags=cv2.INTER_AREA, borderValue=255), cv2.COLOR_GRAY2RGB)


def views(n, seed=0):
    board = charuco.board().generateImage((charuco.SQUARES[0] * 200, charuco.SQUARES[1] * 200), marginSize=0, borderBits=1)
    centre = np.array([SQUARE * charuco.SQUARES[0] / 2, SQUARE * charuco.SQUARES[1] / 2, 0])
    rng = np.random.default_rng(seed)
    for _ in range(n):
        R = cv2.Rodrigues(rng.uniform(-0.45, 0.45, 3))[0]
        t = np.array([*rng.uniform(-0.12, 0.12, 2), rng.uniform(0.45, 0.7)]) - R @ centre
        yield render(board, R, t), render(board, RLR @ R, RLR @ t + TLR)


def test_capture_keeps_a_view_once_it_holds_still_and_never_the_same_view_twice():
    capture = charuco.Capture(SIZE, target=2, coverage=0.0)
    left, right = next(views(1))
    messages = [capture.step(left, right) for _ in range(5)]
    assert messages[:2] == ["hold still"] * 2 and messages[2] == "kept pair 1"
    assert messages[3:] == ["move the board somewhere new or tilt it"] * 2
    blank = np.full_like(left, 255)
    assert capture.step(blank, blank) == "board not seen by both eyes"
    assert len(capture.pairs) == 1 and not capture.done and capture.coverage() > 0


def test_fit_recovers_a_known_pair_and_the_conf_loads(tmp_path):
    det = charuco.detector()
    pairs = [(charuco.detect(det, a), charuco.detect(det, b)) for a, b in views(14)]
    result = charuco.fit(pairs, SQUARE, SIZE)
    assert result["pairs"] >= 12
    assert abs(result["baseline_mm"] - BASELINE * 1000) < 0.3
    assert result["row_error"]["fit"][0] < 0.2
    path = tmp_path / "zed_left_stereo.conf"
    path.write_text(charuco.conf_text(result["calib"], SIZE, "test"))
    stereo = Stereo.from_zed_conf(path, *SIZE, matcher="sgbm")
    assert abs(stereo.baseline - BASELINE) < 3e-4
    assert abs(stereo.K[0, 0] - K[0, 0]) < 3


def test_one_camera_capture_and_fit_recover_a_known_lens_and_the_yaml_loads(tmp_path):
    import pytest

    capture = charuco.Capture(SIZE, target=1, coverage=0.0, eyes=1)
    left, _ = next(views(1))
    assert [capture.step(left) for _ in range(3)][-1] == "kept view 1"
    assert capture.step(np.full_like(left, 255)) == "board not seen"
    det = charuco.detector()
    seen = [(charuco.detect(det, a), None) for a, _ in views(14)]
    result = charuco.fit_mono(seen, SQUARE, SIZE)
    assert result["views"] >= 12 and result["rms"] < 0.5
    np.testing.assert_allclose(result["K"], K, atol=4)
    path = tmp_path / "wrist_cam_lens.yaml"
    path.write_text(charuco.lens_yaml(result["K"], result["D"], SIZE, "test"))
    K2, D2 = charuco.read_lens_yaml(path, SIZE)
    np.testing.assert_allclose(K2, result["K"]) and np.testing.assert_allclose(D2, result["D"])
    with pytest.raises(ValueError, match="fitted at"):
        charuco.read_lens_yaml(path, (640, 360))


def test_a_conf_fitted_at_hd_serves_vga_as_the_factory_file_does(tmp_path):
    import configparser
    from pathlib import Path

    factory = Path(__file__).resolve().parents[1] / "assets/calibration/zed_SN13925480.conf"
    conf = configparser.ConfigParser()
    conf.optionxform = str
    conf.read(factory)
    for section in [s for s in conf.sections() if not s.endswith("_HD") and s.endswith(("_VGA", "_FHD", "_2K"))]:
        conf.remove_section(section)
    for key in [k for k in conf["STEREO"] if not k.endswith(("_HD", "Baseline", "TY", "TZ")) and "_" in k]:
        conf.remove_option("STEREO", key)
    hd_only = tmp_path / "hd_only.conf"
    with open(hd_only, "w") as f:
        conf.write(f)

    derived = Stereo.from_zed_conf(hd_only, 672, 376, matcher="sgbm")
    truth = Stereo.from_zed_conf(factory, 672, 376, matcher="sgbm")
    for a, b in zip(derived.calibration, truth.calibration):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_a_640x360_zed_is_vga_stretched_and_a_fit_there_round_trips(tmp_path):
    from pathlib import Path

    factory = Path(__file__).resolve().parents[1] / "assets/calibration/zed_SN13925480.conf"
    vga = Stereo.from_zed_conf(factory, 672, 376, matcher="sgbm")
    small = Stereo.from_zed_conf(factory, 640, 360, matcher="sgbm")
    sx, sy = 640 / 672, 360 / 376
    K = vga.calibration[0]
    np.testing.assert_allclose(small.calibration[0], [[K[0, 0] * sx, 0, (K[0, 2] + 0.5) * sx - 0.5],
                                                      [0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5], [0, 0, 1]])
    path = tmp_path / "fit.conf"
    path.write_text(charuco.conf_text(small.calibration, (640, 360)))
    again = Stereo.from_zed_conf(path, 640, 360, matcher="sgbm")
    for a, b in zip(again.calibration, small.calibration):
        np.testing.assert_allclose(a, b, atol=1e-9)
