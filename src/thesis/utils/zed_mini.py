"""The Stereolabs ZED Mini: its capture modes and its calibration file.

The camera captures one of four per-eye modes (RESOLUTIONS); our lerobot fork's ZedCamera also
serves any smaller size, captured at the smallest mode covering it and stretched to it
(`capture_size`, e.g. 640x360 from VGA's 672x376). MODES places each mode's pixels on the
sensor, so a calibration fitted at one mode serves the others.

Calibration lives in the .conf layout Stereolabs serves per camera (SN<serial>.conf, one
[LEFT_CAM_<mode>] / [RIGHT_CAM_<mode>] section per mode and a [STEREO] one): `stereo` reads one
into a thesis.utils.stereo.Stereo, and `conf_text` writes a ChArUco fit (thesis.utils.charuco)
in the same layout.
"""

import configparser
from pathlib import Path

import cv2
import numpy as np

RESOLUTIONS = {(2208, 1242): "2K", (1920, 1080): "FHD", (1280, 720): "HD", (672, 376): "VGA"}
# where each mode's pixels sit on the sensor: a mode pixel u is 2K pixel scale * u + offset
# (binning and crop; read off the factory .conf, whose sections follow it to the digit)
MODES = {(2208, 1242): (1, (0, 0)), (1920, 1080): (1, (144, 81)),
         (1280, 720): (2, (-173, -96)), (672, 376): (4, (-235, -126))}


def capture_size(width, height):
    """The mode a width x height image is stretched from: itself when it is a mode, else the
    smallest mode covering it (as the fork's ZedCamera captures it)."""
    if (width, height) in RESOLUTIONS:
        return (width, height)
    fits = [r for r in RESOLUTIONS if r[0] >= width and r[1] >= height]
    if not fits:
        raise ValueError(f"no ZED Mini mode covers {width}x{height}; modes: {sorted(RESOLUTIONS)}")
    return min(fits, key=lambda r: r[0] * r[1])


def stereo(path, width, height, source_resolution=None, **kw):
    """A Stereo from a ZED Mini .conf, for images of width x height: a native mode, or a size
    stretched from the smallest native one covering it (the fork's ZedCamera, e.g. 640x360
    from VGA). The calibration is read from the file's `source_resolution` section ("HD",
    "VGA", ...; default the image's own native mode if the file has it, else the largest
    it has) and carried to the image through MODES. The pair is rectified as at the
    source size and that rectified view scaled to the image, since a lens model holds only
    over the field it was fitted on."""
    import cv2

    from thesis.utils.stereo import Stereo

    width, height = int(width), int(height)
    native = capture_size(width, height)
    conf = configparser.ConfigParser()
    if not conf.read(Path(path)):
        raise FileNotFoundError(f"stereo calibration {path} not found")
    have = [size for size, name in RESOLUTIONS.items() if f"LEFT_CAM_{name}" in conf]
    if source_resolution is not None:
        source = next((size for size, name in RESOLUTIONS.items() if name == source_resolution), None)
        if source not in have:
            raise ValueError(f"{path} has no {source_resolution} calibration")
    elif native in have:
        source = native
    elif have:
        source = max(have, key=lambda r: r[0] * r[1])
    else:
        raise ValueError(f"{path} has no ZED calibration section")
    res = RESOLUTIONS[source]
    # source pixel -> sensor (2K grid) -> native pixel -> stretched pixel, per axis: u' = a u + b
    (ks, os), (kn, on) = MODES[source], MODES[native]
    sx, sy = width / native[0], height / native[1]
    a = np.array([ks / kn * sx, ks / kn * sy])
    b = np.array([((os[0] - on[0]) / kn + 0.5) * sx - 0.5, ((os[1] - on[1]) / kn + 0.5) * sy - 0.5])

    def cam(side):
        s = conf[f"{side}_CAM_{res}"]
        K = np.array([[float(s["fx"]), 0, float(s["cx"])], [0, float(s["fy"]), float(s["cy"])], [0, 0, 1]])
        # the five-coefficient model zed-open-capture rectifies with
        D = np.array([float(s[k]) for k in ("k1", "k2", "p1", "p2", "k3")])
        return K, D

    # as zed-open-capture builds it: R from the Rodrigues vector (RX, CV, RZ), and the
    # right camera sits `Baseline` mm to the left camera's right
    st = conf["STEREO"]
    rvec = np.array([float(st[f"RX_{res}"]), float(st[f"CV_{res}"]), float(st[f"RZ_{res}"])])
    R, _ = cv2.Rodrigues(rvec)
    T = np.array([-float(st["Baseline"]), float(st["TY"]), float(st["TZ"])]) / 1000.0
    (K1s, D1), (K2s, D2) = cam("LEFT"), cam("RIGHT")
    if source == (width, height):
        return Stereo(K1s, D1, K2s, D2, R, T, source, **kw)

    def carry(K):
        K = K.copy()
        K[0, 0], K[1, 1] = K[0, 0] * a[0], K[1, 1] * a[1]
        K[0, 2], K[1, 2] = K[0, 2] * a[0] + b[0], K[1, 2] * a[1] + b[1]
        return K

    _, _, P1, P2, *_ = cv2.stereoRectify(K1s, D1, K2s, D2, source, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    scale = min(width / source[0], height / source[1])
    shift = np.array([(width - source[0] * scale) / 2, (height - source[1] * scale) / 2]) + (scale - 1) * 0.5
    rectified = []
    for P in (P1, P2):
        P = P.copy()
        P[:2, :] *= scale
        P[:2, 2] += shift
        rectified.append(P)
    return Stereo(carry(K1s), D1, carry(K2s), D2, R, T, (width, height), rectified=rectified, **kw)


def _num(x):
    return repr(float(x))


def conf_text(calib, size, note=""):
    """`calib` (K1, D1, K2, D2, R, T) as a ZED Mini .conf, in the R, T convention `stereo`
    reads, for images of `size` (w, h): a mode, or a size stretched from one."""

    # a size stretched from a native one (640x360 from VGA) is written as that native one
    native = capture_size(*(int(n) for n in size))
    res = RESOLUTIONS[native]
    K1, D1, K2, D2, R, T = (np.asarray(v, dtype=float) for v in calib)
    sx, sy = size[0] / native[0], size[1] / native[1]

    def unstretch(K):
        K = K.copy()
        K[0, 0], K[1, 1] = K[0, 0] / sx, K[1, 1] / sy
        K[0, 2], K[1, 2] = (K[0, 2] + 0.5) / sx - 0.5, (K[1, 2] + 0.5) / sy - 0.5
        return K

    K1, K2 = unstretch(K1), unstretch(K2)
    T, rvec = T.ravel(), cv2.Rodrigues(R)[0].ravel()
    lines = [f"# {line}" for line in str(note).splitlines()]
    for side, K, D in (("LEFT", K1, D1), ("RIGHT", K2, D2)):
        lines += [f"[{side}_CAM_{res}]", f"fx={_num(K[0, 0])}", f"fy={_num(K[1, 1])}", f"cx={_num(K[0, 2])}", f"cy={_num(K[1, 2])}"]
        lines += [f"{k}={_num(v)}" for k, v in zip(("k1", "k2", "p1", "p2", "k3"), D.ravel())] + [""]
    lines += ["[STEREO]", f"Baseline={_num(-T[0] * 1000)}", f"TY={_num(T[1] * 1000)}", f"TZ={_num(T[2] * 1000)}",
              f"RX_{res}={_num(rvec[0])}", f"CV_{res}={_num(rvec[1])}", f"RZ_{res}={_num(rvec[2])}"]
    return "\n".join(lines) + "\n"
