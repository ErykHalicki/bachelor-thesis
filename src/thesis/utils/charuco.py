"""Lens calibration of a stereo pair or a single camera with a ChArUco board shown full screen
on a laptop: the board, finding it in a frame, choosing which views to keep while it is moved
around, and the fit (fit for a pair, fit_mono for one camera). The agent harness runs a Capture on its own frames
(Harness.lens_calibration, the GUI's lens card), so nothing else has to open the camera.

The board is drawn at SQUARE_CSS CSS pixels a square, so its size in mm is SQUARE_CSS times
the screen's width in mm over its width in CSS pixels. The result is written in the layout of
a ZED factory .conf (one resolution's sections), in the R, T convention
thesis.utils.stereo.Stereo.from_zed_conf reads; a single camera's as lens_yaml's YAML.
"""

import cv2
import numpy as np

SQUARES = (11, 7)
SQUARE_CSS = 120
MARKER_RATIO = 0.75
DICTIONARY = cv2.aruco.DICT_4X4_50
MIN_CORNERS = 12
RESOLUTION_NAMES = {(2208, 1242): "2K", (1920, 1080): "FHD", (1280, 720): "HD", (672, 376): "VGA"}


def board(square=1.0):
    return cv2.aruco.CharucoBoard(SQUARES, square, square * MARKER_RATIO, cv2.aruco.getPredefinedDictionary(DICTIONARY))


def board_png(scale=2):
    """The board as PNG bytes, `scale` image pixels per CSS pixel."""
    size = (SQUARES[0] * SQUARE_CSS * scale, SQUARES[1] * SQUARE_CSS * scale)
    return cv2.imencode(".png", board().generateImage(size, marginSize=0, borderBits=1))[1].tobytes()


def detector():
    params = cv2.aruco.CharucoParameters()
    params.minMarkers = 2
    return cv2.aruco.CharucoDetector(board(), params)


def detect(det, image):
    """{corner id: (u, v)} of the board corners found in an RGB image."""
    corners, ids, _, _ = det.detectBoard(cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY))
    if ids is None:
        return {}
    return {int(i): c for i, c in zip(ids.ravel(), corners.reshape(-1, 2))}


def _shift(a, b):
    """Median distance between the corners two detections share; inf with fewer than 4."""
    shared = set(a) & set(b)
    return float(np.median([np.linalg.norm(a[i] - b[i]) for i in shared])) if len(shared) >= 4 else np.inf


REGIONS = {(r, c): f"{['top', 'middle', 'bottom'][r]}-{['left', 'centre', 'right'][c]}" for r in range(3) for c in range(3)}


class Capture:
    """Keeps a pair (with `eyes=1`, one camera's view: right is then None) whenever the board,
    seen by every eye, has held still (corners moving at
    most `still_px` between looks; 2.5 px at 1280 wide by default, as steady as a hand holds a
    laptop) for two looks in a row somewhere new (its corners at least `new_px` from every kept pair's), and tracks which
    cells of a 9x6 grid over each eye have held a corner. Done at `target` pairs and
    `coverage` of the grid."""

    def __init__(self, size, target=30, coverage=0.85, still_px=None, new_px=None, eyes=2):
        if eyes not in (1, 2):
            raise ValueError(f"eyes is 1 (one camera) or 2 (a stereo pair), got {eyes!r}")
        self.size, self.target, self.min_coverage, self.eyes = tuple(size), int(target), float(coverage), eyes
        self.still_px = float(still_px) if still_px is not None else 2.5 * size[0] / 1280
        self.new_px = float(new_px) if new_px is not None else 60.0 * size[0] / 1280
        self.det, self.pairs, self.previous, self.still = detector(), [], {}, 0
        self.cells = {eye: np.zeros((6, 9), bool) for eye in ("left", "right")[:eyes]}
        self.message = "show the board to the camera"

    def coverage(self):
        return float(np.mean([c.mean() for c in self.cells.values()]))

    def missing(self):
        return [name for (r, c), name in REGIONS.items()
                if any(not cells[2 * r:2 * r + 2, 3 * c:3 * c + 3].all() for cells in self.cells.values())]

    @property
    def done(self):
        return len(self.pairs) >= self.target and self.coverage() >= self.min_coverage

    def step(self, left, right=None):
        """Look at one stereo pair (or one view); keep it if it qualifies. Returns the message to show."""
        dl = detect(self.det, left)
        dr = detect(self.det, right) if self.eyes == 2 else None
        seen = len(set(dl) & set(dr) if dr is not None else dl) >= MIN_CORNERS
        still = seen and _shift(dl, self.previous) <= self.still_px
        self.previous, self.still = dl, (self.still + 1 if still else 0)
        near = min((_shift(dl, kept) for kept, _ in self.pairs), default=np.inf)
        if not seen:
            self.message = "board not seen by both eyes" if self.eyes == 2 else "board not seen"
        elif near < self.new_px:
            self.message = "move the board somewhere new or tilt it"
        elif self.still < 2:
            self.message = "hold still"
        else:
            self.pairs.append((dl, dr))
            w, h = self.size
            for eye, found in zip(self.cells, (dl, dr)):
                for u, v in found.values():
                    self.cells[eye][min(5, int(v / h * 6)), min(8, int(u / w * 9))] = True
            self.still = 0
            self.message = f"kept {'pair' if self.eyes == 2 else 'view'} {len(self.pairs)}"
        return self.message

    def status(self):
        return {"pairs": len(self.pairs), "target": self.target, "coverage": round(self.coverage(), 3),
                "missing": self.missing(), "message": self.message, "done": self.done}


def _row_error(calib, left, right, size):
    K1, D1, K2, D2, R, T = calib
    R1, R2, P1, P2, *_ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    a = cv2.undistortPoints(left.reshape(-1, 1, 2), K1, D1, R=R1, P=P1).reshape(-1, 2)
    b = cv2.undistortPoints(right.reshape(-1, 1, 2), K2, D2, R=R2, P=P2).reshape(-1, 2)
    dy = np.abs(a[:, 1] - b[:, 1])
    return [round(float(np.median(dy)), 3), round(float(np.percentile(dy, 90)), 3)]


def fit(pairs, square_m, size, start=None):
    """Calibrate the pair from Capture.pairs, with the board's squares `square_m` metres.
    `start` (K1, D1, K2, D2, R, T) seeds the intrinsics. Pairs whose error is over three times
    the median are dropped and the fit redone once. Returns {"calib": (K1, D1, K2, D2, R, T),
    "rms", "pairs", "dropped", "baseline_mm", "row_error": {"start", "fit"}: [median, p90] px
    of the rectified rows of the board corners}."""
    ref = board(float(square_m))
    obj, left, right = [], [], []
    for dl, dr in pairs:
        ids = sorted(set(dl) & set(dr))
        o, _ = ref.matchImagePoints(np.array([dl[i] for i in ids], np.float32).reshape(-1, 1, 2), np.array(ids).reshape(-1, 1))
        obj.append(o.astype(np.float32))
        left.append(np.array([dl[i] for i in ids], np.float32).reshape(-1, 1, 2))
        right.append(np.array([dr[i] for i in ids], np.float32).reshape(-1, 1, 2))
    if len(obj) < 8:
        raise ValueError(f"{len(obj)} pairs is too few to calibrate; keep at least 8")
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS if start is not None else 0
    keep = list(range(len(obj)))
    for attempt in range(2):
        o, lp, rp = [obj[i] for i in keep], [left[i] for i in keep], [right[i] for i in keep]
        seeds = [(np.array(start[0], float), np.array(start[1], float).reshape(1, -1)),
                 (np.array(start[2], float), np.array(start[3], float).reshape(1, -1))] if start is not None else [(None, None)] * 2
        (_, K1, D1, *_), (_, K2, D2, *_) = (cv2.calibrateCamera(o, pts, size, K, D, flags=flags, criteria=crit)
                                            for pts, (K, D) in zip((lp, rp), seeds))
        rms, K1, D1, K2, D2, R, T, _, _, _, _, per_view = cv2.stereoCalibrateExtended(
            o, lp, rp, K1, D1, K2, D2, size, np.eye(3), np.zeros((3, 1)), flags=cv2.CALIB_USE_INTRINSIC_GUESS, criteria=crit)
        worst = per_view.max(1)
        bad = worst > max(3 * np.median(worst), 0.5)
        if attempt or not bad.any():
            break
        keep = [k for k, b in zip(keep, bad) if not b]
    calib = (K1, D1.ravel(), K2, D2.ravel(), R, T.ravel())
    L, Rr = np.concatenate([left[i] for i in keep]), np.concatenate([right[i] for i in keep])
    return {"calib": calib, "rms": round(float(rms), 3), "pairs": len(keep), "dropped": len(obj) - len(keep),
            "baseline_mm": round(float(-T[0, 0] * 1000), 2),
            "row_error": {"start": _row_error(start, L, Rr, size) if start is not None else None,
                          "fit": _row_error(calib, L, Rr, size)}}


def fit_mono(views, square_m, size, start=None):
    """Calibrate one camera from Capture.pairs (eyes=1: (corners, None)), with the board's
    squares `square_m` metres. `start` (K, D) seeds the fit. Views whose error is over three
    times the median are dropped and the fit redone once. Returns {"K", "D": OpenCV's five
    coefficients, "rms", "views", "dropped", "fov_deg": [horizontal, vertical] of the fitted
    pinhole}."""
    ref = board(float(square_m))
    obj, img = [], []
    for found, _ in views:
        ids = sorted(found)
        pts = np.array([found[i] for i in ids], np.float32).reshape(-1, 1, 2)
        o, _ = ref.matchImagePoints(pts, np.array(ids).reshape(-1, 1))
        obj.append(o.astype(np.float32))
        img.append(pts)
    if len(obj) < 8:
        raise ValueError(f"{len(obj)} views is too few to calibrate; keep at least 8")
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
    K0 = None if start is None else np.array(start[0], float)
    D0 = None if start is None else np.array(start[1], float).reshape(1, -1)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS if start is not None else 0
    keep = list(range(len(obj)))
    for attempt in range(2):
        rms, K, D, _, _, _, _, per_view = cv2.calibrateCameraExtended(
            [obj[i] for i in keep], [img[i] for i in keep], tuple(size), K0, D0, flags=flags, criteria=crit)
        worst = per_view.ravel()
        bad = worst > max(3 * np.median(worst), 0.5)
        if attempt or not bad.any():
            break
        keep = [k for k, b in zip(keep, bad) if not b]
    w, h = size
    fov = [round(float(np.degrees(2 * np.arctan(n / 2 / f))), 2) for n, f in ((w, K[0, 0]), (h, K[1, 1]))]
    return {"K": K, "D": D.ravel()[:5], "rms": round(float(rms), 3), "views": len(keep),
            "dropped": len(obj) - len(keep), "fov_deg": fov}


def lens_yaml(K, D, size, note=""):
    """One camera's fit as YAML: size [w, h], K (3x3), D (OpenCV's five coefficients)."""
    lines = [f"# {line}" for line in str(note).splitlines()]
    lines += [f"size: [{int(size[0])}, {int(size[1])}]",
              "K: [" + ", ".join("[" + ", ".join(_num(v) for v in row) + "]" for row in np.asarray(K, float)) + "]",
              "D: [" + ", ".join(_num(v) for v in np.asarray(D, float).ravel()) + "]"]
    return "\n".join(lines) + "\n"


def read_lens_yaml(path, size):
    """(K, D) from lens_yaml's file, for a camera running at `size` (w, h); raises if the file
    was fitted at another size."""
    import yaml

    data = yaml.safe_load(open(path).read())
    if tuple(data["size"]) != tuple(size):
        raise ValueError(f"{path} was fitted at {data['size']}, the camera runs at {list(size)}")
    return np.array(data["K"], float), np.array(data["D"], float)


def _num(x):
    return repr(float(x))


def conf_text(calib, size, note=""):
    """`calib` (K1, D1, K2, D2, R, T) as a ZED .conf for the resolution `size` (w, h)."""
    from thesis.utils.stereo import zed_capture_size

    # a size stretched from a native one (640x360 from VGA) is written as that native one
    native = zed_capture_size(*(int(n) for n in size))
    res = RESOLUTION_NAMES[native]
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
