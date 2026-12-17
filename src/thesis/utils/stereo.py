"""Depth from a calibrated stereo pair.

`Stereo.from_zed_conf(path, width, height)` reads a ZED factory calibration file (the
SN<serial>.conf Stereolabs serves per camera) for one resolution. `compute(left, right)`
rectifies the pair, matches it, and returns depth in metres and 3D points in the LEFT
camera's optical frame (x right, y down, z forward), both resampled back onto the raw left
image's pixel grid so they line up with the frame the left camera reports. Pixels with no
match are NaN.

Two matchers turn the rectified pair into disparity (`matcher=`):
- `foundation_stereo` (default): NVIDIA's Fast-FoundationStereo, a learned matcher that is
  dense and holds up on textureless surfaces. Code is the `external/fast-foundationstereo`
  submodule; weights are fetched with `scripts/fetch_stereo_weights.py`. Runs on CUDA (fp16
  autocast), MPS or CPU; loaded on first use.
- `sgbm`: OpenCV semi-global block matching. No GPU or weights, but sparse on flat surfaces.

Either matcher can run on another machine: give `server: host:port` and the robot's machine
keeps calibration, rectification and reprojection (milliseconds on a CPU) while the served
matcher turns the rectified pair into disparity. The server is `scripts/serve.py` (session
kind `stereo`), config-free like its other kinds: the client's handshake carries the matcher
and its options, and relative paths (`checkpoint`, `code`) resolve in the server's checkout.

    python src/thesis/scripts/serve.py                          # on eryk-pc
    stereo: {zed_left: {right: zed_right, calibration: ..., server: eryk-pc:8080}}

Depth range: z = fx * baseline / disparity, so the largest disparity sets the nearest depth
(a ZED at 672x376: fx ~390 px, baseline 63 mm; 192 px of disparity -> ~0.13 m) and one pixel
of disparity error matters more the farther away a point is (~3 cm at 1 m, ~12 cm at 2 m).
"""

import configparser
import contextlib
import sys
from pathlib import Path

import numpy as np

ZED_RESOLUTIONS = {(2208, 1242): "2K", (1920, 1080): "FHD", (1280, 720): "HD", (672, 376): "VGA"}
# where each mode's pixels sit on the sensor: a mode pixel u is 2K pixel scale * u + offset
# (binning and crop; read off the factory .conf, whose sections follow it to the digit)
ZED_MODES = {(2208, 1242): (1, (0, 0)), (1920, 1080): (1, (144, 81)),
             (1280, 720): (2, (-173, -96)), (672, 376): (4, (-235, -126))}


def zed_capture_size(width, height):
    """The native ZED resolution a width x height image is stretched from: itself when native,
    else the smallest native one covering it (as the fork's ZedCamera captures it)."""
    if (width, height) in ZED_RESOLUTIONS:
        return (width, height)
    fits = [r for r in ZED_RESOLUTIONS if r[0] >= width and r[1] >= height]
    if not fits:
        raise ValueError(f"no ZED resolution covers {width}x{height}; known: {sorted(ZED_RESOLUTIONS)}")
    return min(fits, key=lambda r: r[0] * r[1])
REPO_ROOT = Path(__file__).resolve().parents[3]
FFS_CODE = REPO_ROOT / "external" / "fast-foundationstereo"
FFS_CHECKPOINT = REPO_ROOT / "weights" / "fast_foundationstereo" / "23-36-37" / "model_best_bp2_serialize.pth"


class SGBM:
    """OpenCV semi-global block matching on the grey rectified pair."""

    def __init__(self, num_disparities=96, block_size=5):
        import cv2

        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=int(num_disparities), blockSize=int(block_size),
            P1=8 * 3 * block_size ** 2, P2=32 * 3 * block_size ** 2, disp12MaxDiff=1,
            uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def __call__(self, left, right):
        import cv2

        gl, gr = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left, right))
        disp = self.matcher.compute(gl, gr).astype(np.float32) / 16.0
        disp[disp <= 0.5] = np.nan
        return disp

    def warmup(self, size):
        pass


class FoundationStereo:
    """Fast-FoundationStereo on the RGB rectified pair. `scale` < 1 runs the network on a
    downscaled pair (faster, coarser) and upsamples the disparity back; `hierarchical` runs
    a coarse pass first, for images wider than ~1000 px."""

    def __init__(self, checkpoint=None, code=None, device="auto", valid_iters=8, max_disp=192,
                 scale=1.0, hierarchical=False):
        self.checkpoint = _in_repo(checkpoint or FFS_CHECKPOINT)
        self.code = _in_repo(code or FFS_CODE)
        self.device_name = device
        self.valid_iters = int(valid_iters)
        self.max_disp = int(max_disp)
        self.scale = float(scale)
        self.hierarchical = bool(hierarchical)
        self.model = None

    def _load(self):
        import torch

        if not (self.code / "core" / "foundation_stereo.py").exists():
            raise FileNotFoundError(f"Fast-FoundationStereo code not at {self.code}; "
                                    "run `git submodule update --init external/fast-foundationstereo`")
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"Fast-FoundationStereo weights not at {self.checkpoint}; "
                                    "run `python src/thesis/scripts/fetch_stereo_weights.py`")
        # the checkpoint is a pickled module that refers to the repo's top-level `core` and
        # `Utils` packages, so they must import from the submodule and nowhere else
        if str(self.code) not in sys.path:
            sys.path.insert(0, str(self.code))
        import core.foundation_stereo  # noqa: F401  (registers the pickle's module aliases)

        found = Path(sys.modules["core"].__file__).resolve().parent.parent
        if found != self.code.resolve():
            raise ImportError(f"`core` imports from {found}, not the Fast-FoundationStereo submodule")

        if self.device_name == "auto":
            self.device = ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = str(self.device_name)
        model = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        model.args.valid_iters = self.valid_iters
        model.args.max_disp = self.max_disp
        if not self.device.startswith("cuda"):
            # its code asks for CUDA autocast; elsewhere that only warns, so run in fp32
            model.args.mixed_precision = False
        self.model = model.to(self.device).eval()

    def __call__(self, left, right):
        import cv2
        import torch
        import torch.nn.functional as F

        if self.model is None:
            self._load()
        h, w = left.shape[:2]
        if self.scale != 1.0:
            sw, sh = max(32, round(w * self.scale)), max(32, round(h * self.scale))
            left = cv2.resize(left, (sw, sh), interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, (sw, sh), interpolation=cv2.INTER_AREA)
        sh, sw = left.shape[:2]
        imgs = [torch.as_tensor(im, device=self.device).float()[None].permute(0, 3, 1, 2)
                for im in (left, right)]
        # pad to a multiple of 32 by edge replication, split evenly as the reference InputPadder does
        ph, pw = -sh % 32, -sw % 32
        pad = [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2]
        imgs = [F.pad(x, pad, mode="replicate") for x in imgs]
        amp = (torch.autocast("cuda", dtype=torch.float16) if self.device.startswith("cuda")
               else contextlib.nullcontext())
        with torch.inference_mode(), amp:
            if self.hierarchical:
                disp = self.model.run_hierachical(*imgs, iters=self.valid_iters, test_mode=True,
                                                  small_ratio=0.5)
            else:
                disp = self.model.forward(*imgs, iters=self.valid_iters, test_mode=True,
                                          optimize_build_volume="pytorch1")
        disp = disp.float()[..., pad[2]:pad[2] + sh, pad[0]:pad[0] + sw]
        disp = disp.reshape(sh, sw).cpu().numpy()
        if (sh, sw) != (h, w):
            disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_NEAREST) * (w / sw)
        # a match that lands left of the right image's edge is not seen by the right camera
        disp[(disp <= 0.5) | (np.arange(w)[None, :] - disp < 0)] = np.nan
        return disp.astype(np.float32)

    def warmup(self, size):
        """Load the model and run one pass, so the first real call doesn't pay for it."""
        w, h = size
        blank = np.zeros((h, w, 3), np.uint8)
        self(blank, blank)


MATCHERS = {"foundation_stereo": FoundationStereo, "sgbm": SGBM}


def _in_repo(path):
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


class MatcherSession:
    """Server side of a remote matcher (`scripts/serve.py`, kind `stereo`): builds the
    client's matcher on this machine. `match` takes the rectified pair and returns disparity
    as float16 (rounding under 0.04 px below 128 px of disparity); the server's `--device` stands in
    for `auto`."""

    def __init__(self, body, options):
        from thesis.utils.wire import ObjectSession

        name = body.get("matcher", "foundation_stereo")
        if name not in MATCHERS:
            raise ValueError(f"unknown stereo matcher {name!r}; known: {sorted(MATCHERS)}")
        kw = dict(body.get("options") or {})
        if name == "foundation_stereo" and kw.get("device", "auto") == "auto" and options.get("device"):
            kw["device"] = options["device"]
        self.matcher = MATCHERS[name](**kw)
        self.session = ObjectSession(self)
        self.label = name
        self.accepted = {"matcher": name}

    def match(self, left, right):
        """Disparity with 0 for no match: the wire codec refuses non-finite arrays."""
        disp = self.matcher(np.asarray(left, np.uint8), np.asarray(right, np.uint8))
        return np.nan_to_num(np.asarray(disp, np.float32), nan=0.0).astype(np.float16)

    def warmup(self, size):
        self.matcher.warmup(tuple(size))
        return getattr(self.matcher, "device", "cpu")

    def call(self, method, args):
        return self.session.call(method, args)

    def close(self):
        self.matcher = None


class RemoteMatcher:
    """A matcher served from another machine; same call as a local one. The rectified pair
    crosses as JPEG at `jpeg_quality` (null for raw). On a ZED pair at 672x376 with
    Fast-FoundationStereo, 95 cuts 1.5 MB to ~50 kB and moves depth by a median 1.7 mm
    (95th percentile 24 mm) against raw; below 90 the tail grows fast (80: 93 mm). A dropped
    link is reopened once per call, so a restarted server costs one slow request."""

    def __init__(self, server, matcher="foundation_stereo", jpeg_quality=95, timeout_s=30.0,
                 warmup_timeout_s=600.0, **options):
        self.server, self.name, self.options = str(server), matcher, options
        self.jpeg_quality = None if jpeg_quality is None else int(jpeg_quality)
        self.timeout_s, self.warmup_timeout_s = float(timeout_s), float(warmup_timeout_s)
        self.device = f"remote {self.server}"
        self.session = None

    def _session(self):
        from thesis.utils.wire import Session

        if self.session is None or not self.session.alive:
            self.session = Session(self.server, "stereo", {"matcher": self.name, "options": self.options},
                                   timeout=self.timeout_s)
        return self.session

    def _call(self, method, *args, timeout):
        try:
            return self._session().call(method, *args, timeout=timeout)
        except (ConnectionError, OSError):
            self.session = None
            return self._session().call(method, *args, timeout=timeout)

    def __call__(self, left, right):
        from thesis.utils.wire import jpeg

        left, right = (jpeg(np.ascontiguousarray(im, np.uint8), self.jpeg_quality) for im in (left, right))
        disp = np.array(self._call("match", left, right, timeout=self.warmup_timeout_s), np.float32)
        disp[disp <= 0] = np.nan
        return disp

    def warmup(self, size):
        self.device = f"{self._call('warmup', list(size), timeout=self.warmup_timeout_s)} on {self.server}"

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None


class Stereo:
    def __init__(self, K1, D1, K2, D2, R, T, size, matcher="foundation_stereo", server=None, rectified=None,
                 **matcher_kw):
        """`rectified`: the rectified pair's (P1, P2) to use instead of stereoRectify's alpha=0 fit,
        for a lens whose distortion was fitted on a smaller field than this image covers (past
        it the model folds back, and the fit zooms the rectified view to a sliver)."""
        import cv2

        if matcher not in MATCHERS:
            raise ValueError(f"unknown stereo matcher {matcher!r}; known: {sorted(MATCHERS)}")
        self.size = tuple(size)
        self.calibration = tuple(np.asarray(v, dtype=float) for v in (K1, D1, K2, D2, R, T))
        w, h = self.size
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, self.size, R, T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        if rectified is not None:
            P1, P2 = (np.asarray(P, dtype=float) for P in rectified)
            f, cx, cy, tx = P1[0, 0], P1[0, 2], P1[1, 2], P2[0, 3] / P2[0, 0]
            Q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, f], [0, 0, -1 / tx, 0]])
        self.maps = (cv2.initUndistortRectifyMap(K1, D1, R1, P1, self.size, cv2.CV_32FC1),
                     cv2.initUndistortRectifyMap(K2, D2, R2, P2, self.size, cv2.CV_32FC1))
        self.fx = float(P1[0, 0])
        self.baseline = float(-P2[0, 3] / P2[0, 0])
        self.Q = Q
        self.R1 = R1
        # where each raw left pixel lands in the rectified image, to sample results back
        grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float32)
        rect = cv2.undistortPoints(grid, K1, D1, R=R1, P=P1).reshape(h, w, 2)
        self.back = (np.ascontiguousarray(rect[..., 0]), np.ascontiguousarray(rect[..., 1]))
        self.K = np.asarray(K1, dtype=float)
        self.D = np.asarray(D1, dtype=float)
        self.matcher = (RemoteMatcher(server, matcher, **matcher_kw) if server
                        else MATCHERS[matcher](**matcher_kw))

    @classmethod
    def from_zed_conf(cls, path, width, height, source_resolution=None, **kw):
        """A pair from a ZED .conf, for images of width x height: a native mode, or a size
        stretched from the smallest native one covering it (the fork's ZedCamera, e.g. 640x360
        from VGA). The calibration is read from the file's `source_resolution` section ("HD",
        "VGA", ...; default the image's own native mode if the file has it, else the largest
        it has) and carried to the image through ZED_MODES. The pair is rectified as at the
        source size and that rectified view scaled to the image, since a lens model holds only
        over the field it was fitted on."""
        import cv2

        width, height = int(width), int(height)
        native = zed_capture_size(width, height)
        conf = configparser.ConfigParser()
        if not conf.read(Path(path)):
            raise FileNotFoundError(f"stereo calibration {path} not found")
        have = [size for size, name in ZED_RESOLUTIONS.items() if f"LEFT_CAM_{name}" in conf]
        if source_resolution is not None:
            source = next((size for size, name in ZED_RESOLUTIONS.items() if name == source_resolution), None)
            if source not in have:
                raise ValueError(f"{path} has no {source_resolution} calibration")
        elif native in have:
            source = native
        elif have:
            source = max(have, key=lambda r: r[0] * r[1])
        else:
            raise ValueError(f"{path} has no ZED calibration section")
        res = ZED_RESOLUTIONS[source]
        # source pixel -> sensor (2K grid) -> native pixel -> stretched pixel, per axis: u' = a u + b
        (ks, os), (kn, on) = ZED_MODES[source], ZED_MODES[native]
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
            return cls(K1s, D1, K2s, D2, R, T, source, **kw)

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
        return cls(carry(K1s), D1, carry(K2s), D2, R, T, (width, height), rectified=rectified, **kw)

    @classmethod
    def from_pinhole(cls, width, height, fov, baseline, **kw):
        """An ideal pair, as a simulator renders it: no distortion, a centred principal point
        and parallel axes. `fov` is the vertical field of view in degrees, `baseline` metres."""
        f = (height / 2) / np.tan(np.radians(float(fov)) / 2)
        K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]])
        return cls(K, np.zeros(5), K, np.zeros(5), np.eye(3), np.array([-float(baseline), 0.0, 0.0]),
                   (int(width), int(height)), **kw)

    def rectify(self, left, right):
        """The pair remapped so epipolar lines are horizontal rows, RGB uint8."""
        import cv2

        return tuple(cv2.remap(np.ascontiguousarray(im), *m, cv2.INTER_LINEAR)
                     for im, m in zip((left, right), self.maps))

    def disparity(self, left, right):
        """Disparity in pixels on the RECTIFIED left grid; NaN where there is no match."""
        return self.matcher(*self.rectify(left, right))

    def warmup(self):
        self.matcher.warmup(self.size)

    def compute(self, left, right):
        """(depth HxW float32 metres, points HxWx3 float32 metres in the left camera's frame),
        on the raw left image's pixel grid; NaN where there is no match."""
        import cv2

        disp = self.disparity(left, right)
        xyz = cv2.reprojectImageTo3D(np.nan_to_num(disp, nan=0.0), self.Q, handleMissingValues=False)
        xyz[np.isnan(disp)] = np.nan
        # the rectified frame is rotated by R1 from the raw left camera's; undo it
        xyz = xyz @ self.R1
        points = cv2.remap(xyz.astype(np.float32), *self.back, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan, np.nan, np.nan))
        return np.ascontiguousarray(points[..., 2]), points
