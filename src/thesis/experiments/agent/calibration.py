"""Where a camera sits relative to the arm's base, found by clicking: pose the arm, take a
frame, click the point between the fingertips (the end effector, whose base-frame position
the harness knows from the joints), and repeat at 6 or more poses spread over the workspace
and its heights. cv2.solvePnP then gives the camera-to-base pose.

The harness serves the frames and positions (Harness.calibration_sample) and keeps the result
(Harness.save_camera_pose): it writes CALIBRATION_FILE on its own machine, which the run
config includes as agent.camera_poses, and the model has it from the next call on. The
clicking happens on the client, in the GUI's calibration card or scripts/agent/calibrate_camera.py.
"""

import datetime
import io
from pathlib import Path

import numpy as np
import yaml

from thesis.utils.stream.style import GREEN, PINK

REPO_ROOT = Path(__file__).resolve().parents[4]
# the rig's own camera poses, beside the configs but ignored by git; agent_real.yaml includes it
CALIBRATION_FILE = REPO_ROOT / "configs" / "calibration" / "cameras.yaml"
HEADER = ("# @package agent.camera_poses\n# camera-to-base 4x4 poses (metres), written by the harness when a camera is calibrated\n"
          "# (experiments/agent/calibration.py); this machine's own file, ignored by git")
MIN_POINTS = 6


def _rgb(hex_colour):
    return tuple(int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))


def solve(xyz, uv, K, D):
    """Camera-to-base pose from base-frame points `xyz` (N, 3) seen at pixels `uv` (N, 2):
    {"pose": 4x4, "errors_px", "errors_mm", "rms_px", "rms_mm"}, the errors being each point's
    reprojection error (mm: that error at the point's distance from the camera)."""
    import cv2

    obj = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if len(obj) < MIN_POINTS:
        raise ValueError(f"need at least {MIN_POINTS} points, have {len(obj)}")
    K, D = np.asarray(K, dtype=np.float64), np.asarray(D, dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("solvePnP found no pose: spread the points over the workspace and its heights")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    cam = obj @ R.T + tvec.reshape(1, 3)
    if (cam[:, 2] <= 0).any():
        raise ValueError("the solution puts points behind the camera: check the clicks")
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    errors = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    errors_mm = errors * cam[:, 2] / K[0, 0] * 1000.0
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = R.T, -R.T @ tvec.reshape(3)
    return {"pose": pose, "errors_px": errors, "errors_mm": errors_mm,
            "rms_px": float(np.sqrt(np.mean(errors ** 2))), "rms_mm": float(np.sqrt(np.mean(errors_mm ** 2)))}


def project(pose, xyz, K, D):
    """Pixel (u, v) of base-frame point `xyz` in a camera at camera-to-base `pose`."""
    import cv2

    inv = np.linalg.inv(np.asarray(pose, dtype=np.float64))
    rvec, _ = cv2.Rodrigues(inv[:3, :3])
    uv, _ = cv2.projectPoints(np.asarray(xyz, dtype=np.float64).reshape(1, 3), rvec, inv[:3, 3],
                              np.asarray(K, dtype=np.float64), np.asarray(D, dtype=np.float64))
    return uv.reshape(2)


def read_camera_poses(path=None):
    """{camera: {"calibrated", "pose"}} from the calibration file (empty if there is none)."""
    path = Path(path or CALIBRATION_FILE)
    return dict((yaml.safe_load(path.read_text()) or {}) if path.is_file() else {})


def write_camera_pose(camera, pose, calibrated, path=None):
    """Set `camera`'s pose in the calibration file at `path` (default CALIBRATION_FILE), keeping
    the other cameras'. The file is this machine's own (git ignores it); the run config
    includes it as agent.camera_poses."""
    path = Path(path or CALIBRATION_FILE)
    poses = read_camera_poses(path)
    poses[str(camera)] = {"calibrated": str(calibrated), "pose": [[round(float(v), 6) for v in row] for row in np.asarray(pose)]}
    lines = [HEADER]
    for name, entry in sorted(poses.items()):
        lines += [f"{name}:", f"  calibrated: {entry['calibrated']}", "  pose:"]
        lines += [f"    - [{', '.join(f'{v:.6f}' for v in row)}]" for row in entry["pose"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    return path


class Calibration:
    """The clicked points for one camera, over a harness session `link` (anything with
    .call(method, *args)). take() gets a frame; click() marks the end effector in it (a second
    click on the same frame moves that point); solve() and save() finish."""

    def __init__(self, link, camera):
        self.link, self.camera = link, camera
        self.points, self.frame, self.solution = [], None, None
        self.K = self.D = None

    def take(self):
        sample = self.link.call("calibration_sample", self.camera)
        image = sample["image"]
        if isinstance(image, bytes | bytearray):
            from PIL import Image

            with Image.open(io.BytesIO(image)) as im:
                image = np.asarray(im.convert("RGB"))
        self.K, self.D = np.asarray(sample["K"]), np.asarray(sample["D"])
        self.frame = {"image": np.asarray(image, dtype=np.uint8), "xyz": list(sample["xyz"]), "clicked": None}
        return self.frame

    def click(self, u, v):
        if self.frame is None:
            raise RuntimeError("take a frame first")
        point = {"uv": [float(u), float(v)], "xyz": self.frame["xyz"]}
        if self.frame["clicked"] is None:
            self.frame["clicked"] = len(self.points)
            self.points.append(point)
        else:
            self.points[self.frame["clicked"]] = point
        self.solution = None

    def undo(self):
        if self.points:
            if self.frame is not None and self.frame["clicked"] == len(self.points) - 1:
                self.frame["clicked"] = None
            self.points.pop()
        self.solution = None

    def solve(self):
        self.solution = solve([p["xyz"] for p in self.points], [p["uv"] for p in self.points], self.K, self.D)
        return self.solution

    def save(self):
        """Hand the solved pose to the harness, which writes it to its calibration file and
        gives it to the model from the next call on. Returns the file's path there."""
        if self.solution is None:
            self.solve()
        s = self.solution
        calibrated = (f"{datetime.date.today().isoformat()}, {len(self.points)} points, "
                      f"{s['rms_px']:.1f} px rms ({s['rms_mm']:.1f} mm)")
        return self.link.call("save_camera_pose", self.camera, np.asarray(s["pose"]).tolist(), calibrated)["path"]

    def status(self):
        """One line on where the calibration stands."""
        n = len(self.points)
        line = f"{self.camera}: {n} point{'s' * (n != 1)}"
        if n < MIN_POINTS:
            line += f" (solve needs {MIN_POINTS})"
        s = self.solution
        if s is not None:
            errs = ", ".join(f"{e:.1f}" for e in s["errors_px"])
            line += f" | rms {s['rms_px']:.1f} px ({s['rms_mm']:.1f} mm); per point px: {errs}"
        return line

    def view(self):
        """The current frame with its clicked point (green) and, once solved, where the
        solution puts the end effector (pink cross): on the fingertips when it is right."""
        import cv2

        if self.frame is None:
            return None
        image = self.frame["image"].copy()
        scale = max(1, round(max(image.shape[:2]) / 400))
        if self.frame["clicked"] is not None:
            u, v = (int(round(c)) for c in self.points[self.frame["clicked"]]["uv"])
            cv2.circle(image, (u, v), 4 * scale, _rgb(GREEN), scale, cv2.LINE_AA)
        if self.solution is not None:
            u, v = (int(round(c)) for c in project(self.solution["pose"], self.frame["xyz"], self.K, self.D))
            cv2.drawMarker(image, (u, v), _rgb(PINK), cv2.MARKER_CROSS, 12 * scale, scale, cv2.LINE_AA)
        return image
