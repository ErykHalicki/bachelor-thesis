"""Calibrate where a camera sits relative to the arm by clicking (experiments/agent/calibration.py).
Runs on this machine; the harness (python main.py run=agent_real) does the arm and cameras.

    .venv/bin/python src/thesis/scripts/agent/calibrate_camera.py [--harness HOST:PORT] [--camera zed_left]

In the window:
  p        pose by hand on/off (limp arm; off holds it where it is)
  space    take a frame (hold the arm still: the frame and its end effector position are one sample)
  click    the point between the fingertips (close the gripper first); clicking again moves it
  u        undo the last point
  s        solve (6+ points over the workspace and its heights); the pink cross is where the
           solution puts the end effector: take a new frame anywhere to check it lands on the fingertips
  w        write agent.camera_poses.<camera> into configs/run/agent_real.yaml (commit it, pull on the rig)
  h        home the arm
  q / Esc  quit (a limp arm is held first)

The GUI's calibration card does the same; the harness serves one `control` client at a time,
so close the GUI's connection (or this window) before using the other.
"""

import argparse

import cv2
import numpy as np

from thesis.experiments.agent.calibration import CONFIG, Calibration
from thesis.experiments.agent.gui import Link, Settings

WINDOW = "camera calibration"


def compose(cal, message, zoom):
    image = cal.view()
    if image is None:
        image = np.full((376, 672, 3), 255, np.uint8)
    image = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    band = np.full((44, image.shape[1], 3), 255, np.uint8)
    for i, text in enumerate((cal.status(), message)):
        cv2.putText(band, text[:160], (8, 17 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (17, 17, 17), 1, cv2.LINE_AA)
    return cv2.cvtColor(np.vstack([image, band]), cv2.COLOR_RGB2BGR)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harness", default=Settings().data["last"].get("harness"),
                        help="the harness's HOST:PORT (default: the GUI's last one)")
    parser.add_argument("--camera", default="zed_left")
    parser.add_argument("--config", default=str(CONFIG), help="the run config to write the pose into")
    parser.add_argument("--zoom", type=float, default=2.0, help="window scale, for precise clicks")
    args = parser.parse_args(argv)
    if not args.harness:
        parser.error("give --harness HOST:PORT")

    link = Link(args.harness, "calibrate", timeout=120, kind="control")
    about = link.call("describe")
    if args.camera not in about.get("calibratable", []):
        parser.error(f"camera {args.camera!r} cannot be calibrated; can: {about.get('calibratable')}")
    can_pose = "control.compliant" in about.get("provides", [])
    compliant = bool(about.get("compliant"))
    cal = Calibration(link, args.camera)
    state = {"message": "p: pose by hand, space: take a frame, then click between the fingertips"}

    def act(fn):
        try:
            state["message"] = fn() or ""
        except Exception as err:  # noqa: BLE001 - shown in the window, the session goes on
            state["message"] = f"error: {err}"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and cal.frame is not None and y < cal.frame["image"].shape[0] * args.zoom:
            act(lambda: cal.click(x / args.zoom, y / args.zoom) or "point marked: pose the arm elsewhere and take the next frame")

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            cv2.imshow(WINDOW, compose(cal, state["message"], args.zoom))
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                act(lambda: cal.take() and "frame taken: click the point between the fingertips")
            elif key == ord("u"):
                act(lambda: cal.undo() or "last point removed")
            elif key == ord("s"):
                act(lambda: cal.solve() and "solved: take a frame anywhere to check the pink cross")
            elif key == ord("w"):
                act(lambda: f"written to {cal.save(args.config)}")
            elif key == ord("p") and can_pose:
                def toggle():
                    nonlocal compliant
                    compliant = bool(link.call("pose_by_hand", not compliant)["compliant"])
                    return "pose by hand on: move the arm, let go, then take a frame" if compliant else "holding"
                act(toggle)
            elif key == ord("h"):
                def home():
                    nonlocal compliant
                    link.call("home")
                    compliant = False
                    return "homed"
                act(home)
    finally:
        if compliant:
            link.call("pose_by_hand", False)
        link.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
