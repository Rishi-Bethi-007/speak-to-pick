"""Robot link.

- DryRunRobot prints what would be sent (no robot needed).
- The real robot goes through the INA700 code (speak_to_pick/ina700.py): the PC
  listens on port 5000, MainModule.mod on the robot connects, and each pick is
  one line  slot;x;y;z;angle  in mm. The operator presses the yellow button
  before every pick.

SAFETY: always test with the lab supervisor present and the E-stop in reach.
"""

from __future__ import annotations

import time

import cv2
import numpy as np


class PixelToRobot:
    """Homography from image pixels to the table plane in robot mm.

    Calibrate by placing an object at 4+ known robot positions (jog the robot
    there, read the TCP x/y on the FlexPendant) and noting its pixel centre.
    """

    def __init__(self, points: list[dict] | None):
        self.H = None
        if points and len(points) >= 4:
            src = np.array([p["px"] for p in points], dtype=np.float32)
            dst = np.array([p["robot"] for p in points], dtype=np.float32)
            self.H, _ = cv2.findHomography(src, dst)

    def __call__(self, u: float, v: float) -> tuple[float, float]:
        if self.H is None:
            return float(u), float(v)  # uncalibrated: pass pixels through (dry run only)
        p = self.H @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    @property
    def calibrated(self) -> bool:
        return self.H is not None


class DryRunRobot:
    def __init__(self, to_robot: PixelToRobot, delay_s: float = 0.0):
        self.to_robot = to_robot
        self.delay_s = delay_s
        self.log: list[str] = []

    def _send(self, cmd: str) -> str:
        self.log.append(cmd)
        print(f"[robot dry-run] {cmd}")
        if self.delay_s:
            time.sleep(self.delay_s)
        return "DONE"

    def pick(self, obj, scene=None) -> str:
        x, y = self.to_robot(obj.cx, obj.cy)
        return self._send(f"PICK {obj.colour} {obj.shape} at ({x:.1f}, {y:.1f})")

    def hover(self, obj, scene=None) -> str:
        return "SKIP"

    def home(self) -> str:
        return self._send("HOME")

    def close(self) -> None:
        pass


def make_robot(cfg: dict):
    rcfg = cfg.get("robot", {})
    rtype = rcfg.get("type", "dry")
    if rtype == "dry":
        return DryRunRobot(PixelToRobot(rcfg.get("calibration")))
    if rtype == "ina700":
        from .ina700 import Ina700Robot

        icfg = cfg.get("ina700", {})
        return Ina700Robot(icfg["root"], rcfg.get("host", "192.168.125.205"), int(rcfg.get("port", 5000)),
                           icfg.get("calibration"))
    raise ValueError(f"unknown robot type {rtype} (use dry or ina700)")
