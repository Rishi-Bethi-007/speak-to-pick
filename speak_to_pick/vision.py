"""Cameras and object detection.

- MockCamera renders a synthetic table from a layout (tasks.yaml), so the whole
  system runs on a laptop with no camera, no YOLO weights and no robot.
- OpenCVCamera (USB webcam) and BaslerCamera (pypylon, as in INA700) give real frames.
- YoloDetector runs the INA700 Ultralytics model and adds colour from HSV.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .scene import Scene, SceneObject

# BGR colours for drawing the mock scene
DRAW_BGR = {
    "red": (40, 40, 220),
    "blue": (200, 90, 30),
    "green": (60, 170, 50),
    "yellow": (40, 210, 235),
    "orange": (30, 140, 245),
    "purple": (160, 60, 140),
    "black": (30, 30, 30),
    "grey": (125, 125, 125),
    "white": (245, 245, 245),
}
TABLE_BGR = (178, 190, 196)


# ------------------------------------------------------------------ drawing
def _regular_polygon(cx, cy, r, n, rot=-math.pi / 2):
    return np.array(
        [(cx + r * math.cos(rot + 2 * math.pi * i / n), cy + r * math.sin(rot + 2 * math.pi * i / n)) for i in range(n)],
        dtype=np.int32,
    )


def _star(cx, cy, r):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = -math.pi / 2 + i * math.pi / 5
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return np.array(pts, dtype=np.int32)


def draw_shape(img, shape: str, colour: str, cx: float, cy: float, size: float = 60) -> None:
    c = DRAW_BGR.get(colour, (128, 128, 128))
    r = size / 2
    cx, cy = int(cx), int(cy)
    if shape == "circle":
        cv2.circle(img, (cx, cy), int(r), c, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), int(r), (60, 60, 60), 1, cv2.LINE_AA)
        return
    if shape == "square":
        pts = _regular_polygon(cx, cy, r * 1.25, 4, rot=math.pi / 4)
    elif shape == "triangle":
        pts = _regular_polygon(cx, cy + r * 0.15, r * 1.2, 3)
    elif shape == "hexagon":
        pts = _regular_polygon(cx, cy, r * 1.05, 6, rot=0)
    elif shape == "star":
        pts = _star(cx, cy, r * 1.25)
    else:
        pts = _regular_polygon(cx, cy, r, 8)
    cv2.fillPoly(img, [pts], c, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (60, 60, 60), 1, cv2.LINE_AA)


# ------------------------------------------------------------------- mock
class MockCamera:
    """Renders a layout: list of {shape, colour, x, y} with x, y in 0..1."""

    def __init__(self, width: int = 960, height: int = 600, size: float = 64, texture: bool = True):
        self.width, self.height, self.size = width, height, size
        self.texture = texture
        self.layout: list[dict] = []
        self._frame = None
        self._scene: Scene | None = None
        self.index_to_id: dict[int, int] = {}

    def set_layout(self, layout: list[dict]) -> None:
        self.layout = layout
        img = np.full((self.height, self.width, 3), TABLE_BGR, np.uint8)
        # subtle table texture so the overlay looks like a camera image
        if self.texture:
            noise = np.random.default_rng(7).integers(-6, 7, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        order = sorted(range(len(layout)), key=lambda i: (layout[i]["x"], layout[i]["y"]))
        objs = []
        self.index_to_id = {}
        for new_id, i in enumerate(order, start=1):
            item = layout[i]
            cx, cy = item["x"] * self.width, item["y"] * self.height
            draw_shape(img, item["shape"], item["colour"], cx, cy, self.size)
            self.index_to_id[i] = new_id
            objs.append(SceneObject(new_id, item["shape"], item["colour"], cx, cy,
                                    self.size * 1.3, self.size * 1.3, float(item.get("conf", 0.95))))
        self._frame = img
        self._scene = Scene(objs, self.width, self.height)

    def read(self):
        if self._frame is None:
            self.set_layout([])
        return self._frame.copy()

    @property
    def scene(self) -> Scene:
        return self._scene

    def release(self) -> None:
        pass


class MockDetector:
    """Returns the ground-truth scene of a MockCamera."""

    def __init__(self, camera: MockCamera):
        self.camera = camera

    def detect(self, frame) -> Scene:
        return self.camera.scene


# ------------------------------------------------------------- real camera
class OpenCVCamera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        return frame

    def release(self) -> None:
        self.cap.release()


class BaslerCamera:  # pragma: no cover - needs hardware
    """Basler camera via pypylon (pip install pypylon), as used in INA700."""

    def __init__(self):
        from pypylon import pylon

        self.pylon = pylon
        self.cam = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        self.cam.Open()
        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        self.conv = pylon.ImageFormatConverter()
        self.conv.OutputPixelFormat = pylon.PixelType_BGR8packed
        self.conv.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    def read(self):
        res = self.cam.RetrieveResult(5000, self.pylon.TimeoutHandling_ThrowException)
        try:
            if not res.GrabSucceeded():
                raise RuntimeError("Basler grab failed")
            return self.conv.Convert(res).GetArray()
        finally:
            res.Release()

    def release(self) -> None:
        self.cam.StopGrabbing()
        self.cam.Close()


# ------------------------------------------------------------------ colour
def classify_colour(bgr_crop) -> str:
    """Name the dominant colour of an object crop using HSV.

    Uses only saturated pixels in the centre of the box, so the table and the
    edges count less. Tune the hue ranges for the lab lighting if needed.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return "unknown"
    h, w = bgr_crop.shape[:2]
    crop = bgr_crop[int(h * 0.25): int(h * 0.75), int(w * 0.25): int(w * 0.75)]
    if crop.size == 0:
        crop = bgr_crop
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat = hsv[hsv[:, 1] > 80]
    if len(sat) < 0.15 * len(hsv):
        v = float(np.median(hsv[:, 2]))
        return "black" if v < 70 else "white"
    hue = sat[:, 0].astype(int)
    # OpenCV hue is 0..179
    bins = {
        "red": ((hue < 8) | (hue >= 165)).sum(),
        "orange": ((hue >= 8) & (hue < 20)).sum(),
        "yellow": ((hue >= 20) & (hue < 35)).sum(),
        "green": ((hue >= 35) & (hue < 85)).sum(),
        "blue": ((hue >= 85) & (hue < 130)).sum(),
        "purple": ((hue >= 130) & (hue < 165)).sum(),
    }
    return max(bins, key=bins.get)


# -------------------------------------------------------------------- YOLO
class YoloDetector:  # pragma: no cover - needs weights
    """Ultralytics YOLO (INA700 model) + HSV colour.

    class_map maps model class names to our shape names, e.g. {"Square": "square"}.
    """

    def __init__(self, weights: str, conf: float = 0.5, class_map: dict | None = None, imgsz: int = 640):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.class_map = {k.lower(): v for k, v in (class_map or {}).items()}

    def detect(self, frame) -> Scene:
        h, w = frame.shape[:2]
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        raw = []
        for box in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            name = res.names[int(box.cls[0])].lower()
            shape = self.class_map.get(name, name)
            crop = frame[int(y1):int(y2), int(x1):int(x2)]
            raw.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, shape, classify_colour(crop), float(box.conf[0])))
        raw.sort(key=lambda r: (r[0], r[1]))  # ids left to right
        objs = [SceneObject(i + 1, r[4], r[5], r[0], r[1], r[2], r[3], r[6]) for i, r in enumerate(raw)]
        return Scene(objs, w, h)


class ImageCamera:
    """Plays still images (a file or a folder), e.g. INA700's calibration_frame.png.

    Lets you test the INA700 model and the whole system at a desk with no camera.
    Press N in free mode to go to the next image.
    """

    def __init__(self, path: str):
        import glob
        import os

        if os.path.isdir(path):
            files = sorted(f for f in glob.glob(os.path.join(path, "*"))
                           if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
        else:
            files = [path]
        if not files:
            raise FileNotFoundError(f"no images in {path}")
        self.files = files
        self.i = 0
        self._frame = None
        self._load()

    def _load(self):
        self._frame = cv2.imread(self.files[self.i])
        if self._frame is None:
            raise RuntimeError(f"cannot read {self.files[self.i]}")

    def next(self):
        self.i = (self.i + 1) % len(self.files)
        self._load()

    def read(self):
        return self._frame.copy()

    def release(self) -> None:
        pass


def make_camera_and_detector(cfg: dict):
    cam_cfg = cfg.get("camera", {})
    det_cfg = cfg.get("detector", {})
    ina = cfg.get("ina700", {})
    ctype = cam_cfg.get("type", "mock")
    if ctype == "mock":
        cam = MockCamera(cam_cfg.get("width", 960), cam_cfg.get("height", 600))
    elif ctype == "opencv":
        cam = OpenCVCamera(cam_cfg.get("index", 0), cam_cfg.get("width", 1280), cam_cfg.get("height", 720))
    elif ctype == "basler":
        cam = BaslerCamera()
    elif ctype == "ina700":
        from .ina700 import Ina700Camera

        cam = Ina700Camera(ina["root"])
    elif ctype == "image":
        cam = ImageCamera(cam_cfg["path"])
    else:
        raise ValueError(f"unknown camera type {ctype}")

    dtype = det_cfg.get("type", "mock")
    if dtype == "mock":
        if not isinstance(cam, MockCamera):
            raise ValueError("detector 'mock' only works with camera 'mock'")
        det = MockDetector(cam)
    elif dtype == "ina700":
        from .ina700 import AsyncDetector, Ina700Detector

        det = AsyncDetector(Ina700Detector(
            ina["root"], ina.get("weights"), float(ina.get("conf", 0.25)), int(ina.get("imgsz", 640)),
            ina.get("shapes"), bool(ina.get("shape_check", True)), int(cam_cfg.get("view_rotate", 0)),
            ina.get("colour_names")), interval_s=float(det_cfg.get("interval_s", 1.0)))
        det.static = isinstance(cam, ImageCamera)
    elif dtype == "yolo":
        det = YoloDetector(det_cfg["weights"], det_cfg.get("conf", 0.5), det_cfg.get("class_map"),
                           det_cfg.get("imgsz", 640))
    else:
        raise ValueError(f"unknown detector type {dtype}")
    return cam, det
