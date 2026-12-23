"""Bridge to the INA700 code: Basler camera, OBB YOLO model, colour, calibration, robot link.

Nothing in the INA700 folder is changed. This module imports its `scripts/`
(pipeline.py, calibrate.py, camera.py) and, if present, the shape check from
`grade_levels/grade_common.py`.

What comes from INA700
- Camera:      camera.BaslerSource
- Detection:   pipeline.ShapeDetector (ncnn / ONNX OBB model, 5 classes) at --imgsz
- Colour:      pipeline.colour_of  -> red, blue, green, black, white (or unknown)
- Shape check: grade_common.wrong_shape (a star or square mislabelled as another shape)
- Pixels->mm:  calibrate.PlaneCalibration from data/calibration.json (100 mm marker)
- Angle:       PlaneCalibration.to_pick_command (with the robot's angle teaching)
- Robot link:  pipeline.TcpTransport, the PC LISTENS (default port 5000) and the
               robot connects; one line per pick: slot;x;y;z;angle  (MainModule.mod)
               The operator still presses the yellow button before every pick.
"""

from __future__ import annotations

import importlib
import sys
import threading
from pathlib import Path

import numpy as np

from .scene import Scene, SceneObject


# ---------------------------------------------------------------- imports
def load_ina700(root: str | Path):
    """Make the INA700 scripts importable and return (pipeline, calibrate)."""
    root = Path(root).expanduser().resolve()
    scripts = root / "scripts"
    if not (scripts / "pipeline.py").is_file():
        raise FileNotFoundError(
            f"INA700 code not found: {scripts / 'pipeline.py'} is missing. "
            f"Set ina700.root in config.yaml to the folder that holds scripts/, data/ and runs/.")
    for p in (scripts, root / "grade_levels"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    pipeline = importlib.import_module("pipeline")
    calibrate = importlib.import_module("calibrate")
    return pipeline, calibrate


def _shape_check():
    """grade_common.wrong_shape if available (it imports the INA700 dashboard)."""
    try:
        return importlib.import_module("grade_common").wrong_shape
    except Exception as e:  # pragma: no cover - depends on the INA700 install
        print(f"[ina700] shape check unavailable: {e}")
        return None


# --------------------------------------------------------------- geometry
def rotate_point(x: float, y: float, w: int, h: int, k: int) -> tuple[float, float]:
    """Point in a frame rotated k*90 degrees clockwise (same as np.rot90(frame, -k))."""
    k %= 4
    if k == 0:
        return x, y
    if k == 1:
        return h - 1 - y, x
    if k == 2:
        return w - 1 - x, h - 1 - y
    return y, w - 1 - x


def rotate_frame(frame, k: int):
    k %= 4
    return frame if k == 0 else np.ascontiguousarray(np.rot90(frame, -k))


# ----------------------------------------------------------------- camera
class Ina700Camera:  # pragma: no cover - needs the Basler camera
    """The INA700 Basler source. Close Pylon Viewer first: it holds the camera."""

    def __init__(self, root: str | Path):
        load_ina700(root)
        camera = importlib.import_module("camera")
        self.source = camera.BaslerSource()

    def read(self):
        frame = self.source.read()
        if frame is None:
            raise RuntimeError("Basler camera returned no frame")
        return frame

    def release(self) -> None:
        self.source.close()


# --------------------------------------------------------------- detector
DEFAULT_COLOUR_NAMES = {"grey": "black"}  # the dark metallic triangle is called black


def part_colour(frame, detection, colour_of) -> str:
    """Colour of one part: white / grey / black from its brightness, else INA700's colour.

    INA700's colour_of only calls a part white when it is very bright (V >= 215),
    which fails under dim lab light, and can read a grey part as green. So first
    look at the part's own pixels (those that differ from the sheet around it):
    - almost nothing differs from the sheet  -> white (white part on white sheet)
    - dark                                    -> black
    - unsaturated                             -> grey (or white if as bright as the sheet)
    - saturated                               -> INA700 colour_of (red/blue/green)
    """
    import cv2

    h, w = frame.shape[:2]
    pts = np.array(detection.corners, dtype=float)
    x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
    x2, y2 = min(w, int(pts[:, 0].max()) + 1), min(h, int(pts[:, 1].max()) + 1)
    crop = frame[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch < 12 or cw < 12:
        return colour_of(frame, detection)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    b = max(3, int(0.06 * min(ch, cw)))
    ring = np.zeros((ch, cw), bool)
    ring[:b, :] = ring[-b:, :] = ring[:, :b] = ring[:, -b:] = True
    core = np.zeros_like(ring)
    core[ch // 6: ch - ch // 6, cw // 6: cw - cw // 6] = True
    bg = np.median(crop[ring].astype(float), axis=0)
    fg = (np.linalg.norm(crop.astype(float) - bg, axis=2) > 18) & core
    if fg.sum() < 0.2 * core.sum():
        return "white"
    sat = float(np.median(hsv[..., 1][fg]))
    val = float(np.median(hsv[..., 2][fg]))
    ring_val = float(np.median(hsv[..., 2][ring]))
    if val < 45:
        return "black"
    if sat < 70:
        return "white" if val >= ring_val - 10 else "grey"
    c = colour_of(frame, detection)
    return c if c in ("red", "green", "blue") else "unknown"


def scene_from_detections(frame, detections, colour_of, shapes: list[str] | None = None,
                          view_rotate: int = 0, min_conf: float = 0.0,
                          colour_names: dict | None = None) -> Scene:
    """Turn INA700 Detection objects into a Speak-to-Pick Scene.

    Positions are given in the VIEW (rotated so the operator's side is at the
    bottom), which is what "left", "right", "front" refer to. The original
    detection is kept in scene.meta, so the robot gets the true pixel position.
    """
    h, w = frame.shape[:2]
    vw, vh = (h, w) if view_rotate % 2 else (w, h)
    rows = []
    for d in detections:
        if shapes and d.name not in shapes:
            continue
        if d.confidence < min_conf:
            continue
        corners = np.array(d.corners, dtype=float)
        rot = np.array([rotate_point(x, y, w, h, view_rotate) for x, y in corners])
        cx, cy = rotate_point(d.center[0], d.center[1], w, h, view_rotate)
        bw, bh = float(np.ptp(rot[:, 0])), float(np.ptp(rot[:, 1]))
        colour = part_colour(frame, d, colour_of)
        names = DEFAULT_COLOUR_NAMES if colour_names is None else colour_names
        rows.append((cx, cy, bw, bh, d, names.get(colour, colour)))
    rows.sort(key=lambda r: (r[0], r[1]))  # ids left to right in the view
    objs, dets = [], {}
    for i, (cx, cy, bw, bh, d, colour) in enumerate(rows, start=1):
        objs.append(SceneObject(i, d.name, colour, float(cx), float(cy), float(bw), float(bh), float(d.confidence)))
        dets[i] = d
    return Scene(objs, vw, vh, meta={"source": "ina700", "detections": dets, "image": frame,
                                     "view_rotate": view_rotate})


class Ina700Detector:  # pragma: no cover - needs ultralytics + the model
    def __init__(self, root: str | Path, weights: str | None = None, conf: float = 0.25, imgsz: int = 640,
                 shapes: list[str] | None = None, shape_check: bool = True, view_rotate: int = 0,
                 colour_names: dict | None = None):
        self.pipeline, _cal = load_ina700(root)
        self.colour_names = colour_names
        model_path = Path(weights) if weights else self.pipeline.MODEL_PATH
        if weights and not model_path.is_absolute():
            model_path = Path(root).expanduser().resolve() / model_path
        self.det = self.pipeline.ShapeDetector(model_path=model_path, conf=conf)
        self.imgsz = imgsz
        self.shapes = shapes
        self.view_rotate = view_rotate
        self.wrong_shape = _shape_check() if shape_check else None

    def raw_detections(self, frame):
        import time

        p = self.pipeline
        t0 = time.perf_counter()
        preds = list(self.det.model.predict(frame, conf=self.det.conf, device=self.det.device,
                                            imgsz=self.imgsz, verbose=False))
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.count = getattr(self, "count", 0) + 1
        if self.count <= 2:  # the time is shown in the window; print only the first runs
            print(f"[ina700] inference: {self.last_ms:.0f} ms")
        dets = p.detections_from_result(preds[0]) if preds else []
        if self.wrong_shape is not None:
            kept = []
            for d in dets:
                why = self.wrong_shape(frame, d)
                if why:
                    print(f"[ina700] rejected {d.name}: {why}")
                else:
                    kept.append(d)
            dets = kept
        return dets

    def detect(self, frame) -> Scene:
        return scene_from_detections(frame, self.raw_detections(frame), self.pipeline.colour_of,
                                     self.shapes, self.view_rotate, colour_names=self.colour_names)


class AsyncDetector:
    """Runs a slow detector on a background thread; detect() never blocks the window.

    - live camera: re-detects at most every `interval_s` seconds
    - still image: detects once, again only after invalidate() (next image)
    detect(frame) returns the latest finished scene.
    """

    def __init__(self, detector, interval_s: float = 1.0, empty_size: tuple[int, int] = (960, 600)):
        import time

        self._time = time
        self.detector = detector
        self.interval_s = interval_s
        self.static = False
        self._frame = None
        self._scene = Scene([], *empty_size)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._last_start = 0.0
        self._done_static = False
        self.busy = False
        self.count = 0
        threading.Thread(target=self._run, daemon=True).start()

    @property
    def last_ms(self) -> float | None:
        return getattr(self.detector, "last_ms", None)

    def invalidate(self) -> None:
        """Call when the picture changed (e.g. next still image)."""
        self._done_static = False
        self._last_start = 0.0

    def _run(self):
        while True:
            self._event.wait()
            self._event.clear()
            with self._lock:
                frame = self._frame
            if frame is None:
                continue
            self.busy = True
            try:
                scene = self.detector.detect(frame)
                with self._lock:
                    self._scene = scene
                    self.count += 1
            except Exception as e:  # keep the window alive
                print(f"[detector] error: {e}")
            finally:
                self.busy = False

    def detect(self, frame) -> Scene:
        with self._lock:
            scene = self._scene
        if self.busy:
            return scene
        now = self._time.monotonic()
        due = (not self._done_static) if self.static else (now - self._last_start >= self.interval_s)
        if due:
            with self._lock:
                self._frame = frame
            self._last_start = now
            self._done_static = True
            self._event.set()
        return scene


# ------------------------------------------------------------------ robot
class Ina700Robot:  # network parts need the robot; logic is tested with a fake client
    """Sends one INA700 pick line per executed command.

    The PC listens on host:port; start MainModule on the robot, it connects in.
    """

    def __init__(self, root: str | Path, host: str, port: int = 5000, calibration: str | None = None,
                 limit_mm: float = 200.0, connect_now: bool = True):
        self.pipeline, self.calibrate = load_ina700(root)
        teach = self.pipeline.apply_angle_teach()
        print(f"[ina700] {teach}")
        cal_path = Path(calibration) if calibration else self.calibrate.CALIBRATION_PATH
        self.plane = self.calibrate.load_plane(cal_path)
        if self.plane is None:
            raise RuntimeError(f"No calibration at {cal_path}. Run INA700 'scripts/calibrate.py --live' first.")
        self.limit_mm = limit_mm
        self.host, self.port = host, port
        self.connected = False
        self.log: list[str] = []
        self.transport = None
        if connect_now:
            self.listen()

    def listen(self):
        self.transport = self.pipeline.TcpTransport(host=self.host, port=self.port, server=True)
        self.transport.open()
        self.port = self.transport.port
        print(f"[ina700] listening on {self.host}:{self.port} - start MainModule on the robot")

        def accept():
            try:
                self.transport.accept(timeout_s=None)
                self.connected = True
                print("[ina700] robot connected")
            except Exception as e:
                print(f"[ina700] robot did not connect: {e}")

        threading.Thread(target=accept, daemon=True).start()

    def command_for(self, obj, scene: Scene):
        dets = (scene.meta or {}).get("detections", {})
        det = dets.get(obj.id)
        if det is None:
            raise RuntimeError("this object has no INA700 detection (mock scene?)")
        image = scene.meta.get("image")
        return self.plane.to_pick_command(det, image=image)

    def check(self, cmd, image=None) -> str | None:
        """Why this pick must not be sent, or None. Same limits as MainModule.mod."""
        p = self.pipeline
        why = p.send_blocked() or p.pick_blocked(cmd.shape)
        if why:
            return why
        if abs(cmd.x_mm) > self.limit_mm or abs(cmd.y_mm) > self.limit_mm:
            return f"outside the sheet ({cmd.x_mm:.0f}, {cmd.y_mm:.0f}) mm"
        if image is not None:
            moved = self.calibrate.marker_moved(self.plane, image)
            if moved:
                return f"calibration marker moved: {moved}"
        return None

    def pick(self, obj, scene: Scene | None = None) -> str:
        cmd = self.command_for(obj, scene)
        line = self.pipeline.encode_command(cmd)
        why = self.check(cmd, scene.meta.get("image"))
        if why:
            print(f"[ina700] NOT SENT {line}: {why}")
            return f"ERR;{why}"
        if not self.connected:
            print(f"[ina700] NOT SENT {line}: robot not connected")
            return "ERR;robot not connected"
        self.transport.send_line(line)
        self.log.append(line)
        print(f"[ina700] sent {line}  -> press the yellow button")
        return "SENT;" + line

    def hover(self, obj, scene: Scene | None = None) -> str:
        return "SKIP"  # MainModule.mod has no hover move

    def home(self) -> str:
        return "SKIP"

    def close(self) -> None:
        if self.transport is not None:
            self.transport.close()
