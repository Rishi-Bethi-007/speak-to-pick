"""Bridge test against the real INA700 code (no model, no robot needed).

Runs only when the INA700 folder is available:
    INA700_ROOT=/path/to/pi4_working.grade python -m pytest tests/test_ina700_bridge.py -q

The YOLO model is replaced by a simple contour finder that produces INA700
Detection objects, so everything after detection is the real INA700 code:
colour, calibration from the marker, pick command, and the TCP link, with a
fake robot that connects to the PC exactly like MainModule.mod does.
"""

import os
import socket
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = os.environ.get("INA700_ROOT", "")
pytestmark = pytest.mark.skipif(not (ROOT and Path(ROOT, "scripts", "pipeline.py").is_file()),
                                reason="set INA700_ROOT to the INA700 folder to run this test")


def contour_detections(pipeline, frame):
    """Stand-in for the YOLO model: coloured blobs -> INA700 Detection objects."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > 90) & (hsv[..., 2] > 50)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in contours:
        if cv2.contourArea(c) < 3000:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        corners = cv2.boxPoints(((cx, cy), (w, h), ang))
        n = len(cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True))
        name = {3: "triangle", 4: "square", 6: "hexagon"}.get(n, "star" if n >= 9 else "circle")
        dets.append(pipeline.Detection(pipeline.CLASSES.index(name), 0.9, (float(cx), float(cy)), float(ang),
                                       tuple((float(x), float(y)) for x, y in corners)))
    return dets


@pytest.fixture(scope="module")
def ina():
    from speak_to_pick.ina700 import load_ina700

    return load_ina700(ROOT)


def test_scene_from_real_frame(ina):
    pipeline, _cal = ina
    from speak_to_pick.ina700 import scene_from_detections

    frame = cv2.imread(str(Path(ROOT, "data", "captured_frames", "calibration_frame.png")))
    dets = contour_detections(pipeline, frame)
    scene = scene_from_detections(frame, dets, pipeline.colour_of)
    assert len(scene.objects) >= 4  # the stand-in finder only sees the saturated parts
    assert {o.colour for o in scene.objects} <= {"red", "blue", "green", "black", "white", "unknown"}
    # ids run left to right in the view
    xs = [o.cx for o in scene.objects]
    assert xs == sorted(xs)
    # a half turn puts the leftmost object on the right
    flipped = scene_from_detections(frame, dets, pipeline.colour_of, view_rotate=2)
    assert flipped.objects[-1].shape == scene.objects[0].shape


def test_pick_line_reaches_a_fake_robot(ina, tmp_path):
    pipeline, calibrate = ina
    from speak_to_pick.ina700 import Ina700Robot, scene_from_detections

    frame = cv2.imread(str(Path(ROOT, "data", "captured_frames", "calibration_frame.png")))
    plane = calibrate.calibration_from_corners(calibrate.find_marker(frame))
    cal = tmp_path / "calibration.json"
    calibrate.save_calibration(plane, cal)

    robot = Ina700Robot(ROOT, "127.0.0.1", 0, str(cal))
    # the "robot" connects in, like MainModule.mod's RobotAsClientConnect
    client = socket.create_connection(("127.0.0.1", robot.port), timeout=5)
    for _ in range(50):
        if robot.connected:
            break
        time.sleep(0.05)
    assert robot.connected

    dets = contour_detections(pipeline, frame)
    scene = scene_from_detections(frame, dets, pipeline.colour_of)
    obj = scene.objects[0]
    reply = robot.pick(obj, scene)
    expected = pipeline.encode_command(plane.to_pick_command(scene.meta["detections"][obj.id], image=frame))
    if reply.startswith("ERR"):
        pytest.skip(f"pick refused by the INA700 safety checks: {reply}")
    data = client.recv(256).decode().strip()
    assert data == expected
    slot, x, y, z, a = data.split(";")
    assert int(slot) == pipeline.SLOT[obj.shape] and abs(float(x)) <= 200 and abs(float(y)) <= 200
    client.close()
    robot.close()


def test_neutral_colours_on_the_sample_frame(ina):
    """White, grey and black parts under the dim lab light (boxes measured on the sample frame)."""
    pipeline, _cal = ina
    from speak_to_pick.ina700 import part_colour

    frame = cv2.imread(str(Path(ROOT, "data", "captured_frames", "calibration_frame.png")))
    s = 2448 / 1644
    boxes = {"white": [(746, 333, 937, 520), (448, 976, 690, 1215)], "black": [(1050, 352, 1229, 525)],
             "grey": [(722, 1077, 903, 1240)], "red": [(486, 333, 671, 516), (1004, 998, 1225, 1219)],
             "blue": [(416, 671, 596, 840)], "green": [(1071, 688, 1300, 908)]}
    for expected, bs in boxes.items():
        for x1, y1, x2, y2 in bs:
            X1, Y1, X2, Y2 = [v * s for v in (x1, y1, x2, y2)]
            d = pipeline.Detection(0, 0.9, ((X1 + X2) / 2, (Y1 + Y2) / 2), 0.0,
                                   ((X1, Y1), (X2, Y1), (X2, Y2), (X1, Y2)))
            assert part_colour(frame, d, pipeline.colour_of) == expected, (expected, (x1, y1))
