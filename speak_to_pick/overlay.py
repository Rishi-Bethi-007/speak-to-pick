"""AR overlay: boxes and labels drawn on the live camera image, plus a side panel.

- every detected object: thin grey box
- candidates in a question: yellow box with a big number badge
- chosen object: thick green box with "PICK"
- side panel: strategy, status, and the dialogue transcript
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

import cv2
import numpy as np

from .scene import Scene

GREY = (170, 170, 170)
YELLOW = (0, 215, 255)
GREEN = (60, 200, 60)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
DARK = (35, 35, 35)
PANEL_W = 420
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class OverlayState:
    strategy: str = ""
    status: str = "Ready. Say or type a command."
    options: list[int] = field(default_factory=list)   # numbered candidates
    confirm: int | None = None                          # single object being confirmed
    chosen: int | None = None                           # object being picked
    transcript: list[tuple[str, str]] = field(default_factory=list)  # (who, text)
    listening: bool = False
    target_hint: int | None = None   # study: the task's target (shown only on the experimenter view)
    banner: str = ""                 # study: trial info
    info: str = ""                   # small status line, e.g. detection time


def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode()


def _badge(img, x, y, text, colour):
    cv2.circle(img, (x, y), 18, colour, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 18, DARK, 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.75, 2)
    cv2.putText(img, text, (x - tw // 2, y + th // 2), FONT, 0.75, DARK, 2, cv2.LINE_AA)


def _target_arrow(img, o, scale):
    """Study: which object the participant should ask for. A white arrow with a black
    outline below the object, so it is visible on every part colour and never covers
    the option badges (top right) or the PICK label."""
    cx = int(o.cx)
    y_tip = int(o.bbox[3] + 6 * scale)
    L, hw, sw = int(46 * scale), int(17 * scale), int(6 * scale)
    pts = np.array([[cx, y_tip], [cx - hw, y_tip + hw], [cx - sw, y_tip + hw], [cx - sw, y_tip + L],
                    [cx + sw, y_tip + L], [cx + sw, y_tip + hw], [cx + hw, y_tip + hw]], np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255), cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (20, 20, 20), max(2, int(2 * scale)), cv2.LINE_AA)


def render(frame, scene: Scene | None, st: OverlayState, show_target: bool = False):
    img = frame.copy()
    h, w = img.shape[:2]
    scale = max(0.6, w / 960)

    if scene is not None:
        for o in scene.objects:
            x1, y1, x2, y2 = o.bbox
            colour, thick = GREY, 1
            if o.id in st.options:
                colour, thick = YELLOW, 3
            if st.confirm == o.id:
                colour, thick = YELLOW, 3
            if st.chosen == o.id:
                colour, thick = GREEN, 4
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick, cv2.LINE_AA)
            # no object ids on screen: participants would mix them up with the option numbers
            if o.id in st.options:
                _badge(img, x2, y1, str(st.options.index(o.id) + 1), YELLOW)
            if st.confirm == o.id:
                _badge(img, x2, y1, "?", YELLOW)
            if st.chosen == o.id:
                cv2.putText(img, "PICK", (x1, y2 + int(22 * scale)), FONT, 0.7 * scale, GREEN, 2, cv2.LINE_AA)
            if show_target and st.target_hint == o.id:
                _target_arrow(img, o, scale)

    if st.listening:
        cv2.circle(img, (30, 30), 12, RED, -1, cv2.LINE_AA)
        cv2.putText(img, "LISTENING", (50, 37), FONT, 0.7, RED, 2, cv2.LINE_AA)

    panel = np.full((h, PANEL_W, 3), (250, 250, 248), np.uint8)
    y = 34
    cv2.putText(panel, "Speak-to-Pick", (16, y), FONT, 0.8, DARK, 2, cv2.LINE_AA)
    y += 28
    if st.strategy:
        label = st.strategy if st.strategy.startswith(("Version", "Practice")) else f"Strategy: {st.strategy}"
        cv2.putText(panel, _ascii(label), (16, y), FONT, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        y += 22
    if st.banner:
        cv2.putText(panel, _ascii(st.banner), (16, y), FONT, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        y += 22
    if st.info:
        cv2.putText(panel, _ascii(st.info), (16, y), FONT, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
        y += 20
    cv2.line(panel, (16, y), (PANEL_W - 16, y), (210, 210, 210), 1)
    y += 26
    for line in textwrap.wrap(_ascii(st.status), 40):
        cv2.putText(panel, line, (16, y), FONT, 0.55, DARK, 1, cv2.LINE_AA)
        y += 22
    y += 8
    cv2.line(panel, (16, y), (PANEL_W - 16, y), (210, 210, 210), 1)
    y += 24
    # transcript, newest at the bottom; keep what fits
    lines: list[tuple[str, tuple]] = []
    for who, text in st.transcript[-12:]:
        colour = (150, 90, 20) if who == "you" else DARK
        wrapped = textwrap.wrap(_ascii(f"{'You' if who == 'you' else 'Robot'}: {text}"), 44)
        lines.extend((ln, colour) for ln in wrapped)
        lines.append(("", DARK))
    max_lines = max(1, (h - y - 10) // 20)
    for ln, colour in lines[-max_lines:]:
        cv2.putText(panel, ln, (16, y), FONT, 0.48, colour, 1, cv2.LINE_AA)
        y += 20
    return np.hstack([img, panel])
