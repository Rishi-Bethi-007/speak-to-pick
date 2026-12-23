"""Printable task cards: one page per task, showing the layout and the target.

Print them, cut them out, and use them in the live study:
- the experimenter arranges the objects as on the card,
- the participant sees the card (target circled) and gives the command.
"""

from __future__ import annotations

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .vision import MockCamera  # noqa: E402


def card_image(task: dict, cam: MockCamera):
    cam.set_layout(task["objects"])
    img = cam.read()
    tid = cam.index_to_id[task["target"]]
    o = cam.scene.get(tid)
    cv2.circle(img, (int(o.cx), int(o.cy)), int(o.w * 0.85), (40, 40, 230), 4, cv2.LINE_AA)
    cv2.arrowedLine(img, (int(o.cx), int(o.cy - o.h * 2.0)), (int(o.cx), int(o.cy - o.h * 0.95)),
                    (40, 40, 230), 4, cv2.LINE_AA, tipLength=0.35)
    # operator side marker
    h, w = img.shape[:2]
    cv2.putText(img, "OPERATOR SIDE", (w // 2 - 95, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 2,
                cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_cards(tasks: dict, out_pdf: str) -> str:
    os.makedirs(os.path.dirname(out_pdf) or ".", exist_ok=True)
    cam = MockCamera(texture=False)
    pages = [("Practice", t) for t in tasks.get("practice", [])]
    for b, ts in tasks.get("blocks", {}).items():
        pages += [(f"Block {b}", t) for t in ts]
    with PdfPages(out_pdf) as pdf:
        for group, task in pages:
            fig = plt.figure(figsize=(8.27, 5.83))  # A5 landscape
            ax = fig.add_axes([0.04, 0.06, 0.92, 0.80])
            ax.imshow(card_image(task, cam))
            ax.axis("off")
            amb = "ambiguous" if task.get("ambiguous") else "unambiguous"
            fig.text(0.04, 0.92, f"{task['id']}", fontsize=22, weight="bold")
            fig.text(0.16, 0.925, f"{group}  |  pick the circled object", fontsize=12)
            fig.text(0.96, 0.925, f"experimenter: {amb}", fontsize=8, ha="right", color="0.5")
            pdf.savefig(fig)
            plt.close(fig)
    print(f"[cards] {len(pages)} cards -> {out_pdf}")
    return out_pdf
