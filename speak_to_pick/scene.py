"""Scene model: the objects the camera sees, plus spatial helpers.

Image coordinates: x grows to the right, y grows downwards. With the camera
looking down at the table from the operator's side, the bottom of the image is
the edge of the table nearest the operator ("front") and the top is "back".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

SHAPES = ["circle", "square", "triangle", "star", "hexagon"]
COLOURS = ["red", "blue", "green", "yellow", "orange", "purple", "black", "grey", "white"]


@dataclass
class SceneObject:
    id: int
    shape: str
    colour: str
    cx: float  # centre, pixels
    cy: float
    w: float = 60.0
    h: float = 60.0
    conf: float = 1.0

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (
            int(self.cx - self.w / 2),
            int(self.cy - self.h / 2),
            int(self.cx + self.w / 2),
            int(self.cy + self.h / 2),
        )

    def label(self) -> str:
        return f"{self.colour} {self.shape}"


@dataclass
class Scene:
    objects: list[SceneObject]
    width: int = 960
    height: int = 600
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ access
    def get(self, obj_id: int) -> SceneObject | None:
        for o in self.objects:
            if o.id == obj_id:
                return o
        return None

    def ids(self) -> list[int]:
        return [o.id for o in self.objects]

    def subset(self, ids: list[int]) -> list[SceneObject]:
        wanted = set(ids)
        return [o for o in self.objects if o.id in wanted]

    # ----------------------------------------------------------------- spatial
    def zone(self, o: SceneObject) -> str:
        """Absolute zone on the table, e.g. 'back left' or 'centre'."""
        nx, ny = o.cx / self.width, o.cy / self.height
        horiz = "left" if nx < 1 / 3 else ("right" if nx > 2 / 3 else "centre")
        vert = "back" if ny < 0.4 else ("front" if ny > 0.6 else "")
        if vert and horiz == "centre":
            return vert
        return f"{vert} {horiz}".strip()

    def describe(self) -> list[dict]:
        """Object list as plain dicts, for prompts and logs."""
        out = []
        for o in sorted(self.objects, key=lambda o: o.id):
            out.append(
                {
                    "id": o.id,
                    "colour": o.colour,
                    "shape": o.shape,
                    "zone": self.zone(o),
                    "x": round(o.cx / self.width, 3),
                    "y": round(o.cy / self.height, 3),
                }
            )
        return out

    def to_prompt_json(self) -> str:
        return json.dumps(self.describe(), indent=None)

    def scaled(self, s: float) -> "Scene":
        """Copy with positions scaled (for showing a big camera frame smaller)."""
        if s == 1.0:
            return self
        objs = [SceneObject(o.id, o.shape, o.colour, o.cx * s, o.cy * s, o.w * s, o.h * s, o.conf)
                for o in self.objects]
        return Scene(objs, int(self.width * s), int(self.height * s), self.meta)

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "objects": [asdict(o) for o in self.objects],
        }


def relative_labels(objs: list[SceneObject], scene: Scene) -> dict[int, str]:
    """Short labels that tell a few candidates apart, e.g. left / right.

    Used when the system asks a clarification question.
    """
    n = len(objs)
    if n == 0:
        return {}
    if n == 1:
        return {objs[0].id: scene.zone(objs[0]) or "centre"}
    xs = [o.cx for o in objs]
    ys = [o.cy for o in objs]
    spread_x = max(xs) - min(xs)
    spread_y = max(ys) - min(ys)
    if spread_x >= spread_y:
        ordered = sorted(objs, key=lambda o: o.cx)
        names = {2: ["left", "right"], 3: ["left", "middle", "right"]}.get(n)
        if names is None:
            names = ["far left"] + [f"{i + 1}{_suffix(i + 1)} from left" for i in range(1, n - 1)] + ["far right"]
    else:
        ordered = sorted(objs, key=lambda o: o.cy)
        names = {2: ["back", "front"], 3: ["back", "middle", "front"]}.get(n)
        if names is None:
            names = ["furthest back"] + [f"{i + 1}{_suffix(i + 1)} from back" for i in range(1, n - 1)] + ["nearest"]
    return {o.id: name for o, name in zip(ordered, names)}


def _suffix(n: int) -> str:
    return {1: "st", 2: "nd", 3: "rd"}.get(n if n < 20 else n % 10, "th")


def plural(word: str, n: int) -> str:
    if n == 1:
        return word
    if word.endswith("x"):
        return word + "es"
    return word + "s"


NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine",
}


def group_description(objs: list[SceneObject]) -> str:
    """'two red squares', or 'three objects' when they differ."""
    n = len(objs)
    count = NUMBER_WORDS.get(n, str(n))
    colours = {o.colour for o in objs}
    shapes = {o.shape for o in objs}
    if len(shapes) == 1:
        noun = plural(next(iter(shapes)), n)
        if len(colours) == 1:
            return f"{count} {next(iter(colours))} {noun}"
        return f"{count} {noun}"
    if len(colours) == 1:
        return f"{count} {next(iter(colours))} {plural('object', n)}"
    return f"{count} {plural('object', n)}"
