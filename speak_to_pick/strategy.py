"""Ambiguity strategies: the independent variable of the study.

Given the matcher's candidates, a strategy decides what the system does:

- GUESS      never asks. Acts on the most likely candidate, even if several fit.
- CONFIRM    always asks. Confirms a single match ("the blue star?") and asks
             which one when several fit. The cautious baseline.
- ADAPTIVE   asks only when it needs to (Horvitz 1999: act / ask / wait).
             One clear match -> act. One unclear match -> confirm.
             2-3 matches -> ask which one. More -> ask the operator to be
             more specific. No match -> say so and wait.

The adaptive rule uses the NUMBER of matching objects plus the matcher's
`exact` flag, not an LLM's self-reported confidence, which is poorly calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .matcher import MatchResult
from .scene import Scene, group_description, relative_labels

ACT = "act"
CONFIRM = "confirm"
ASK = "ask"
REFINE = "refine"
NOT_FOUND = "not_found"


@dataclass
class Decision:
    kind: str                       # act | confirm | ask | refine | not_found
    target: int | None = None       # object id to pick (act/confirm)
    options: list[int] = field(default_factory=list)  # numbered options shown (ask/refine)
    say: str = ""                   # what the system says / shows

    @property
    def is_question(self) -> bool:
        return self.kind in (CONFIRM, ASK, REFINE)


def question_order(scene: Scene, ids: list[int]) -> list[int]:
    """Number options in reading order: left to right (or back to front when they
    are lined up front-to-back), so 'number 1' is always the leftmost."""
    objs = scene.subset(ids)
    if len(objs) < 2:
        return list(ids)
    xs, ys = [o.cx for o in objs], [o.cy for o in objs]
    if max(xs) - min(xs) >= max(ys) - min(ys):
        objs.sort(key=lambda o: (o.cx, o.cy))
    else:
        objs.sort(key=lambda o: (o.cy, o.cx))
    return [o.id for o in objs]


def _ask_text(scene: Scene, options: list[int]) -> str:
    objs = scene.subset(options)
    objs = sorted(objs, key=lambda o: options.index(o.id))
    labels = relative_labels(objs, scene)
    parts = [f"number {i + 1} {_where(labels[o.id])}" for i, o in enumerate(objs)]
    if len(parts) > 1:
        listing = ", ".join(parts[:-1]) + " and " + parts[-1]
    else:
        listing = parts[0]
    return f"I see {group_description(objs)}: {listing}. Which one?"


def _where(label: str) -> str:
    if label == "middle":
        return "in the middle"
    if label in ("left", "right", "far left", "far right"):
        return f"on the {label}"
    if label in ("front", "back"):
        return f"at the {label}"
    if label in ("nearest", "furthest back"):
        return label
    return label


def _confirm_text(scene: Scene, oid: int) -> str:
    o = scene.get(oid)
    return f"The {o.colour} {o.shape}? Say yes or no."


def _not_found_text(match: MatchResult) -> str:
    if match.interpretation and "nothing" not in match.interpretation:
        return f"I can't find that on the table (I understood: {match.interpretation}). Please try again."
    return "I can't find that on the table. Please try again."


class Strategy:
    name = "base"

    def decide(self, match: MatchResult, scene: Scene) -> Decision:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _act(scene: Scene, oid: int) -> Decision:
        o = scene.get(oid)
        return Decision(ACT, target=oid, say=f"Picking the {o.colour} {o.shape}.")


class GuessStrategy(Strategy):
    """Never asks. When several objects fit, it picks one of them at random.

    Random, not "the first candidate": the candidate order depends on how the
    layout was built, so a fixed choice would be right on some study blocks and
    wrong on others. In the study the choice is seeded per participant and task
    (reseed), so a session can be replayed exactly.
    """

    name = "guess"

    def __init__(self, seed=None):
        import random

        self.rng = random.Random(seed)

    def reseed(self, key) -> None:
        self.rng.seed(str(key))

    def decide(self, match: MatchResult, scene: Scene) -> Decision:
        if not match.candidates:
            return Decision(NOT_FOUND, say=_not_found_text(match))
        return self._act(scene, self.rng.choice(sorted(match.candidates)))


class ConfirmStrategy(Strategy):
    name = "confirm"

    def decide(self, match: MatchResult, scene: Scene) -> Decision:
        c = match.candidates
        if not c:
            return Decision(NOT_FOUND, say=_not_found_text(match))
        if len(c) == 1:
            return Decision(CONFIRM, target=c[0], options=[c[0]], say=_confirm_text(scene, c[0]))
        opts = question_order(scene, c[:5])
        return Decision(ASK, options=opts, say=_ask_text(scene, opts))


class AdaptiveStrategy(Strategy):
    name = "adaptive"

    def __init__(self, max_options: int = 3):
        self.max_options = max_options

    def decide(self, match: MatchResult, scene: Scene) -> Decision:
        c = match.candidates
        if not c:
            return Decision(NOT_FOUND, say=_not_found_text(match))
        if len(c) == 1:
            if match.exact:
                return self._act(scene, c[0])
            return Decision(CONFIRM, target=c[0], options=[c[0]], say=_confirm_text(scene, c[0]))
        if len(c) <= self.max_options:
            opts = question_order(scene, c)
            return Decision(ASK, options=opts, say=_ask_text(scene, opts))
        opts = question_order(scene, c[:5])
        return Decision(
            REFINE, options=opts,
            say=f"I see {len(c)} objects that could fit. Can you be more specific, for example the colour or where it is?",
        )


STRATEGIES = {
    "guess": GuessStrategy,
    "confirm": ConfirmStrategy,
    "adaptive": AdaptiveStrategy,
}


def make_strategy(name: str) -> Strategy:
    try:
        return STRATEGIES[name.lower()]()
    except KeyError as e:
        raise ValueError(f"unknown strategy {name!r}; choose from {list(STRATEGIES)}") from e
