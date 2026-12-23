"""Dialogue manager: one command, any clarification questions, then an action.

State machine
    idle --command--> strategy decides --act--> execute, back to idle
                                       --question--> pending
    pending --answer--> resolve among the options --one left--> execute
                                                  --several---> ask again
                                                  --none------> repeat question
After `max_questions` questions in one exchange, the system gives up and asks
the operator to repeat the command.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .matcher import MatchResult, find_attrs, find_number, normalise
from .scene import Scene
from .strategy import ACT, ASK, CONFIRM, NOT_FOUND, REFINE, Decision, Strategy, _ask_text, question_order

YES = {"yes", "yeah", "yep", "yup", "yea", "correct", "sure", "ok", "okay", "affirmative",
       "exactly", "indeed", "go", "ja", "alright"}
NO = {"no", "nope", "nah", "wrong", "not", "cancel", "nej", "other"}


def is_yes(text: str) -> bool:
    toks = set(normalise(text).split())
    return bool(toks & YES) and not (toks & NO) or normalise(text) in ("that one", "do it", "this one")


def is_no(text: str) -> bool:
    toks = set(normalise(text).split())
    return bool(toks & NO)


@dataclass
class Turn:
    user_text: str
    say: str
    decision: Decision | None = None
    match: MatchResult | None = None
    executed: int | None = None       # object id the robot should pick
    gave_up: bool = False
    t: float = field(default_factory=time.time)


class DialogueManager:
    def __init__(self, matcher, strategy: Strategy, max_questions: int = 3):
        self.matcher = matcher
        self.strategy = strategy
        self.max_questions = max_questions
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self) -> None:
        self.pending: Decision | None = None
        self.scene: Scene | None = None
        self.command: str = ""
        self.questions = 0
        self.history: list[dict] = []
        self.turns: list[Turn] = []

    @property
    def is_pending(self) -> bool:
        return self.pending is not None

    # ---------------------------------------------------------------- entry
    def handle(self, text: str, scene: Scene) -> Turn:
        text = text.strip()
        if not text:
            return Turn(text, "")
        self.history.append({"role": "operator", "text": text})
        turn = self._answer(text) if self.pending else self._command(text, scene)
        self.history.append({"role": "system", "text": turn.say})
        self.turns.append(turn)
        return turn

    # -------------------------------------------------------------- command
    def _command(self, text: str, scene: Scene) -> Turn:
        self.scene = scene  # snapshot: ids and numbers stay stable during the exchange
        self.command = text
        self.questions = 0
        match = self.matcher.match(scene, text, history=self.history[:-1])
        if (match.interpretation or "").endswith("(nothing recognised)") and len(scene.objects) > 1:
            # "Okay", "pick the...", "um": no colour, shape or position at all. Every strategy
            # gets the same reply, so guess never picks a random object on a filler word.
            d = Decision(NOT_FOUND, say="Sorry, I didn't catch which object. Say its colour, shape or where it is.")
            return self._apply(text, d, match)
        return self._apply(text, self.strategy.decide(match, scene), match)

    def _apply(self, text: str, d: Decision, match: MatchResult | None) -> Turn:
        if d.kind == ACT:
            self.pending = None
            return Turn(text, d.say, d, match, executed=d.target)
        if d.kind == NOT_FOUND:
            self.pending = None
            return Turn(text, d.say, d, match)
        # a question
        self.questions += 1
        if self.questions > self.max_questions:
            self.pending = None
            return Turn(text, "Sorry, I'm not sure what you mean. Let's start again: please repeat the command.",
                        d, match, gave_up=True)
        self.pending = d
        return Turn(text, d.say, d, match)

    # --------------------------------------------------------------- answer
    def _answer(self, text: str) -> Turn:
        d = self.pending
        scene = self.scene
        assert d is not None and scene is not None

        if d.kind == CONFIRM:
            attrs = find_attrs(text)
            describes = bool(attrs["colours"] or attrs["shapes"] or attrs["spatial"])
            if is_yes(text) and not is_no(text):
                o = scene.get(d.target)
                return self._apply(text, Decision(ACT, target=d.target, say=f"Picking the {o.colour} {o.shape}."), None)
            if describes:
                # "no, the green one" -> treat the answer as a corrected command
                match = self.matcher.match(scene, text, history=self.history[:-1])
                if d.target in match.candidates and len(match.candidates) > 1:
                    match.candidates.remove(d.target)
                return self._apply(text, self.strategy.decide(match, scene), match)
            if is_no(text):
                others = [i for i in scene.ids() if i != d.target]
                q = Decision(REFINE, options=others, say="OK. Which object do you mean?")
                return self._apply(text, q, None)
            return self._apply(text, Decision(CONFIRM, target=d.target, options=d.options,
                                              say=f"Sorry, I didn't catch that. {d.say}"), None)

        if d.kind == ASK:
            n = find_number(text)
            if n is not None and 1 <= n <= len(d.options):
                oid = d.options[n - 1]
                o = scene.get(oid)
                return self._apply(text, Decision(ACT, target=oid, say=f"Picking the {o.colour} {o.shape}."), None)
            match = self.matcher.match(scene, text, restrict=d.options, history=self.history[:-1])
            c = match.candidates
            if len(c) == 1:
                o = scene.get(c[0])
                return self._apply(text, Decision(ACT, target=c[0], say=f"Picking the {o.colour} {o.shape}."), match)
            if len(c) > 1 and set(c) != set(d.options):
                c = question_order(scene, c)
                return self._apply(text, Decision(ASK, options=c, say=_ask_text(scene, c)), match)
            return self._apply(text, Decision(ASK, options=d.options, say=f"Sorry, which one? {_ask_text(scene, d.options)}"),
                               match)

        if d.kind == REFINE:
            combined = f"{self.command} {text}" if self.command else text
            match = self.matcher.match(scene, combined, history=self.history[:-1])
            if not match.candidates or (len(match.candidates) > 1 and find_attrs(text) == find_attrs("")):
                match = self.matcher.match(scene, text, history=self.history[:-1])
            return self._apply(text, self.strategy.decide(match, scene), match)

        # unknown state: start over
        self.pending = None
        return self._command(text, scene)
