"""Study logic: task blocks, counterbalancing, trial logging, simulated participants.

Design: within-subjects, 3 conditions (guess, confirm, adaptive). Every
participant gets all 6 orders over the first 6 participants (full
counterbalancing), then it repeats: P1..P6, P7..P12 -> 2 per order with 12.
Blocks A, B, C are always used in that order, so each block meets each
strategy equally often across participants.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import random
import time
from dataclasses import dataclass, field

import yaml

from .scene import Scene, relative_labels
from .strategy import ASK, CONFIRM, REFINE

CONDITIONS = ["guess", "confirm", "adaptive"]
ORDERS = list(itertools.permutations(CONDITIONS))  # 6 orders
BLOCKS = ["A", "B", "C"]

SYNONYMS = {"square": ["square", "cube", "block"], "circle": ["circle", "ball", "disc"],
            "triangle": ["triangle", "pyramid"], "star": ["star"], "hexagon": ["hexagon", "nut"]}


def load_tasks(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def participant_number(pid: str) -> int:
    digits = "".join(ch for ch in pid if ch.isdigit())
    return int(digits) if digits else 1


def condition_order(pid: str) -> tuple[str, str, str]:
    return ORDERS[(participant_number(pid) - 1) % len(ORDERS)]


def session_plan(pid: str) -> list[tuple[str, str]]:
    """[(block, condition), ...] for this participant."""
    return list(zip(BLOCKS, condition_order(pid)))


# ------------------------------------------------------------------ logging
TRIAL_FIELDS = [
    "participant", "condition", "position", "block", "task_id", "ambiguous", "pattern",
    "target_id", "selected_id", "correct", "time_s", "n_utterances", "n_questions",
    "n_not_found", "gave_up", "initial_candidates", "first_command", "commands",
    "input_modality", "matcher", "llm_latency_s", "matcher_errors", "mode", "timestamp",
]


class TrialRecorder:
    def __init__(self, log_dir: str, pid: str):
        os.makedirs(log_dir, exist_ok=True)
        self.trials_path = os.path.join(log_dir, f"{pid}_trials.csv")
        self.turns_path = os.path.join(log_dir, f"{pid}_turns.jsonl")
        if not os.path.exists(self.trials_path):
            with open(self.trials_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=TRIAL_FIELDS).writeheader()

    def trial(self, row: dict) -> None:
        with open(self.trials_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=TRIAL_FIELDS, extrasaction="ignore").writerow(row)

    def turn(self, record: dict) -> None:
        with open(self.turns_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


@dataclass
class TrialState:
    """Counts for the trial in progress; filled in by the runner as turns happen."""
    task: dict
    target_id: int | None
    condition: str
    block: str
    position: int
    t_start: float = field(default_factory=time.time)
    utterances: list[str] = field(default_factory=list)
    modalities: list[str] = field(default_factory=list)
    n_questions: int = 0
    n_not_found: int = 0
    gave_up: int = 0
    initial_candidates: int | None = None
    llm_latency: float = 0.0
    matcher: str = ""
    errors: list[str] = field(default_factory=list)
    selected_id: int | None = None
    sim_time: float = 0.0   # simulated seconds (simulation mode only)

    def add_turn(self, turn, modality: str) -> None:
        self.utterances.append(turn.user_text)
        self.modalities.append(modality)
        if turn.match is not None:
            if self.initial_candidates is None:
                self.initial_candidates = len(turn.match.candidates)
            self.llm_latency += turn.match.latency_s
            self.matcher = turn.match.backend
            if turn.match.error:
                self.errors.append(turn.match.error)
        if turn.decision is not None:
            if turn.decision.is_question:
                self.n_questions += 1
            if turn.decision.kind == "not_found":
                self.n_not_found += 1
        if turn.gave_up:
            self.gave_up += 1
        if turn.executed is not None:
            self.selected_id = turn.executed

    def row(self, pid: str, correct: bool | None, mode: str) -> dict:
        elapsed = self.sim_time if mode == "simulated" else time.time() - self.t_start
        return {
            "participant": pid, "condition": self.condition, "position": self.position,
            "block": self.block, "task_id": self.task["id"], "ambiguous": int(bool(self.task.get("ambiguous"))),
            "pattern": self.task.get("pattern", ""), "target_id": self.target_id, "selected_id": self.selected_id,
            "correct": "" if correct is None else int(correct), "time_s": round(elapsed, 2),
            "n_utterances": len(self.utterances), "n_questions": self.n_questions,
            "n_not_found": self.n_not_found, "gave_up": self.gave_up,
            "initial_candidates": self.initial_candidates, "first_command": self.utterances[0] if self.utterances else "",
            "commands": " | ".join(self.utterances), "input_modality": "+".join(sorted(set(self.modalities))),
            "matcher": self.matcher, "llm_latency_s": round(self.llm_latency, 3),
            "matcher_errors": " | ".join(self.errors), "mode": mode,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }


# ------------------------------------------------------- simulated participant
class SimulatedUser:
    """A scripted participant, for testing the pipeline and the analysis.

    It describes the target by colour and shape, and only sometimes adds where
    it is (people often leave that out), then answers questions correctly.
    The timing model gives rough, plausible task times.
    """

    def __init__(self, seed: int = 0, p_specific: float = 0.3, p_number: float = 0.6, p_synonym: float = 0.3):
        self.rng = random.Random(seed)
        self.p_specific = p_specific
        self.p_number = p_number
        self.p_synonym = p_synonym

    def _noun(self, shape: str) -> str:
        if self.rng.random() < self.p_synonym:
            return self.rng.choice(SYNONYMS.get(shape, [shape]))
        return shape

    def command(self, scene: Scene, target_id: int, force_specific: bool = False) -> str:
        t = scene.get(target_id)
        dups = [o for o in scene.objects if o.colour == t.colour and o.shape == t.shape]
        where = ""
        if len(dups) > 1 and (force_specific or self.rng.random() < self.p_specific):
            label = relative_labels(dups, scene)[target_id]
            where = f"{label} "
        verb = self.rng.choice(["pick the", "take the", "grab the", "the"])
        return f"{verb} {where}{t.colour} {self._noun(t.shape)}".strip()

    def answer(self, decision, scene: Scene, target_id: int) -> str:
        if decision.kind == CONFIRM:
            return self.rng.choice(["yes", "yes please", "correct"]) if decision.target == target_id else "no"
        if decision.kind == ASK:
            if target_id in decision.options:
                i = decision.options.index(target_id) + 1
                if self.rng.random() < self.p_number:
                    return self.rng.choice([f"number {i}", f"{i}", f"the {['first', 'second', 'third', 'fourth', 'fifth'][i - 1]} one"])
                label = relative_labels(scene.subset(decision.options), scene)[target_id]
                return f"the {label} one"
            return "none of those"
        if decision.kind == REFINE:
            t = scene.get(target_id)
            dups = [o for o in scene.objects if o.colour == t.colour and o.shape == t.shape]
            label = relative_labels(dups, scene)[target_id] if len(dups) > 1 else ""
            return f"the {label} {t.colour} {t.shape}".replace("  ", " ")
        return "yes"

    def speak_time(self, text: str) -> float:
        return 0.8 + 0.28 * len(text.split()) + self.rng.uniform(0, 0.6)


SYSTEM_TURN_S = 1.0     # system processing + speaking a short reply
READ_CARD_S = 2.0       # participant looks at the task card


def run_simulated_trial(dm, scene: Scene, target_id: int, user: SimulatedUser, state: TrialState,
                        recorder: TrialRecorder | None = None, pid: str = "") -> TrialState:
    """Runs one trial to completion with a simulated participant."""
    dm.reset()
    state.sim_time = READ_CARD_S
    attempts = 0
    text = user.command(scene, target_id)
    while attempts < 6:
        attempts += 1
        turn = dm.handle(text, scene)
        state.add_turn(turn, "simulated")
        state.sim_time += user.speak_time(text) + SYSTEM_TURN_S + (len(turn.say.split()) * 0.25)
        if recorder:
            recorder.turn({"participant": pid, "task_id": state.task["id"], "condition": state.condition,
                           "user": text, "system": turn.say,
                           "decision": turn.decision.kind if turn.decision else None,
                           "candidates": turn.match.candidates if turn.match else None,
                           "executed": turn.executed})
        if turn.executed is not None:
            break
        if dm.is_pending:
            text = user.answer(dm.pending, scene, target_id)
        else:
            # not found or gave up: try again, more specific this time
            text = user.command(scene, target_id, force_specific=True)
    return state
