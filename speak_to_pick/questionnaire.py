"""Post-condition questionnaires and their scoring.

- SUS: System Usability Scale (Brooke 1996), free to use. 10 items, 1-5.
- NASA-RTLX: the six NASA-TLX subscales, 0-100, unweighted mean ("raw TLX").
- Trust: 5 short items written for this study (1-7), inspired by Jian et al. (2000)
  and Koerber (2019). For the report, you can swap in a validated trust scale
  from those papers; keep the scoring function in step.
- Questions: one item on how many questions the system asked (1-7, 4 = about right).
"""

from __future__ import annotations

import csv
import os
from datetime import datetime

SUS_ITEMS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]

TLX_ITEMS = [
    ("mental", "Mental demand: how mentally demanding was the task? (0 very low - 100 very high)"),
    ("physical", "Physical demand: how physically demanding was the task? (0 very low - 100 very high)"),
    ("temporal", "Temporal demand: how hurried or rushed was the pace? (0 very low - 100 very high)"),
    ("performance", "Performance: how successful were you in doing the task? (0 perfect - 100 failure)"),
    ("effort", "Effort: how hard did you have to work? (0 very low - 100 very high)"),
    ("frustration", "Frustration: how insecure, irritated or stressed were you? (0 very low - 100 very high)"),
]

TRUST_ITEMS = [
    ("rely", "I could rely on the system to pick the object I meant.", False),
    ("understood", "I felt confident that the system understood my commands.", False),
    ("predictable", "The system behaved in a way I could predict.", False),
    ("workplace", "I would trust this system to work next to me in a real workplace.", False),
    ("watch", "I had to watch the system closely to catch its mistakes.", True),  # reverse-scored
]

QUESTIONS_ITEM = "The number of questions the system asked was (1 far too few, 4 about right, 7 far too many)."


def sus_score(answers: list[int]) -> float:
    """Standard SUS scoring: 0-100."""
    if len(answers) != 10:
        raise ValueError("SUS needs 10 answers")
    total = 0
    for i, a in enumerate(answers):
        total += (a - 1) if i % 2 == 0 else (5 - a)
    return total * 2.5


def rtlx_score(values: list[float]) -> float:
    return sum(values) / len(values)


def trust_score(answers: list[int]) -> float:
    """Mean of the trust items on 1-7, reverse items flipped."""
    vals = [(8 - a) if rev else a for a, (_k, _t, rev) in zip(answers, TRUST_ITEMS)]
    return sum(vals) / len(vals)


def header() -> list[str]:
    cols = ["timestamp", "participant", "condition"]
    cols += [f"sus_{i + 1}" for i in range(10)]
    cols += [f"tlx_{k}" for k, _ in TLX_ITEMS]
    cols += [f"trust_{k}" for k, _t, _r in TRUST_ITEMS]
    cols += ["questions_amount", "comment", "sus", "rtlx", "trust"]
    return cols


def _ask_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        raw = input(f"  {prompt}\n  [{lo}-{hi}] > ").strip()
        try:
            v = int(raw)
            if lo <= v <= hi:
                return v
        except ValueError:
            pass
        print(f"  Please enter a whole number from {lo} to {hi}.")


def collect(participant: str, condition: str, path: str) -> dict:  # pragma: no cover - interactive
    # Clear the terminal so the participant can fill this in without seeing the strategy name
    # in the command line above.
    print("\033[2J\033[3J\033[H", end="")
    print(f"=== Questionnaire: participant {participant}, about the version you just used ===")
    print("Type a number and press Enter for each statement.\n")
    print("SUS (1 strongly disagree - 5 strongly agree)")
    sus = [_ask_int(f"{i + 1}. {t}", 1, 5) for i, t in enumerate(SUS_ITEMS)]
    print("NASA-RTLX (0-100)")
    tlx = [_ask_int(t, 0, 100) for _k, t in TLX_ITEMS]
    print("Trust (1 strongly disagree - 7 strongly agree)")
    trust = [_ask_int(t, 1, 7) for _k, t, _r in TRUST_ITEMS]
    q = _ask_int(QUESTIONS_ITEM, 1, 7)
    comment = input("  Any comment (optional) > ").strip()
    row = save(participant, condition, sus, tlx, trust, q, comment, path)
    print(f"Saved. SUS {row['sus']:.1f}, RTLX {row['rtlx']:.1f}, trust {row['trust']:.2f}")
    return row


def save(participant, condition, sus, tlx, trust, q, comment, path) -> dict:
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "participant": participant,
           "condition": condition}
    row.update({f"sus_{i + 1}": v for i, v in enumerate(sus)})
    row.update({f"tlx_{k}": v for (k, _), v in zip(TLX_ITEMS, tlx)})
    row.update({f"trust_{k}": v for (k, _t, _r), v in zip(TRUST_ITEMS, trust)})
    row.update({"questions_amount": q, "comment": comment, "sus": sus_score(sus), "rtlx": rtlx_score(tlx),
                "trust": trust_score(trust)})
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header())
        if new:
            w.writeheader()
        w.writerow(row)
    return row
