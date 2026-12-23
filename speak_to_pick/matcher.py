"""Matchers: turn a command (text) + the scene into a list of candidate objects.

A matcher never picks between equally plausible objects. It returns EVERY
object that fits the command, most likely first. Deciding whether to act or
ask is the strategy's job (strategy.py), which is the variable we study.

Backends
- RuleMatcher: deterministic keyword parser. Works offline, used as a
  baseline, in tests, and as a fallback if the LLM call fails.
- OpenAICompatibleMatcher: any OpenAI-style chat endpoint (OpenAI, Ollama
  running locally, Groq, LM Studio, ...).
- AnthropicMatcher: the Anthropic Messages API.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .scene import Scene, SceneObject

# --------------------------------------------------------------- vocabulary
COLOUR_WORDS = {
    "red": ["red"],
    "blue": ["blue"],
    "green": ["green"],
    "yellow": ["yellow"],
    "orange": ["orange"],
    "purple": ["purple", "violet"],
    "black": ["black", "dark"],
    "grey": ["grey", "gray", "silver", "metal", "metallic"],
    "white": ["white"],
}
SHAPE_WORDS = {
    "square": ["square", "squares", "cube", "cubes", "box", "boxes", "block", "blocks"],
    "circle": ["circle", "circles", "ball", "balls", "disc", "discs", "disk", "disks",
               "round", "cylinder", "cylinders", "ring"],
    "triangle": ["triangle", "triangles", "pyramid", "pyramids", "triangular"],
    "star": ["star", "stars"],
    "hexagon": ["hexagon", "hexagons", "hex", "nut", "nuts", "hexagonal"],
}
SPATIAL_WORDS = {
    "left": ["left", "leftmost"],
    "right": ["right", "rightmost"],
    "middle": ["middle", "centre", "center", "central"],
    "front": ["front", "nearest", "closest", "bottom", "near me"],
    "back": ["back", "far", "farthest", "furthest", "top", "behind", "rear"],
}
# relation keyword -> kind
RELATIONS = [
    ("in between", "between"),
    ("between", "between"),
    ("to the left of", "left_of"),
    ("left of", "left_of"),
    ("to the right of", "right_of"),
    ("right of", "right_of"),
    ("next to", "near"),
    ("beside", "near"),
    ("close to", "near"),
    ("near", "near"),
    ("by the", "near"),
    ("in front of", "front_of"),
    ("behind", "behind"),
]
NUMBER_TOKENS = {
    "1": 1, "one": 1, "first": 1,
    "2": 2, "two": 2, "second": 2,
    "3": 3, "three": 3, "third": 3,
    "4": 4, "four": 4, "fourth": 4,
    "5": 5, "five": 5, "fifth": 5,
    "6": 6, "six": 6, "7": 7, "seven": 7, "8": 8, "eight": 8, "9": 9, "nine": 9,
}


@dataclass
class MatchResult:
    candidates: list[int]          # object ids, most likely first
    exact: bool                    # True if the command pins down one object cleanly
    interpretation: str = ""       # short human-readable reading of the command
    backend: str = "rule"
    latency_s: float = 0.0
    error: str = ""                # set if the backend failed and we fell back
    raw: dict = field(default_factory=dict)


# ------------------------------------------------------------------ helpers
# Words speech-to-text often writes instead of ours (English homophones and
# mishearings seen in testing, e.g. "wide circle" for "white circle" on 9 Dec).
HOMOPHONES = {"blew": "blue", "read": "red", "wide": "white", "whit": "white", "grey's": "grey",
              "gray": "grey", "squire": "square", "cube's": "cube", "stare": "star", "start": "star",
              "hexagonal": "hexagon", "greene": "green", "rad": "red"}


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = " ".join(HOMOPHONES.get(w, w) for w in text.split())
    # "all right" / "that's right" mean OK, not the position "right"
    return re.sub(r"\b(all right|alright|that s right|thats right)\b", "alright", text)


def _has(text: str, words: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


_VOCAB = {w: ("colours", c) for c, ws in COLOUR_WORDS.items() for w in ws}
_VOCAB.update({w: ("shapes", sh) for sh, ws in SHAPE_WORDS.items() for w in ws})
_FUZZY_STOP = {"the", "one", "that", "this", "pick", "take", "grab", "get", "please", "and", "with",
               "next", "left", "right", "front", "back", "top", "near", "middle", "number"}


def find_attrs(text: str) -> dict:
    """Colour, shape and spatial words mentioned in a phrase.

    Small typos and speech-to-text slips are tolerated ("trianglee", "hexagone",
    "read" stays unmatched on purpose: too short to guess safely).
    """
    import difflib

    t = normalise(text)
    colours = [c for c, ws in COLOUR_WORDS.items() if _has(t, ws)]
    shapes = [s for s, ws in SHAPE_WORDS.items() if _has(t, ws)]
    spatial = [s for s, ws in SPATIAL_WORDS.items() if _has(t, ws)]
    for tok in t.split():
        if tok in _VOCAB or tok in _FUZZY_STOP or len(tok) < 4:
            continue
        close = difflib.get_close_matches(tok, list(_VOCAB), n=1, cutoff=0.8)
        if close:
            kind, value = _VOCAB[close[0]]
            target = colours if kind == "colours" else shapes
            if value not in target:
                target.append(value)
    return {"colours": colours, "shapes": shapes, "spatial": spatial}


FILLER_WORDS = {
    "a", "an", "the", "pick", "picks", "take", "grab", "get", "give", "hand", "bring", "move", "put", "up", "me",
    "please", "can", "could", "would", "you", "i", "want", "need", "like", "now", "just", "ok", "okay", "robot",
    "one", "ones", "thing", "things", "object", "objects", "part", "parts", "piece", "pieces", "shape", "shapes",
    "item", "that", "this", "these", "those", "it", "is", "are", "which", "there", "here", "on", "at", "in",
    "of", "to", "from", "and", "side", "two", "both", "other", "number", "option", "with", "for", "by",
    "yes", "no", "not", "very", "most", "lying", "sitting", "placed", "table", "sheet", "alright",
    "corner", "corners", "side", "edge", "area", "spot", "place", "position", "far",
}
_RELATION_WORDS = {w for phrase, _k in RELATIONS for w in phrase.split()}


def unknown_words(text: str) -> list[str]:
    """Content words the rule matcher can't use (e.g. 'grass', 'cornered', 'blew').

    If there are none, the rules understood the whole command and no LLM is needed.
    """
    import difflib

    known = set(_VOCAB) | {w for ws in SPATIAL_WORDS.values() for p in ws for w in p.split()}
    known |= FILLER_WORDS | _RELATION_WORDS | set(NUMBER_TOKENS)
    out = []
    for tok in normalise(text).split():
        if tok in known:
            continue
        if len(tok) >= 4 and difflib.get_close_matches(tok, list(_VOCAB), n=1, cutoff=0.8):
            continue  # a typo the rules already correct
        out.append(tok)
    return out


def find_number(text: str) -> int | None:
    """A number the operator says to pick an option: '2', 'number two', 'the second one'.

    'one' only counts as a number on its own or after 'number'/'option', because
    'the right one' or 'the red one' do not mean option 1.
    """
    toks = normalise(text).split()
    for i, tok in enumerate(toks):
        if tok not in NUMBER_TOKENS:
            continue
        if tok == "one" and not (len(toks) == 1 or (i > 0 and toks[i - 1] in ("number", "option", "nr", "no"))):
            continue
        return NUMBER_TOKENS[tok]
    return None


def split_relation(text: str) -> tuple[str, str | None, str | None]:
    """Split 'the cube next to the blue star' into target, relation, reference."""
    t = normalise(text)
    for phrase, kind in RELATIONS:
        m = re.search(rf"\b{re.escape(phrase)}\b", t)
        if m:
            target = t[: m.start()].strip()
            reference = t[m.end():].strip()
            if reference:
                return target, kind, reference
    return t, None, None


# colours people use for the same part (a grey part is often called black, orange is often called red)
COLOUR_COMPATIBLE = {"black": {"grey"}, "grey": {"black"}, "red": {"orange"}, "orange": {"red"}}


def filter_attrs(objs: list[SceneObject], attrs: dict) -> list[SceneObject]:
    out = objs
    if attrs["shapes"]:
        out = [o for o in out if o.shape in attrs["shapes"]]
    if attrs["colours"]:
        wanted = set(attrs["colours"])
        exact = [o for o in out if o.colour in wanted]
        if exact:
            out = exact
        else:
            loose = wanted | set().union(*(COLOUR_COMPATIBLE.get(c, set()) for c in wanted))
            out = [o for o in out if o.colour in loose]
    return out


def apply_spatial(objs: list[SceneObject], words: list[str], scene: Scene,
                  tol: float = 0.06) -> list[SceneObject]:
    """Keep the objects that best fit left/right/middle/front/back, relative to each other.

    Objects closer together than `tol` (fraction of image size) count as tied,
    which keeps genuine ambiguity instead of hiding it.
    """
    if not objs or not words:
        return objs
    out = objs
    tx, ty = tol * scene.width, tol * scene.height
    for w in words:
        if len(out) <= 1:
            break
        if w == "left":
            m = min(o.cx for o in out)
            out = [o for o in out if o.cx - m <= tx]
        elif w == "right":
            m = max(o.cx for o in out)
            out = [o for o in out if m - o.cx <= tx]
        elif w == "front":
            m = max(o.cy for o in out)
            out = [o for o in out if m - o.cy <= ty]
        elif w == "back":
            m = min(o.cy for o in out)
            out = [o for o in out if o.cy - m <= ty]
        elif w == "middle":
            if len(out) >= 3:
                xs = sorted(o.cx for o in out)
                med = xs[len(xs) // 2]
                out = [o for o in out if abs(o.cx - med) <= tx]
    return out


def _dist(a: SceneObject, b: SceneObject) -> float:
    return ((a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2) ** 0.5


def apply_relation(objs: list[SceneObject], kind: str, refs: list[SceneObject],
                   ratio: float = 1.25) -> list[SceneObject]:
    """Keep objects in the given relation to any reference object."""
    if not refs:
        return objs
    ref_ids = {r.id for r in refs}
    cands = [o for o in objs if o.id not in ref_ids]
    scored = []
    for o in cands:
        best = None
        for r in refs:
            ok = (
                kind == "near"
                or (kind == "left_of" and o.cx < r.cx)
                or (kind == "right_of" and o.cx > r.cx)
                or (kind == "front_of" and o.cy > r.cy)
                or (kind == "behind" and o.cy < r.cy)
            )
            if ok:
                d = _dist(o, r)
                best = d if best is None else min(best, d)
        if best is not None:
            scored.append((best, o))
    if not scored:
        return []
    dmin = min(d for d, _ in scored)
    return [o for d, o in sorted(scored, key=lambda s: s[0]) if d <= dmin * ratio]


def apply_between(objs: list[SceneObject], ref_groups: list[list[SceneObject]],
                  ratio: float = 1.25) -> list[SceneObject]:
    """Objects lying between two reference objects (closest to the midpoint of a pair)."""
    import itertools

    if len(ref_groups) == 2:
        pairs = [(a, b) for a in ref_groups[0] for b in ref_groups[1] if a.id != b.id]
    else:
        pairs = list(itertools.combinations(ref_groups[0], 2))
    if not pairs:
        return []
    ref_ids = {r.id for g in ref_groups for r in g}
    scored = []
    for o in objs:
        if o.id in ref_ids:
            continue
        best = None
        for a, b in pairs:
            dx, dy = b.cx - a.cx, b.cy - a.cy
            seg2 = dx * dx + dy * dy or 1.0
            t = ((o.cx - a.cx) * dx + (o.cy - a.cy) * dy) / seg2
            if not 0.15 < t < 0.85:  # must lie between them, not beyond either end
                continue
            mx, my = (a.cx + b.cx) / 2, (a.cy + b.cy) / 2
            d = ((o.cx - mx) ** 2 + (o.cy - my) ** 2) ** 0.5
            best = d if best is None else min(best, d)
        if best is not None:
            scored.append((best, o))
    if not scored:
        return []
    dmin = min(d for d, _ in scored) or 1.0
    return [o for d, o in sorted(scored, key=lambda s: s[0]) if d <= dmin * ratio]


def order_candidates(objs: list[SceneObject]) -> list[int]:
    """Most likely first: higher detection confidence, then left to right."""
    return [o.id for o in sorted(objs, key=lambda o: (-o.conf, o.cx))]


# -------------------------------------------------------------- rule matcher
class RuleMatcher:
    name = "rule"

    def match(self, scene: Scene, command: str, restrict: list[int] | None = None,
              history: list[dict] | None = None) -> MatchResult:
        t0 = time.perf_counter()
        pool = scene.subset(restrict) if restrict else list(scene.objects)

        # "number 2" while answering a numbered question
        if restrict:
            n = find_number(command)
            if n is not None and 1 <= n <= len(restrict):
                oid = restrict[n - 1]
                return MatchResult([oid], True, f"option {n}", self.name,
                                   time.perf_counter() - t0)

        target_txt, rel, ref_txt = split_relation(command)
        attrs = find_attrs(target_txt)
        result = filter_attrs(pool, attrs)
        reading = []
        if attrs["colours"] or attrs["shapes"]:
            reading.append(" ".join(attrs["colours"] + attrs["shapes"]))

        if rel == "between" and ref_txt:
            parts = [p for p in re.split(r"\band\b", ref_txt) if p.strip()]
            groups = []
            for part in parts[:2]:
                ra = find_attrs(part)
                groups.append(apply_spatial(filter_attrs(list(scene.objects), ra), ra["spatial"], scene))
            if groups and all(groups):
                result = apply_between(result, groups)
                reading.append("between " + " and ".join(p.strip() for p in parts[:2]))
        elif rel and ref_txt:
            ref_attrs = find_attrs(ref_txt)
            refs = filter_attrs(list(scene.objects), ref_attrs)
            refs = apply_spatial(refs, ref_attrs["spatial"], scene)
            if refs:
                result = apply_relation(result, rel, refs)
                reading.append(f"{rel.replace('_', ' ')} {' '.join(ref_attrs['colours'] + ref_attrs['shapes'])}")

        result = apply_spatial(result, attrs["spatial"], scene)
        if attrs["spatial"]:
            reading.append(" ".join(attrs["spatial"]))

        understood = bool(attrs["colours"] or attrs["shapes"] or attrs["spatial"] or rel)
        if not understood:
            # Nothing recognised, e.g. "that one": everything is a candidate.
            result = pool
        exact = understood and len(result) == 1
        return MatchResult(
            candidates=order_candidates(result),
            exact=exact,
            interpretation=", ".join(reading) if reading else "(nothing recognised)",
            backend=self.name,
            latency_s=time.perf_counter() - t0,
        )


# --------------------------------------------------------------- LLM matchers
SYSTEM_PROMPT = """You help a collaborative robot understand which object an operator means.
You get a list of objects on a table (id, colour, shape, zone, normalised x and y,
where x grows to the right and y grows towards the operator, so larger y is "front")
and the operator's command, which may come from noisy speech-to-text.

Return ONLY a JSON object:
{"candidates": [ids], "exact": true|false, "interpretation": "short reading"}

Rules:
- "candidates": EVERY object that plausibly fits the command, most likely first.
  Do NOT choose between objects that fit equally well. If two red squares both fit
  "the red square", list both.
- "exact": true only if exactly one object fits and the command clearly describes it.
  Set false if you had to guess, stretch a word, or the command is vague.
- If nothing fits, return an empty list.
- Treat cube/box/block as square, ball/disc/cylinder as circle, pyramid as triangle,
  nut as hexagon. Allow for speech-to-text errors (e.g. "read" for "red").
- If "restrict_to" is given, only choose among those ids; the operator is answering
  a clarification question, and numbers like "two" or "number 2" refer to the
  position in that list (1-based)."""


def build_user_prompt(scene: Scene, command: str, restrict: list[int] | None,
                      history: list[dict] | None) -> str:
    payload = {"objects": scene.describe(), "command": command}
    if restrict:
        payload["restrict_to"] = restrict
    if history:
        payload["dialogue_so_far"] = history[-6:]
    return json.dumps(payload)


def parse_llm_json(text: str, scene: Scene, restrict: list[int] | None) -> tuple[list[int], bool, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:200]}")
    data = json.loads(m.group(0))
    valid = set(restrict) if restrict else set(scene.ids())
    cands = []
    for c in data.get("candidates", []):
        try:
            c = int(c)
        except (TypeError, ValueError):
            continue
        if c in valid and c not in cands:
            cands.append(c)
    exact = bool(data.get("exact", False)) and len(cands) == 1
    return cands, exact, str(data.get("interpretation", ""))


def _post_json(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


class _LLMBase:
    name = "llm"

    def __init__(self, model: str, timeout: float = 20.0, fallback: RuleMatcher | None = None):
        self.model = model
        self.timeout = timeout
        self.fallback = fallback or RuleMatcher()

    def _complete(self, system: str, user: str) -> str:  # pragma: no cover - network
        raise NotImplementedError

    def match(self, scene: Scene, command: str, restrict: list[int] | None = None,
              history: list[dict] | None = None) -> MatchResult:
        t0 = time.perf_counter()
        try:
            text = self._complete(SYSTEM_PROMPT, build_user_prompt(scene, command, restrict, history))
            cands, exact, interp = parse_llm_json(text, scene, restrict)
            return MatchResult(cands, exact, interp, self.name, time.perf_counter() - t0,
                               raw={"reply": text})
        except Exception as e:  # network error, bad JSON, timeout ...
            res = self.fallback.match(scene, command, restrict, history)
            res.error = f"{type(e).__name__}: {e}"
            res.backend = f"{self.name}->rule"
            res.latency_s = time.perf_counter() - t0
            return res


class OpenAICompatibleMatcher(_LLMBase):
    """OpenAI-style /chat/completions. Works for OpenAI, Ollama, LM Studio, Groq."""

    name = "openai"

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", json_mode: bool = False, **kw):
        super().__init__(model, **kw)
        self.json_mode = json_mode  # ask the server for a JSON-only reply (Ollama, OpenAI)
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""

    def _complete(self, system: str, user: str) -> str:  # pragma: no cover - network
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        data = _post_json(f"{self.base_url}/chat/completions", body, headers, self.timeout)
        return data["choices"][0]["message"]["content"]


class AnthropicMatcher(_LLMBase):
    name = "anthropic"

    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY", **kw):
        super().__init__(model, **kw)
        self.api_key = os.environ.get(api_key_env, "")

    def _complete(self, system: str, user: str) -> str:  # pragma: no cover - network
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        body = {
            "model": self.model,
            "max_tokens": 300,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        data = _post_json("https://api.anthropic.com/v1/messages", body, headers, self.timeout)
        return "".join(b.get("text", "") for b in data.get("content", []))


REWRITE_PROMPT = """You turn an operator's command for a robot into a short, plain command.
Use ONLY these words:
- colours: red, orange, blue, green, black, grey, white, yellow, purple
- shapes: square, circle, triangle, star, hexagon
- positions: left, right, middle, front, back
- relations: "next to <object>", "left of <object>", "right of <object>", "between <object> and <object>"

Rules:
- Keep the meaning. Translate descriptions: "colour of grass" -> green, "three-cornered" -> triangle,
  "six-sided" -> hexagon, "round" or "ball" -> circle, "dark" -> black. Fix speech-to-text errors
  ("blew" -> blue, "read" -> red).
- Never add a colour, shape or position the operator did not say or clearly mean.
  If they only said a shape, keep only the shape.
- "corner", "side", "edge", "top", "bottom" describe WHERE something is, never a shape:
  "top right corner" -> "back right", "bottom left" -> "front left".
- Do NOT decide which object they mean. Just rewrite the words.
- Reply with JSON only: {"command": "<plain command>"}

Examples:
"the star that is the colour of grass" -> {"command": "green star"}
"the three-cornered one" -> {"command": "triangle"}
"pick up the blew star" -> {"command": "blue star"}
"the shape in between the two hexagons" -> {"command": "between hexagon and hexagon"}
"the dark one beside the white round thing" -> {"command": "black next to white circle"}
"grab the star" -> {"command": "star"}
"the one in the top right corner" -> {"command": "back right"}"""


class HybridMatcher:
    """Rules first; the LLM only rewrites wording the rules don't understand.

    1. The rule matcher reads the command. If every content word is known, its
       answer is used (instant, and it never hides ambiguity).
    2. Otherwise the LLM rewrites the command into plain words the rules know
       ("the star the colour of grass" -> "green star"), and the rules ground
       that rewrite in the scene. The LLM never sees object ids, so it cannot
       mix them up, invent objects, or pick one of two equal candidates.
    3. If the LLM fails or its rewrite matches nothing, the plain rule answer is kept.
    """

    name = "hybrid"

    def __init__(self, llm, rules: RuleMatcher | None = None):
        self.llm = llm            # an _LLMBase (OpenAICompatibleMatcher / AnthropicMatcher)
        self.rules = rules or RuleMatcher()

    def rewrite(self, command: str) -> str:
        text = self.llm._complete(REWRITE_PROMPT, json.dumps({"command": command}))
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"no JSON in reply: {text[:120]}")
        return str(json.loads(m.group(0)).get("command", "")).strip()

    def match(self, scene: Scene, command: str, restrict: list[int] | None = None,
              history: list[dict] | None = None) -> MatchResult:
        t0 = time.perf_counter()
        base = self.rules.match(scene, command, restrict, history)
        unknown = unknown_words(command)
        if not unknown:
            base.backend = "hybrid:rule"
            return base
        try:
            plain = self.rewrite(command)
        except Exception as e:  # network error, timeout, bad JSON
            base.backend = "hybrid:rule"
            base.error = f"{type(e).__name__}: {e}"
            base.latency_s = time.perf_counter() - t0
            return base
        res = self.rules.match(scene, plain, restrict, history) if plain else base
        if plain and not res.candidates and base.candidates:
            res = base  # the rewrite lost something; keep what the rules found
        elif base.candidates and set(res.candidates) - set(base.candidates):
            # The LLM may only NARROW DOWN what the rules already understood, never
            # contradict it ("top right corner" must not become "triangle").
            keep = [c for c in res.candidates if c in base.candidates]
            if keep:
                res.candidates = keep
                res.exact = res.exact and len(keep) == 1
            else:
                res = base
                res.error = f"LLM rewrite '{plain}' contradicted the rules; ignored"
        res.backend = "hybrid:llm"
        res.interpretation = f"heard as '{plain}'" + (f": {res.interpretation}" if res.interpretation else "")
        res.raw = {"rewrite": plain, "unknown": unknown}
        res.latency_s = time.perf_counter() - t0
        return res


class WizardMatcher:
    """Wizard of Oz: the experimenter types which object(s) match.

    Used for the low-fidelity iteration, before the LLM is trusted.
    """

    name = "wizard"
    # When the app's terminal reader is running, it hands the wizard's line over
    # through this queue instead of treating it as an operator command.
    waiting = False
    answers = None  # queue.Queue, set by the app

    def match(self, scene: Scene, command: str, restrict: list[int] | None = None,
              history: list[dict] | None = None) -> MatchResult:
        print("\n[WIZARD] Objects:", ", ".join(f"{o.id}={o.label()}" for o in scene.objects))
        if restrict:
            print("[WIZARD] Answer to a question; options in order:", restrict)
        print(f"[WIZARD] Operator said: {command!r}")
        prompt = "[WIZARD] Matching ids, most likely first (e.g. '3 5', empty = none, add ! for exact): "
        if WizardMatcher.answers is not None:
            print(prompt, end="", flush=True)
            WizardMatcher.waiting = True
            try:
                raw = WizardMatcher.answers.get()
            finally:
                WizardMatcher.waiting = False
        else:
            raw = input(prompt)
        exact = raw.strip().endswith("!")
        ids = [int(x) for x in re.findall(r"\d+", raw)]
        valid = set(restrict) if restrict else set(scene.ids())
        ids = [i for i in ids if i in valid]
        return MatchResult(ids, exact and len(ids) == 1, "wizard", self.name)


def make_matcher(cfg: dict):
    backend = (cfg or {}).get("backend", "rule").lower()
    timeout = float(cfg.get("timeout_s", 20))
    if backend == "rule":
        return RuleMatcher()
    if backend == "wizard":
        return WizardMatcher()
    if backend in ("openai", "ollama", "openai_compatible"):
        default_url = "http://localhost:11434/v1" if backend == "ollama" else "https://api.openai.com/v1"
        return OpenAICompatibleMatcher(
            model=cfg["model"],
            base_url=cfg.get("base_url", default_url),
            api_key_env=cfg.get("api_key_env", "" if backend == "ollama" else "OPENAI_API_KEY"),
            timeout=timeout,
            json_mode=bool(cfg.get("json_mode", backend == "ollama")),
        )
    if backend == "anthropic":
        return AnthropicMatcher(model=cfg["model"], api_key_env=cfg.get("api_key_env", "ANTHROPIC_API_KEY"),
                                timeout=timeout)
    if backend == "hybrid":
        llm_cfg = dict(cfg)
        llm_cfg["backend"] = cfg.get("llm", "ollama")
        return HybridMatcher(make_matcher(llm_cfg))
    raise ValueError(f"unknown matcher backend: {backend}")
