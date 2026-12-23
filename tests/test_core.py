"""Unit tests: python -m pytest -q"""

import os

import pytest

from speak_to_pick.dialogue import DialogueManager, is_no, is_yes
from speak_to_pick.matcher import RuleMatcher, find_number, parse_llm_json
from speak_to_pick.questionnaire import rtlx_score, sus_score, trust_score
from speak_to_pick.robot import PixelToRobot
from speak_to_pick.scene import Scene, SceneObject, relative_labels
from speak_to_pick.strategy import ACT, ASK, CONFIRM, NOT_FOUND, REFINE, make_strategy
from speak_to_pick.study import ORDERS, condition_order, load_tasks
from speak_to_pick.vision import MockCamera, classify_colour

ROOT = os.path.dirname(os.path.dirname(__file__))


def scene_two_red():
    return Scene([
        SceneObject(1, "circle", "green", 140, 150),
        SceneObject(2, "square", "red", 290, 300),
        SceneObject(3, "star", "blue", 480, 470),
        SceneObject(4, "square", "red", 620, 270),
        SceneObject(5, "triangle", "yellow", 815, 150),
    ])


# ----------------------------------------------------------------- matcher
def test_rule_matcher_ambiguous_and_exact():
    m, s = RuleMatcher(), scene_two_red()
    r = m.match(s, "pick the red square")
    assert sorted(r.candidates) == [2, 4] and not r.exact
    r = m.match(s, "the right red cube")
    assert r.candidates == [4] and r.exact
    r = m.match(s, "grab the green ball")
    assert r.candidates == [1] and r.exact


def test_rule_matcher_not_found_and_vague():
    m, s = RuleMatcher(), scene_two_red()
    assert m.match(s, "the purple hexagon").candidates == []
    r = m.match(s, "that one")
    assert len(r.candidates) == 5 and not r.exact


def test_relation():
    m, s = RuleMatcher(), scene_two_red()
    r = m.match(s, "the red square next to the blue star")
    assert r.candidates[0] == 2


def test_numbers():
    assert find_number("number 2") == 2
    assert find_number("the second one") == 2
    assert find_number("the right one") is None  # 'one' is not option 1 here
    assert find_number("one") == 1


def test_parse_llm_json_filters_bad_ids():
    s = scene_two_red()
    c, exact, _ = parse_llm_json('Sure! {"candidates": [4, 99, "2"], "exact": true}', s, None)
    assert c == [4, 2] and exact is False  # exact needs a single candidate
    c, exact, _ = parse_llm_json('{"candidates": [2, 4], "exact": false}', s, [4])
    assert c == [4]


# --------------------------------------------------------------- strategies
@pytest.mark.parametrize("name,command,kind", [
    ("guess", "pick the red square", ACT),
    ("confirm", "pick the red square", ASK),
    ("adaptive", "pick the red square", ASK),
    ("guess", "the blue star", ACT),
    ("confirm", "the blue star", CONFIRM),
    ("adaptive", "the blue star", ACT),
    ("adaptive", "that one", REFINE),
    ("guess", "a purple hexagon", NOT_FOUND),
])
def test_strategy_decisions(name, command, kind):
    s = scene_two_red()
    d = make_strategy(name).decide(RuleMatcher().match(s, command), s)
    assert d.kind == kind


def test_ask_text_mentions_positions():
    s = scene_two_red()
    d = make_strategy("adaptive").decide(RuleMatcher().match(s, "red square"), s)
    assert "left" in d.say and "right" in d.say and "two red squares" in d.say


# ----------------------------------------------------------------- dialogue
def test_dialogue_ask_then_answer():
    s = scene_two_red()
    dm = DialogueManager(RuleMatcher(), make_strategy("adaptive"))
    t = dm.handle("pick the red square", s)
    assert dm.is_pending and t.executed is None
    t = dm.handle("the right one", s)
    assert t.executed == 4 and not dm.is_pending


def test_dialogue_number_answer():
    s = scene_two_red()
    dm = DialogueManager(RuleMatcher(), make_strategy("confirm"))
    dm.handle("red square", s)
    assert dm.handle("number 1", s).executed == 2


def test_dialogue_confirm_yes_no():
    s = scene_two_red()
    dm = DialogueManager(RuleMatcher(), make_strategy("confirm"))
    dm.handle("the blue star", s)
    assert dm.handle("yes", s).executed == 3
    dm.handle("the blue star", s)
    t = dm.handle("no", s)
    assert t.executed is None and dm.is_pending


def test_dialogue_gives_up_after_max_questions():
    s = scene_two_red()
    dm = DialogueManager(RuleMatcher(), make_strategy("adaptive"), max_questions=2)
    dm.handle("red square", s)
    dm.handle("hmm", s)
    t = dm.handle("err", s)
    assert t.gave_up and not dm.is_pending


def test_yes_no():
    assert is_yes("yes please") and not is_yes("no")
    assert is_no("no, the other one")


# --------------------------------------------------------------- the rest
def test_relative_labels():
    s = scene_two_red()
    labels = relative_labels(s.subset([2, 4]), s)
    assert labels == {2: "left", 4: "right"}


def test_colour_classifier_on_mock_frame():
    cam = MockCamera()
    cam.set_layout([{"shape": "square", "colour": c, "x": 0.1 + 0.2 * i, "y": 0.5}
                    for i, c in enumerate(["red", "blue", "green", "yellow"])])
    img = cam.read()
    for o in cam.scene.objects:
        x1, y1, x2, y2 = o.bbox
        assert classify_colour(img[y1:y2, x1:x2]) == o.colour


def test_homography_identity_like():
    pts = [{"px": [0, 0], "robot": [0, 0]}, {"px": [100, 0], "robot": [50, 0]},
           {"px": [100, 100], "robot": [50, 50]}, {"px": [0, 100], "robot": [0, 50]}]
    f = PixelToRobot(pts)
    x, y = f(50, 50)
    assert abs(x - 25) < 1e-3 and abs(y - 25) < 1e-3


def test_counterbalancing_and_tasks():
    assert len(set(ORDERS)) == 6
    assert len({condition_order(f"P{i:02d}") for i in range(1, 7)}) == 6
    tasks = load_tasks(os.path.join(ROOT, "tasks", "tasks.yaml"))
    for block in "ABC":
        ts = tasks["blocks"][block]
        assert len(ts) == 8 and sum(t["ambiguous"] for t in ts) == 4
        for t in ts:  # ambiguous tasks really have a duplicate of the target
            tgt = t["objects"][t["target"]]
            dups = [o for o in t["objects"] if o["shape"] == tgt["shape"] and o["colour"] == tgt["colour"]]
            assert (len(dups) > 1) == bool(t["ambiguous"]), t["id"]


def test_questionnaire_scoring():
    assert sus_score([5, 1] * 5) == 100
    assert sus_score([1, 5] * 5) == 0
    assert rtlx_score([10, 20, 30, 40, 50, 60]) == 35
    assert trust_score([7, 7, 7, 7, 1]) == 7


def test_question_numbers_run_left_to_right():
    s = Scene([SceneObject(1, "star", "blue", 100, 300, conf=0.80),
               SceneObject(2, "star", "green", 800, 320, conf=0.95)])
    d = make_strategy("adaptive").decide(RuleMatcher().match(s, "pick the star"), s)
    assert d.options == [1, 2]
    assert "number 1 on the left" in d.say and "number 2 on the right" in d.say


def test_grey_and_black_are_interchangeable_words():
    s = Scene([SceneObject(1, "triangle", "grey", 100, 300), SceneObject(2, "square", "black", 800, 300)])
    m = RuleMatcher()
    assert m.match(s, "the black triangle").candidates == [1]   # people call the grey part black
    assert m.match(s, "the grey square").candidates == [2]
    assert m.match(s, "the black square").candidates == [2]


def test_typos_in_shape_words():
    s = Scene([SceneObject(1, "triangle", "grey", 100, 300), SceneObject(2, "square", "black", 800, 300),
               SceneObject(3, "hexagon", "white", 500, 300)])
    m = RuleMatcher()
    assert m.match(s, "pick the grey trianglee").candidates == [1]
    assert m.match(s, "the white hexagone").candidates == [3]


# ------------------------------------------------------------ hybrid matcher
class FakeLLM:
    """Stands in for the LLM: returns fixed rewrites (as qwen2.5:3b produced them)."""

    def __init__(self, rewrites, fail=False):
        self.rewrites, self.fail, self.calls = rewrites, fail, 0

    def _complete(self, system, user):
        import json as _json

        self.calls += 1
        if self.fail:
            raise TimeoutError("timed out")
        cmd = _json.loads(user)["command"]
        return _json.dumps({"command": self.rewrites.get(cmd, cmd)})


def lab_scene():
    from speak_to_pick.vision import MockCamera

    cam = MockCamera()
    cam.set_layout([
        {"shape": "square", "colour": "orange", "x": 0.35, "y": 0.25}, {"shape": "circle", "colour": "white", "x": 0.51, "y": 0.25},
        {"shape": "square", "colour": "black", "x": 0.70, "y": 0.26}, {"shape": "star", "colour": "blue", "x": 0.31, "y": 0.53},
        {"shape": "star", "colour": "green", "x": 0.72, "y": 0.56}, {"shape": "hexagon", "colour": "white", "x": 0.35, "y": 0.79},
        {"shape": "triangle", "colour": "grey", "x": 0.50, "y": 0.82}, {"shape": "hexagon", "colour": "orange", "x": 0.68, "y": 0.80}])
    return cam.scene, cam.index_to_id


def test_hybrid_uses_rules_when_it_can():
    from speak_to_pick.matcher import HybridMatcher

    s, ids = lab_scene()
    llm = FakeLLM({})
    m = HybridMatcher(llm)
    assert sorted(m.match(s, "pick the star").candidates) == sorted([ids[3], ids[4]])  # ambiguity kept
    assert llm.calls == 0  # no LLM needed


def test_hybrid_llm_rewrites_unknown_words():
    from speak_to_pick.matcher import HybridMatcher

    s, ids = lab_scene()
    llm = FakeLLM({"the star that is the colour of grass": "green star", "the three-cornered one": "triangle",
                   "the blew star": "blue star", "the six-sided orange piece": "orange hexagon"})
    m = HybridMatcher(llm)
    assert m.match(s, "the star that is the colour of grass").candidates == [ids[4]]
    assert m.match(s, "the three-cornered one").candidates == [ids[6]]
    assert m.match(s, "the blew star").candidates == [ids[3]]
    assert m.match(s, "the six-sided orange piece").candidates == [ids[7]]


def test_hybrid_falls_back_to_rules_if_llm_fails():
    from speak_to_pick.matcher import HybridMatcher

    s, ids = lab_scene()
    r = HybridMatcher(FakeLLM({}, fail=True)).match(s, "the star the colour of grass")
    assert r.error and r.backend == "hybrid:rule"
    assert sorted(r.candidates) == sorted([ids[3], ids[4]])  # both stars: the system asks


def test_between_relation():
    s, ids = lab_scene()
    assert RuleMatcher().match(s, "the shape between the two hexagons").candidates == [ids[6]]
    assert RuleMatcher().match(s, "between the orange square and the black square").candidates == [ids[1]]


def test_all_right_is_not_the_position_right():
    from speak_to_pick.matcher import find_attrs

    assert find_attrs("all right, the star")["spatial"] == []
    assert find_attrs("the right star")["spatial"] == ["right"]
    assert is_yes("all right")


def test_speech_prompt_lists_the_parts():
    from speak_to_pick.io_audio import speech_prompt

    p = speech_prompt(scene_two_red())
    assert "red square" in p and "blue star" in p and "yes" in p


def test_every_module_imports():
    """Catches syntax/indentation errors in files the other tests don't load."""
    import importlib

    for m in ["app", "benchmark", "cards", "dialogue", "ina700", "io_audio", "matcher", "overlay",
              "questionnaire", "robot", "scene", "speechbench", "strategy", "study", "vision"]:
        importlib.import_module(f"speak_to_pick.{m}")


def test_cli_runs_headless(tmp_path):
    """Starts the real program (mock camera, typed commands) and checks a pick happens."""
    import subprocess
    import sys

    import yaml

    root = os.path.dirname(os.path.dirname(__file__))
    # Own config, so the test never uses your camera, microphone or robot settings.
    cfg = {"camera": {"type": "mock"}, "detector": {"type": "mock"}, "matcher": {"backend": "rule"},
           "speech": {"enabled": False}, "tts": {"engine": "none"}, "robot": {"type": "dry"},
           "study": {"tasks": "tasks/tasks.yaml", "log_dir": str(tmp_path)}}
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "speak_to_pick", "--config", str(cfg_path), "run", "--no-window"],
                         input="pick the blue circle\n:q\n", capture_output=True, text=True,
                         cwd=root, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "PICK blue circle" in out.stdout


def test_whisper_repetition_loop_is_removed():
    from speak_to_pick.io_audio import clean_transcript

    looped = "Pick the blue star, " + "pink star, " * 60
    assert clean_transcript(looped) == "Pick the blue star, pink star"
    assert clean_transcript("Number two.") == "Number two."


def test_save_input_device(tmp_path):
    from speak_to_pick.io_audio import _save_input_device

    cfg = tmp_path / "c.yaml"
    cfg.write_text("speech:\n  enabled: true\n  input_device:         # comment\n  language: en\n")
    _save_input_device(str(cfg), 3)
    import yaml as _y

    assert _y.safe_load(cfg.read_text())["speech"]["input_device"] == 3


def test_hybrid_llm_cannot_contradict_the_rules():
    from speak_to_pick.matcher import HybridMatcher

    s, ids = lab_scene()
    # a bad rewrite, like qwen turning "corner" into a triangle
    m = HybridMatcher(FakeLLM({"the one at the back right, the blew one": "triangle"}))
    r = m.match(s, "the one at the back right, the blew one")
    assert ids[6] not in r.candidates  # the triangle sits front-middle: not allowed
    # "top right corner" needs no LLM at all now
    llm = FakeLLM({})
    r = HybridMatcher(llm).match(s, "the top right corner, please")
    assert r.candidates == [ids[2]] and llm.calls == 0   # black square


def test_homophones():
    s = scene_two_red()
    m = RuleMatcher()
    assert m.match(s, "the blew star").candidates == [3]
    assert sorted(m.match(s, "pick the read square").candidates) == [2, 4]


def test_speechbench_scores_recordings(tmp_path):
    from speak_to_pick import speechbench

    d = tmp_path / "rec"
    d.mkdir()
    for n in ("a.wav", "b.wav", "c.wav"):
        (d / n).write_bytes(b"RIFF")
    assert speechbench.run({}, str(d), matcher_spec="rule") is None  # writes the template
    (d / "recordings.csv").write_text(
        "file,speaker,layout,said,expect\n"
        "a.wav,S01,lab,pick the white circle,1\n"
        "b.wav,S01,lab,the star,3 4\n"
        "c.wav,S02,lab,the white circle,1\n", encoding="utf-8")
    heard = {"a.wav": "pick the wide circle", "b.wav": "the star", "c.wav": "the red square"}
    out = tmp_path / "out"
    s = speechbench.run({}, str(d), matcher_spec="rule", out_dir=str(out),
                        transcriber=lambda p, prompt: heard[p.replace("\\", "/").split("/")[-1]])
    assert s["stats"]["text"]["correct"] == 3
    assert s["stats"]["prompt"]["wrong"] == 1          # c: heard a different object
    assert s["asr_caused"] >= 1
    assert speechbench.wer("pick the white circle", "pick the wide circle") == 0.25
    assert (out / "speech_summary.md").exists()


def test_guess_is_not_tied_to_candidate_order():
    """Guess must hit ambiguous targets about 1/k of the time in every block, not 0% in one and 75% in another."""
    import yaml

    from speak_to_pick.vision import MockCamera

    tasks = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "tasks", "tasks.yaml")))
    cam, m, g = MockCamera(), RuleMatcher(), make_strategy("guess")
    for block, ts in tasks["blocks"].items():
        hits = n = 0
        for pid in range(60):
            for t in ts:
                if not t["ambiguous"]:
                    continue
                cam.set_layout(t["objects"])
                o = t["objects"][t["target"]]
                g.reseed(f"P{pid}:{t['id']}")
                d = g.decide(m.match(cam.scene, f"the {o['colour']} {o['shape']}"), cam.scene)
                hits += d.target == cam.index_to_id[t["target"]]
                n += 1
        assert 0.25 < hits / n < 0.6, (block, hits / n)
    g.reseed("P01:A1")
    first = g.decide(m.match(cam.scene, "the circle"), cam.scene).target
    g.reseed("P01:A1")
    assert g.decide(m.match(cam.scene, "the circle"), cam.scene).target == first  # replayable


def test_filler_words_never_pick():
    import yaml

    from speak_to_pick.vision import MockCamera

    t = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "tasks", "tasks.yaml")))
    cam = MockCamera()
    cam.set_layout(t["blocks"]["B"][3]["objects"])
    for name in ("guess", "confirm", "adaptive"):
        for text in ("Okay.", "Pick the...", "um"):
            turn = DialogueManager(RuleMatcher(), make_strategy(name)).handle(text, cam.scene)
            assert turn.executed is None and turn.decision.kind == NOT_FOUND, (name, text)
        assert DialogueManager(RuleMatcher(), make_strategy(name)).handle("the left one", cam.scene).decision.kind != NOT_FOUND


def test_study_never_shows_strategy_names():
    import yaml

    from speak_to_pick.app import StudyController

    root = os.path.dirname(os.path.dirname(__file__))
    tasks = yaml.safe_load(open(os.path.join(root, "tasks", "tasks.yaml")))
    cfg = {"matcher": {"backend": "rule"}, "study": {"log_dir": "/tmp/stp_test_logs"}}
    ctl = StudyController(cfg, "P01", tasks, practice=False, live_judging=False)
    for _ in range(3 * 8 + 3):
        ctl._start_next()
        shown = " ".join([ctl.state.strategy, ctl.state.banner, ctl.state.status]).lower()
        assert not any(n in shown for n in ("guess", "confirm", "adaptive")), shown
        if ctl.finished:
            break


def test_window_text_box_types_and_sends():
    import queue as _q

    from speak_to_pick.app import UI

    ui = UI.__new__(UI)  # no camera or window needed
    ui.q, ui.typing, ui.typed = _q.Queue(), False, ""
    keys = []

    class Ctl:
        def on_key(self, k):
            keys.append(k)

    ctl = Ctl()
    assert not ui.on_window_key(ord("n"), ctl) and keys == ["n"]       # shortcut when not typing
    ui.on_window_key(ord("t"), ctl)
    assert ui.typing
    for ch in "pick the nx star":                                       # n and x type, no shortcuts
        ui.on_window_key(ord(ch), ctl)
    ui.on_window_key(8, ctl)
    ui.on_window_key(8, ctl)
    ui.on_window_key(ord("a"), ctl)
    ui.on_window_key(ord("r"), ctl)
    assert keys == ["n"] and ui.typed == "pick the nx star"[:-2] + "ar"
    ui.on_window_key(13, ctl)
    assert not ui.typing and ui.q.get_nowait() == ("pick the nx star", "text", 1.0)
    ui.on_window_key(13, ctl)
    ui.on_window_key(ord("x"), ctl)
    ui.on_window_key(27, ctl)                                           # Esc cancels typing, doesn't quit
    assert not ui.typing and ui.q.empty()
    assert not ui.on_window_key(ord("q"), ctl)                          # Q no longer quits
    assert ui.on_window_key(27, ctl)                                    # Esc quits
