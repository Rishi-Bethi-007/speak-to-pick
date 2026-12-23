"""Main program: free mode, study sessions, simulation, task cards, questionnaires.

    python -m speak_to_pick run                       # free mode (try it out, demo)
    python -m speak_to_pick study -p P01              # a real study session
    python -m speak_to_pick simulate -n 12            # simulated study, for testing the analysis
    python -m speak_to_pick cards                     # printable task cards (PDF)
    python -m speak_to_pick benchmark -m rule ollama:qwen2.5:3b   # rule matcher vs LLM
    python -m speak_to_pick questionnaire -p P01 -c guess

Keys in the window: SPACE = speak, T (or Enter) = type a command (Enter sends, Esc cancels),
Esc = quit (when not typing).
Free mode: 1/2/3 = guess/confirm/adaptive, N = next table layout, R = reset, H = robot home.
Study:     N = start next trial / next block, C/X = mark pick correct/wrong (live camera), K = skip trial.
Commands can also be typed in the terminal (experimenter / headless use).
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time

import cv2
import yaml

from . import questionnaire as qn
from .dialogue import DialogueManager
from .io_audio import Speaker, make_speech_input
from .matcher import WizardMatcher, make_matcher
from .overlay import OverlayState, render
from .robot import make_robot
from .strategy import ACT, CONFIRM, make_strategy
from .study import (TrialRecorder, TrialState, SimulatedUser, load_tasks, run_simulated_trial, session_plan)
from .vision import MockCamera, make_camera_and_detector

WINDOW = "Speak-to-Pick"


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ======================================================================= UI
class UI:
    """Camera + overlay window + inputs (voice, text) + outputs (speech, robot)."""

    def __init__(self, cfg: dict, window: bool = True, save_dir: str | None = None):
        self.cfg = cfg
        self.cam, self.det = make_camera_and_detector(cfg)
        self.mock = isinstance(self.cam, MockCamera)
        self.speech = make_speech_input(cfg.get("speech", {}))
        self.speaker = Speaker(cfg.get("tts", {}).get("engine", "pyttsx3"))
        self.robot = make_robot(cfg)
        self.hover_on_confirm = cfg.get("robot", {}).get("hover_on_confirm", False)
        self.q: queue.Queue = queue.Queue()
        self.window = window
        self.save_dir = save_dir
        self.frame_no = 0
        self.listening = False
        self.last_img = None
        self.robot_status = ""
        self._last_scene = None
        self.typing = False   # the text box in the window is open
        self.typed = ""
        cam_cfg = cfg.get("camera", {})
        self.view_rotate = int(cam_cfg.get("view_rotate", 0)) if cfg.get("detector", {}).get("type") == "ina700" else 0
        self.max_width = int(cfg.get("display", {}).get("max_width", 1100))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        threading.Thread(target=self._read_stdin, daemon=True).start()

    def _read_stdin(self):
        WizardMatcher.answers = queue.Queue()
        for line in sys.stdin:
            if WizardMatcher.waiting:
                WizardMatcher.answers.put(line.strip())
            else:
                self.q.put((line.strip(), "text", 1.0))

    def start_voice(self):
        if self.speech is None:
            if not getattr(self, "_speech_warned", False):  # say it once, not on every key press
                from . import io_audio

                print(f"[speech] not available: {io_audio.SPEECH_ERROR or 'unknown reason'}")
                print("[speech] press T in the window to type commands instead")
                self._speech_warned = True
            return
        if self.listening:
            return

        from .io_audio import speech_prompt

        prompt = speech_prompt(self._last_scene)

        def work():
            self.listening = True
            try:
                text, conf = self.speech.listen(prompt)
            finally:
                self.listening = False
            print(f"[heard] {text!r} (confidence {conf})")
            if text:
                self.q.put((text, "voice", conf))

        threading.Thread(target=work, daemon=True).start()

    def run_robot(self, fn, obj, scene=None):
        def work():
            try:
                reply = fn(obj, scene)
                if isinstance(reply, str) and reply.startswith("ERR"):
                    self.robot_status = reply[4:]
            except Exception as e:  # never crash the window because of the robot
                self.robot_status = str(e)
                print(f"[robot] {e}")

        threading.Thread(target=work, daemon=True).start()

    def view(self, frame, scene):
        """Rotate (operator side at the bottom) and shrink a big frame for the window."""
        if self.view_rotate:
            from .ina700 import rotate_frame

            frame = rotate_frame(frame, self.view_rotate)
        s = min(1.0, self.max_width / frame.shape[1])
        if s < 1.0:
            frame = cv2.resize(frame, (int(frame.shape[1] * s), int(frame.shape[0] * s)),
                               interpolation=cv2.INTER_AREA)
        return frame, (scene.scaled(s) if scene is not None else None)

    def save_frame(self):
        if self.save_dir and self.last_img is not None:
            self.frame_no += 1
            cv2.imwrite(os.path.join(self.save_dir, f"frame_{self.frame_no:03d}.png"), self.last_img)

    def loop(self, ctl: "Controller") -> None:
        print(__doc__.split("Keys")[1].strip() if "Keys" in __doc__ else "")
        ctl.attach(self)
        while not ctl.finished:
            frame = self.cam.read()
            live = self.det.detect(frame)
            self._last_scene = live
            scene = ctl.display_scene(live)
            ctl.state.listening = self.listening
            ms = getattr(self.det, "last_ms", None)
            talk = "SPACE = speak | T = type" if self.speech else "T = type a command"
            ctl.state.info = (f"Detection {ms:.0f} ms | " if ms else "") + talk
            ctl.state.typing, ctl.state.typed = self.typing, self.typed
            if self.robot_status:
                ctl.state.status = f"Robot: {self.robot_status}"
                self.robot_status = ""
            vframe, vscene = self.view(frame, scene)
            self.last_img = render(vframe, vscene, ctl.state, show_target=ctl.show_target)
            key = -1
            if self.window:
                cv2.imshow(WINDOW, self.last_img)
                key = cv2.waitKey(30) & 0xFF
            else:
                time.sleep(0.03)
            if key not in (255, -1) and self.on_window_key(key, ctl):
                break
            try:
                text, modality, conf = self.q.get_nowait()
            except queue.Empty:
                continue
            if text.lower() in (":q", "quit", "exit"):
                break
            if text.startswith(":"):
                ctl.on_key(text[1:2].lower())  # ':n' etc. for headless use
                continue
            ctl.on_utterance(text, modality, conf, live)
            # render once more so the saved frame shows the result of this turn
            vframe, vscene = self.view(frame, ctl.display_scene(live))
            self.last_img = render(vframe, vscene, ctl.state, show_target=ctl.show_target)
            self.save_frame()
        self.close()

    def on_window_key(self, key: int, ctl: "Controller") -> bool:
        """Handle one key from the window. Returns True to quit.

        While the text box is open every key types (so N, C, X ... can't trigger
        study actions by accident); otherwise keys are shortcuts.
        """
        if self.typing:
            if key in (13, 10):                     # Enter: send
                text = self.typed.strip()
                self.typing, self.typed = False, ""
                if text:
                    self.q.put((text, "text", 1.0))
            elif key == 27:                         # Esc: cancel
                self.typing, self.typed = False, ""
            elif key in (8, 127):                   # Backspace
                self.typed = self.typed[:-1]
            elif 32 <= key < 127 and len(self.typed) < 80:
                self.typed += chr(key)
            return False
        if key == 27:                               # Esc quits (Q no longer does: too easy to hit by mistake)
            return True
        if key in (ord("t"), ord("T"), 13, 10):
            self.typing, self.typed = True, ""
        elif key == ord(" "):
            self.start_voice()
        else:
            ctl.on_key(chr(key).lower())
        return False

    def close(self):
        self.speaker.close()
        self.robot.close()
        self.cam.release()
        if self.window:
            cv2.destroyAllWindows()


# ============================================================== controllers
class Controller:
    finished = False
    show_target = False

    def __init__(self, cfg: dict, strategy: str):
        self.cfg = cfg
        self.matcher = make_matcher(cfg.get("matcher", {}))
        self.dm = DialogueManager(self.matcher, make_strategy(strategy), int(cfg.get("max_questions", 3)))
        self.state = OverlayState(strategy=strategy)
        self.ui: UI | None = None

    def attach(self, ui: UI):
        self.ui = ui

    def display_scene(self, live):
        return self.dm.scene if (self.dm.is_pending or self.state.chosen) and self.dm.scene else live

    def set_strategy(self, name: str):
        self.dm.strategy = make_strategy(name)
        self.dm.reset()
        self.state.strategy = name
        self.state.status = f"Strategy: {name}. Say or type a command."

    def process(self, text: str, modality: str, scene):
        turn = self.dm.handle(text, scene)
        st = self.state
        st.transcript.append(("you", text))
        st.transcript.append(("robot", turn.say))
        st.status = turn.say
        st.options, st.confirm, st.chosen = [], None, None
        d = turn.decision
        if d is not None and self.dm.is_pending:
            st.options = list(d.options) if d.kind != CONFIRM else []
            st.confirm = d.target if d.kind == CONFIRM else None
            if d.kind == CONFIRM and self.ui and self.ui.hover_on_confirm:
                self.ui.run_robot(self.ui.robot.hover, self.dm.scene.get(d.target), self.dm.scene)
        if turn.executed is not None:
            st.chosen = turn.executed
            if self.ui:
                self.ui.run_robot(self.ui.robot.pick, self.dm.scene.get(turn.executed), self.dm.scene)
        if self.ui:
            self.ui.speaker.say(turn.say)
        return turn

    def on_utterance(self, text, modality, conf, scene):
        self.process(text, modality, scene)

    def on_key(self, k: str):
        pass


class FreeController(Controller):
    """Try the system: switch strategies, cycle through table layouts."""

    def __init__(self, cfg: dict, strategy: str, layouts: list[dict]):
        super().__init__(cfg, strategy)
        self.layouts = layouts
        self.i = 0

    def attach(self, ui: UI):
        super().attach(ui)
        if ui.mock and self.layouts:
            ui.cam.set_layout(self.layouts[0]["objects"])

    def on_key(self, k: str):
        if k in "123":
            self.set_strategy({"1": "guess", "2": "confirm", "3": "adaptive"}[k])
        elif k == "n" and self.ui and hasattr(self.ui.cam, "next"):
            self.ui.cam.next()
            if hasattr(self.ui.det, "invalidate"):
                self.ui.det.invalidate()
            self.dm.reset()
            self.state.options, self.state.confirm, self.state.chosen = [], None, None
            self.state.status = "Next image. Say or type a command."
        elif k == "n" and self.ui and self.ui.mock and self.layouts:
            self.i = (self.i + 1) % len(self.layouts)
            self.ui.cam.set_layout(self.layouts[self.i]["objects"])
            self.dm.reset()
            self.state.options, self.state.confirm, self.state.chosen = [], None, None
            self.state.status = f"Layout {self.layouts[self.i]['id']}. Say or type a command."
        elif k == "r":
            self.dm.reset()
            self.state.options, self.state.confirm, self.state.chosen = [], None, None
            self.state.status = "Reset. Say or type a command."
        elif k == "h" and self.ui:
            self.ui.run_robot(lambda _o, _s: self.ui.robot.home(), None)


class StudyController(Controller):
    """A real session: practice, then three blocks, one strategy each."""

    def __init__(self, cfg: dict, pid: str, tasks: dict, practice: bool, live_judging: bool):
        self.plan = session_plan(pid)
        super().__init__(cfg, self.plan[0][1])
        self.pid = pid
        self.recorder = TrialRecorder(cfg.get("study", {}).get("log_dir", "logs"), pid)
        self.queue_: list[tuple[str, str, int, dict]] = []  # (block, condition, position, task)
        if practice:
            for t in tasks.get("practice", []):
                self.queue_.append(("practice", "adaptive", 0, t))
        for pos, (block, cond) in enumerate(self.plan, start=1):
            for t in tasks["blocks"][block]:
                self.queue_.append((block, cond, pos, t))
        self.k = -1
        self.trial: TrialState | None = None
        self.waiting = True
        self.awaiting_judgement = False
        self.live_judging = live_judging
        self.show_target = not live_judging  # mock pilot: mark the target on screen
        order = " -> ".join(c for _b, c in self.plan)
        self.state.banner = pid  # the order is printed in the terminal only: participants must not see it
        self.state.strategy = ""
        self.state.status = "Press N to start the first trial."
        print(f"[study] {pid}, order of strategies: {order}. Press N in the window (or type :n) to start.")

    def _start_next(self):
        if self.trial is not None and self.trial.selected_id is None:
            self._finish(None)  # skipped
        self.k += 1
        if self.k >= len(self.queue_):
            last_cond = self.queue_[-1][1]
            self.state.status = "Session complete. Last questionnaire, then the interview. Thank you!"
            print(f"[study] session complete -> questionnaire: "
                  f"python -m speak_to_pick questionnaire -p {self.pid} -c {last_cond}")
            self.finished = True
            return
        block, cond, pos, task = self.queue_[self.k]
        prev_block, prev_cond = (self.queue_[self.k - 1][0], self.queue_[self.k - 1][1]) if self.k > 0 else (None, None)
        if prev_block is not None and block != prev_block and not getattr(self, "_block_break_done", False):
            # pause between blocks; the next N press starts the new block
            self._block_break_done = True
            self.k -= 1
            if prev_block == "practice":
                self.state.status = "Practice done. Press N to start the first block."
            else:
                self.state.status = (f"Block {prev_block} done. Fill in the questionnaire for this strategy, "
                                     f"then press N to continue.")
                print(f"[study] block {prev_block} done -> questionnaire: "
                      f"python -m speak_to_pick questionnaire -p {self.pid} -c {prev_cond}")
            return
        self._block_break_done = False
        if self.dm.strategy.name != cond:
            self.set_strategy(cond)
        self.dm.reset()
        if hasattr(self.dm.strategy, "reseed"):  # guess: same random choice if the session is replayed
            self.dm.strategy.reseed(f"{self.pid}:{task['id']}")
        if self.ui and self.ui.mock:
            self.ui.cam.set_layout(task["objects"])
            target = self.ui.cam.index_to_id[task["target"]]
        else:
            target = None
        self.trial = TrialState(task, target, cond, block, pos)
        self.state.target_hint = target
        self.state.options, self.state.confirm, self.state.chosen = [], None, None
        self.state.transcript = []
        n_main = sum(1 for b, *_ in self.queue_ if b != "practice")
        idx = sum(1 for b, *_ in self.queue_[: self.k + 1] if b != "practice")
        label = "Practice" if block == "practice" else f"Trial {idx}/{n_main}"
        # Participants see "Version 1/2/3", never the strategy name (that would bias their ratings).
        self.state.strategy = "Practice" if block == "practice" else f"Version {pos}"
        self.state.banner = f"{self.pid} | {label} | task {task['id']}"
        self.state.status = ("Give your command for the object with the white arrow." if self.show_target
                             else "Look at the task card, then give your command.")
        self.waiting = False
        print(f"[study] {label}: task {task['id']} (strategy {cond})"
              + ("" if self.ui and self.ui.mock else " -- arrange the objects as on the card"))

    def _finish(self, correct):
        if self.trial is None:
            return
        if self.trial.block != "practice":
            self.recorder.trial(self.trial.row(self.pid, correct, "mock" if self.ui and self.ui.mock else "live"))
        self.trial = None
        self.waiting = True
        self.awaiting_judgement = False

    def on_utterance(self, text, modality, conf, scene):
        if self.trial is None or self.waiting or self.awaiting_judgement:
            print("[study] no active trial: press N first")
            return
        turn = self.process(text, modality, scene)
        self.trial.add_turn(turn, modality)
        self.recorder.turn({"participant": self.pid, "task_id": self.trial.task["id"],
                            "condition": self.trial.condition, "modality": modality, "asr_conf": conf,
                            "user": text, "system": turn.say,
                            "decision": turn.decision.kind if turn.decision else None,
                            "candidates": turn.match.candidates if turn.match else None,
                            "executed": turn.executed, "t": time.time()})
        if turn.executed is not None:
            if self.live_judging:
                self.awaiting_judgement = True
                self.state.status += "  [experimenter: C = correct, X = wrong]"
            else:
                correct = turn.executed == self.trial.target_id
                self._finish(correct)
                self.state.status += "  Press N for the next trial."

    def on_key(self, k: str):
        if k == "n" and (self.waiting or self.trial is None):
            self._start_next()
        elif k in ("c", "x") and self.awaiting_judgement:
            self._finish(k == "c")
            self.state.status = "Saved. Press N for the next trial."
        elif k == "k" and self.trial is not None:
            self._finish(None)
            self.state.status = "Trial skipped. Press N for the next trial."


# ================================================================ commands
def all_layouts(tasks: dict) -> list[dict]:
    out = list(tasks.get("practice", []))
    for b in tasks.get("blocks", {}).values():
        out.extend(b)
    return out


def cmd_run(args, cfg):
    tasks = load_tasks(cfg.get("study", {}).get("tasks", "tasks/tasks.yaml"))
    ui = UI(cfg, window=not args.no_window, save_dir=args.save_frames)
    ui.loop(FreeController(cfg, args.strategy or cfg.get("strategy", "adaptive"), all_layouts(tasks)))


def cmd_study(args, cfg):
    tasks = load_tasks(cfg.get("study", {}).get("tasks", "tasks/tasks.yaml"))
    ui = UI(cfg, window=not args.no_window, save_dir=args.save_frames)
    live = not ui.mock
    ui.loop(StudyController(cfg, args.participant, tasks, practice=not args.no_practice, live_judging=live))


def cmd_simulate(args, cfg):
    tasks = load_tasks(cfg.get("study", {}).get("tasks", "tasks/tasks.yaml"))
    log_dir = args.log_dir
    os.makedirs(log_dir, exist_ok=True)
    cam = MockCamera()
    matcher = make_matcher(cfg.get("matcher", {}))
    for n in range(1, args.participants + 1):
        pid = f"S{n:02d}"
        for f in (f"{pid}_trials.csv", f"{pid}_turns.jsonl"):
            p = os.path.join(log_dir, f)
            if os.path.exists(p):
                os.remove(p)
        rec = TrialRecorder(log_dir, pid)
        user = SimulatedUser(seed=n * 101, p_specific=args.p_specific)
        for pos, (block, cond) in enumerate(session_plan(pid), start=1):
            dm = DialogueManager(matcher, make_strategy(cond), int(cfg.get("max_questions", 3)))
            for task in tasks["blocks"][block]:
                if hasattr(dm.strategy, "reseed"):
                    dm.strategy.reseed(f"{pid}:{task['id']}")
                cam.set_layout(task["objects"])
                scene = cam.scene
                target = cam.index_to_id[task["target"]]
                st = TrialState(task, target, cond, block, pos)
                run_simulated_trial(dm, scene, target, user, st, rec, pid)
                rec.trial(st.row(pid, st.selected_id == target, "simulated"))
        print(f"[simulate] {pid} done ({' -> '.join(c for _b, c in session_plan(pid))})")
    if args.questionnaires:
        _simulate_questionnaires(log_dir, args.participants)
    print(f"[simulate] logs in {log_dir}/")


def _simulate_questionnaires(log_dir: str, n: int):
    """Plausible fake questionnaire answers, ONLY to test the analysis script."""
    import random

    path = os.path.join(log_dir, "questionnaires.csv")
    if os.path.exists(path):
        os.remove(path)
    base = {"guess": (62, 38, 4.2, 3), "confirm": (66, 45, 5.2, 6), "adaptive": (78, 30, 5.6, 4)}
    for i in range(1, n + 1):
        rng = random.Random(i)
        for cond, (sus_m, tlx_m, trust_m, q_m) in base.items():
            target = min(97, max(20, rng.gauss(sus_m, 9)))
            # build SUS answers that roughly hit the target score
            per = target / 25  # 0..4 per item
            sus = []
            for j in range(10):
                v = int(round(min(4, max(0, rng.gauss(per, 0.6)))))
                sus.append(v + 1 if j % 2 == 0 else 5 - v)
            tlx = [int(min(100, max(0, rng.gauss(tlx_m, 14)))) for _ in range(6)]
            trust = [int(min(7, max(1, round(rng.gauss(trust_m, 0.9))))) for _ in range(5)]
            trust[4] = 8 - trust[4]  # reverse item
            q = int(min(7, max(1, round(rng.gauss(q_m, 0.8)))))
            qn.save(f"S{i:02d}", cond, sus, tlx, trust, q, "", path)


def cmd_cards(args, cfg):
    from .cards import make_cards

    tasks = load_tasks(cfg.get("study", {}).get("tasks", "tasks/tasks.yaml"))
    make_cards(tasks, args.out)


def cmd_benchmark(args, cfg):
    from .benchmark import run

    specs = args.matchers or (["rule", "config"] if cfg.get("matcher", {}).get("backend", "rule") != "rule" else ["rule"])
    run(cfg, specs, args.file, args.out)


def cmd_mics(args, cfg):
    from .io_audio import choose_microphone

    choose_microphone(args.config)


def cmd_questionnaire(args, cfg):
    path = os.path.join(cfg.get("study", {}).get("log_dir", "logs"), "questionnaires.csv")
    qn.collect(args.participant, args.condition, path)


def cmd_speechbench(args, cfg):
    from . import speechbench

    speechbench.run(cfg, args.dir, args.list, args.matcher, out_dir=args.out, model_size=args.model,
                    compare_prompt=args.compare_prompt)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="speak_to_pick", description="Speak-to-Pick operator interface")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="free mode: try the system")
    p.add_argument("-s", "--strategy", choices=["guess", "confirm", "adaptive"])
    p.add_argument("--no-window", action="store_true", help="terminal only (type commands)")
    p.add_argument("--save-frames", metavar="DIR", help="save the overlay after each turn (for the report)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("study", help="run a study session")
    p.add_argument("-p", "--participant", required=True, help="e.g. P01")
    p.add_argument("--no-practice", action="store_true")
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--save-frames", metavar="DIR")
    p.set_defaults(fn=cmd_study)

    p = sub.add_parser("simulate", help="simulated participants (tests the pipeline and analysis)")
    p.add_argument("-n", "--participants", type=int, default=12)
    p.add_argument("--p-specific", type=float, default=0.3, help="chance a sim user says where the object is")
    p.add_argument("--log-dir", default="logs/simulated")
    p.add_argument("--questionnaires", action="store_true", help="also write fake questionnaire data")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("cards", help="printable task cards (PDF)")
    p.add_argument("--out", default="materials/task_cards.pdf")
    p.set_defaults(fn=cmd_cards)

    p = sub.add_parser("benchmark", help="compare matchers (rule vs LLMs) on test commands")
    p.add_argument("-m", "--matchers", nargs="+", help="e.g. rule ollama:qwen2.5:3b ollama:llama3.1:8b")
    p.add_argument("--file", default="tasks/benchmark.yaml")
    p.add_argument("--out", default="logs/benchmark")
    p.set_defaults(fn=cmd_benchmark)

    p = sub.add_parser("speechbench", help="score recorded voice commands (Whisper + matcher)")
    p.add_argument("--dir", required=True, help="folder with the audio files")
    p.add_argument("--list", help="CSV describing the recordings (default <dir>/recordings.csv)")
    p.add_argument("-m", "--matcher", default="config", help="config | rule | hybrid:ollama:qwen2.5:3b ...")
    p.add_argument("--model", help="Whisper model (default: speech.model in the config)")
    p.add_argument("--compare-prompt", action="store_true", help="also transcribe without the vocabulary prompt")
    p.add_argument("--out", default="logs/speech")
    p.set_defaults(fn=cmd_speechbench)

    p = sub.add_parser("mics", help="list, test and choose the microphone")
    p.set_defaults(fn=cmd_mics)

    p = sub.add_parser("questionnaire", help="enter a participant's questionnaire answers")
    p.add_argument("-p", "--participant", required=True)
    p.add_argument("-c", "--condition", required=True, choices=["guess", "confirm", "adaptive"])
    p.set_defaults(fn=cmd_questionnaire)

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    args.fn(args, cfg)


if __name__ == "__main__":
    main()
