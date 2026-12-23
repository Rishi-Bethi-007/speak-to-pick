# Speak-to-Pick

A voice + text + vision operator interface for a cobot. The operator says or types which object to pick; the camera sees the table; a matcher (LLM or rules) finds every object that fits; an **ambiguity strategy** decides whether to act or ask; the cobot picks.

MAI602 Human-AI Interaction project, University West. The study compares three strategies:

| Strategy | Behaviour |
| --- | --- |
| `guess` | Never asks. Acts on the most likely object, even if several fit. |
| `confirm` | Always asks. Confirms a single match ("The blue star? Say yes or no.") and asks which one when several fit. |
| `adaptive` | Asks only when needed (Horvitz's act / ask / wait): one clear match → act; one unclear match → confirm; 2–3 matches → ask which; more → ask for detail; none → say so. |

The adaptive rule uses the **number of matching objects** plus the matcher's `exact` flag, not an LLM's self-reported confidence (which is poorly calibrated).

---

## 1. Quick start (no hardware, 5 minutes)

Needs Python 3.10 or newer (3.11 is safest for the optional speech/YOLO packages on Windows).

```bash
cd speak-to-pick
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q             # 24 tests pass (26 with INA700_ROOT set)
python -m speak_to_pick run     # opens the window with a simulated table
```

Type commands in the terminal, e.g. `pick the red square`, then answer the question (`the right one`, `number 2`). In the window: **N** next table layout, **1/2/3** switch strategy, **Q** quit.

Other commands:

```bash
python -m speak_to_pick simulate -n 12 --questionnaires     # simulated study -> logs/simulated
python analysis/analyze.py --logs logs/simulated --out analysis/results_simulated
python -m speak_to_pick cards                               # printable task cards -> materials/task_cards.pdf
python -m speak_to_pick run --save-frames figures/          # saves the overlay after each turn (report figures)
```

> The simulated data only tests the pipeline. **Never report it as results.**

---

## 2. Going live, one part at a time

Edit `config.yaml`. Switch one part, test, then the next.

### 2.1 LLM matcher
- **Local, data stays on the PC (good for the ethics section):** install [Ollama](https://ollama.com), pull a model (e.g. `ollama pull llama3.1:8b`), then
  `matcher: {backend: ollama, model: llama3.1:8b}`.
- **Cloud:** `backend: openai` or `anthropic`, set `model` to a current model name from the provider's docs, and put the key in an environment variable (`set OPENAI_API_KEY=...` on Windows). Never put keys in the config file.
- If the LLM call fails or returns bad JSON, the system falls back to the rule matcher and logs the error in `matcher_errors`.
- Test it: `python -m speak_to_pick run`, then try vague and odd phrasings ("grab the read cube", "the one next to the star").

### 2.2 Voice in
```bash
pip install faster-whisper sounddevice
```
`speech: {enabled: true, model: base.en, seconds: 4}`. Press **V** or **space** in the window, speak for up to 4 seconds. `tiny.en` is faster; `small.en` is more accurate. The first run downloads the model.

### 2.3 Voice out
`pip install pyttsx3` (uses the Windows voices). `tts: {engine: none}` turns it off.

### 2.4 Camera, model and calibration: the INA700 code
Speak-to-Pick reuses the INA700 project as it is (nothing in it is changed): the Basler camera, the OBB YOLO model, the colour check, the shape check, the marker calibration, the angle teaching and the robot link.

1. Put the INA700 folder next to this one (or anywhere) and set `ina700.root` in `config.yaml`.
2. Install the INA700 requirements in the same venv (CPU torch first, then its `requirements.txt`, see the INA700 README §2).
3. **Desk test, no camera:** `camera: {type: image, path: <INA700>/data/captured_frames}` and `detector: {type: ina700}`, then `python -m speak_to_pick run`. You should see the parts boxed on the sample frame; try "pick the star".
4. **In the lab:** close Pylon Viewer, then `camera: {type: ina700}`. Set `camera.view_rotate` so the operator's side of the table is at the bottom of the window ("left/right/front" follow the window).
5. Colours come from INA700's colour check (red, blue, green, black, white). `ina700.colour_names: {red: orange}` makes the system say "orange", because the "red" parts look orange. White parts on the white sheet can be misread; avoid them in tasks.
6. Detection runs in the background (`AsyncDetector`), so a slow model never freezes the window.

### 2.5 Robot (ABB cobot) via INA700
Use the INA700 RAPID program (`rapid/MainModule.mod`) unchanged. The **PC listens** on port 5000 and the robot connects; each pick is one line `slot;x;y;z;angle` (mm in `wobjS`). The robot checks the limits and waits for the **yellow button** before every pick, then drops the part in that shape's mould pocket.

1. With the lab supervisor, in INA700: `scripts/calibrate.py --live` (marker taped, nothing on it), `verify_pos_code.py`, `CheckAll`, and the angle teaching (`teach_angle.py`). Without valid angle teaching, picks are refused.
2. Set `robot: {type: ina700, host: <this PC's IP on the robot network>, port: 5000}`.
3. Start Speak-to-Pick first (it starts listening), then start MainModule on the robot. The terminal prints `robot connected`.
4. Every pick is checked before sending (angle teach, sheet limits ±200 mm, marker moved). A refused pick shows "Robot: ..." in the window and is not sent.
5. Empty the mould pocket between trials (two parts of the same shape go to the same pocket).

Offline test of the whole link with a fake robot:
```bash
INA700_ROOT=../pi4_working.grade python -m pytest -q      # 26 tests incl. the INA700 bridge
```

---

## 3. Running the study

See `materials/protocol.md` for the full script. In short:

```bash
python -m speak_to_pick study -p P01          # practice, then 3 blocks of 8 trials
python -m speak_to_pick questionnaire -p P01 -c guess    # after each block
python analysis/analyze.py --logs logs --out analysis/results
```

- Participant IDs set the order of strategies: P01–P06 get all 6 orders, P07–P12 repeat them, so 12 participants means full counterbalancing.
- With the live camera, the experimenter presses **C** (correct) or **X** (wrong) after each pick. In mock mode correctness is automatic.
- Logs: `logs/P01_trials.csv` (one row per trial) and `logs/P01_turns.jsonl` (every utterance and reply, for the qualitative analysis).
- **Pilot first** with 1–2 people, and delete their logs before the real sessions.

### Measures
| Logged | Questionnaire |
| --- | --- |
| correct pick (all / ambiguous trials), task time, questions per trial, unneeded questions on unambiguous trials, not-found replies, how often first commands were ambiguous | SUS, NASA-RTLX, trust (5 items), amount of questions (1–7) |

The analysis runs a Friedman test per measure (Kendall's W), then Holm-corrected Wilcoxon tests, and writes `results.md` plus box plots.

---

## 4. Files

```
speak_to_pick/
  scene.py        objects, zones, relative labels (left/right/...)
  vision.py       mock camera, webcam, Basler, YOLO + HSV colour
  matcher.py      rule matcher, OpenAI-compatible / Anthropic LLM matchers, wizard of Oz
  strategy.py     guess, confirm, adaptive  <- the independent variable
  dialogue.py     command -> questions -> action state machine
  overlay.py      AR overlay on the camera image + transcript panel
  io_audio.py     Whisper speech-to-text, text-to-speech
  robot.py        dry run, and the switch to the INA700 robot link
  ina700.py       bridge to INA700: Basler, OBB model, colour, shape check, calibration, TCP link
  study.py        tasks, counterbalancing, trial logging, simulated participants
  questionnaire.py SUS / RTLX / trust items and scoring
  cards.py        printable task cards
  app.py          the program (run / study / simulate / cards / questionnaire)
tasks/tasks.yaml        practice + blocks A, B, C (4 ambiguous + 4 unambiguous each)
analysis/analyze.py     statistics and plots
materials/              protocol, consent form, questionnaires, interview guides, Wizard of Oz script
tests/test_core.py      unit tests
```

## 5. Design notes (useful for the report)
- **Scene snapshot:** when a command starts, the scene is frozen, so the numbers in a question ("number 2 on the right") stay stable even if detection flickers.
- **No object ids on screen:** only the option numbers of the current question are shown, so participants can't mix them up.
- **"Left" is from the operator's side:** set `camera.view_rotate` so the operator's side is at the bottom of the window.
- **Fallback:** if the LLM fails, the rule matcher takes over, so a trial never hangs; the error is logged.
- **Wizard of Oz:** `matcher: {backend: wizard}` lets you test strategies and question wording before trusting the LLM (iteration 1).

## 6. Known limits
- Correctness in live trials is judged by the experimenter (C/X keys), because the program doesn't know which physical object the card shows.
- The HSV colour thresholds need tuning for the lab lighting.
- The robot side is INA700's MainModule.mod: it has no "hover" move, so the arm cannot point at a candidate.
- The ambiguous tasks need two parts with the same colour and shape; borrow a second INA700 part set from the lab.
- Speech recording is push-to-talk with a fixed length (4 s by default).

Built with help from Claude (Anthropic). Declare this in the report's statement on generative AI, along with how you checked it (tests, pilot runs).
