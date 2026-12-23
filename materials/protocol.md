# Study protocol and experimenter script

About 40 minutes per participant. One experimenter can run it alone.

## Before the participant arrives
- [ ] Cobot at home position, E-stop within reach, speed reduced (RAPID `vSafe`).
- [ ] Camera, microphone and speaker connected; run `python -m speak_to_pick run` and test one command.
- [ ] Task cards printed (`python -m speak_to_pick cards`), sorted: practice, A, B, C.
- [ ] Consent form, questionnaire sheets (or the online form), interview guide, pen.
- [ ] Participant ID ready (P01, P02, ...). The ID sets the order of strategies automatically.

## 1. Welcome and consent (5 min)
Say: "Thanks for coming. We are testing a system where you tell a robot arm which object to pick, by voice or by typing. We are testing the system, not you. There are no wrong answers."
- Hand over the consent form; answer questions; collect the signature.
- Explain the robot: it moves slowly, it stops if you press this button, stay outside the marked area while it moves.

## 2. Practice (3 min)
Run: `python -m speak_to_pick study -p P01`
Say: "On each card, the circled object is the one you want. Tell the system to pick it, the way you would ask a colleague. You can speak (press space) or type. If the system asks you something, just answer."
- Do the 3 practice cards. Don't coach phrasing; only explain the controls.

## 3. Three blocks (3 x 8 trials, about 6 min each)
For each trial:
1. Arrange the objects exactly as on the card (operator side at the bottom).
2. Hand the participant the card, then press **N** (the timer starts).
3. Let the participant give the command and answer any questions.
4. When the robot has picked, press **C** if it picked the circled object, **X** if not.
5. Put the object back.

After each block: the program pauses. Hand out the questionnaire for that strategy (SUS, NASA-RTLX, trust, amount of questions). Enter the answers with
`python -m speak_to_pick questionnaire -p P01 -c <strategy>` (or later from paper).
Do not tell the participant the names of the strategies; call them "version 1, 2, 3".

## 4. Interview (8-10 min)
Use `interview_guide.md`. Record audio only if the participant agreed on the consent form.

## 5. Debrief (2 min)
Explain the three versions and what you are studying. Thank them.

## After the session
- [ ] Check `logs/P01_trials.csv` has 24 rows and `logs/questionnaires.csv` has 3 rows for P01.
- [ ] Note anything unusual (robot error, misheard command) in a session note.
- [ ] Store consent forms separately from the data (data only carries the participant ID).
