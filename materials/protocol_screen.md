# Study protocol: screen version (one session, about 35 minutes)

One experimenter (you), one participant, your laptop. No robot. Each participant does **one** session.
Give IDs in order: P01, P02, P03 ... The ID sets the order of the three versions, and P01–P06
cover all six orders, so never skip or reuse an ID.

## Before the session (5 min)
- [ ] Quiet room. Laptop on charger. Close other programs; notifications off.
- [ ] Ollama running (`ollama ps` in a terminal, or open the Ollama app).
- [ ] In VS Code (`.venv312` active), test the microphone with one command:
      `python -m speak_to_pick --config config_screen.yaml run` → say "pick the red square" → close the window.
- [ ] Printed: consent form (`consent_form_screen.md`) and the interview guide (`interview_guide.md`), a pen.
- [ ] Your session notes sheet: ID, date, anything unusual.

## 1. Welcome and consent (3 min)
Say: *"Thanks for helping. This is a system where an operator tells a robot which part to pick, by voice.
Today it runs on the screen, no real robot. We are testing the system, not you. There are no wrong answers."*
- Give the consent form; answer questions; they sign. Keep it separate from the data.

## 2. Start the session
`python -m speak_to_pick --config config_screen.yaml study -p P01`

- **Maximise the Speak-to-Pick window** so the participant doesn't see the terminal: it prints the
  strategy names, which participants must not see.
- Sit next to them, not in front of the screen.

## 3. Practice (3 min, 3 tasks)
Say: *"Each time, the part with the white arrow is the one you want. Press N when you are ready, then
press the space bar once and say which part the robot should pick, the way you would ask
a colleague. If the system asks you something, answer it. Press N for the next task."*
- Explain only the controls: **N** = next task, **Space** = speak, **T** = type a command in the box at the
  bottom right (Enter sends, Esc cancels). Speaking or typing are both fine; let them choose.
  **Never suggest how to phrase a command.**
- Don't press Esc yourself unless the box is open: outside the box, Esc closes the program.

## 4. Three blocks (3 × 8 tasks, about 5 min each)
- The participant works through the tasks. You don't help, except with controls.
- If the program says a command wasn't counted ("press N first"), remind them: N, then speak.
- Call the blocks **"version 1, 2, 3"**. Never say guess, confirm or adaptive.
- If the participant asks "why did it pick the wrong one?", say: *"Just carry on, we'll talk about it at the end."*

**After each block** the program pauses and the terminal shows the questionnaire command, for example
`python -m speak_to_pick questionnaire -p P01 -c guess`.
1. Click the terminal, type that command, press Enter. The screen clears.
2. Hand the laptop to the participant. They answer SUS (1–5), workload (0–100), trust (1–7) and one
   question about the number of questions (1–7) by typing numbers.
3. When it says "Saved", click back on the Speak-to-Pick window and press N for the next block.

## 5. Interview (5–8 min)
Use `interview_guide.md`. Write notes on paper. **No audio recording** (the consent form promises this).
Write quotes word for word where you can, with the ID only.

## 6. Debrief (1 min)
Explain: the three versions were "always guesses", "always asks", and "asks only when unsure". Thank them.
Ask them not to tell other participants how the versions differ.

## After the session (2 min)
- [ ] Check `logs\P01_trials.csv` exists and has 24 rows.
- [ ] Check `logs\questionnaires.csv` has 3 rows for P01.
- [ ] Note anything unusual (noise, misheard commands, a crash) on the notes sheet.
- [ ] If the program crashed mid-session: note the trial number, restart with the same ID, and tell me;
      I'll merge the logs.
