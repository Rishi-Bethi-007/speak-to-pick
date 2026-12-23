# Iteration 1: low-fidelity prototype (Wizard of Oz)

Goal: test how the three strategies feel, and the wording of the questions, before trusting the LLM. Takes about 2 hours with 3-5 people.

## Storyboard (draw this as 5 frames for the report)
1. An operator at a workbench, hands busy holding a fixture; a cobot next to her; parts spread on the table.
2. She says: "Pick the red cube." Two red cubes are on the table.
3. The screen highlights both cubes with 1 and 2; the robot asks: "Number 1 on the left or number 2 on the right?"
4. She says "the right one". The arm moves to the right cube.
5. The cube is in her hand; she keeps working without having put anything down.

## Setup
- The real software in **wizard mode**: in `config.yaml` set `matcher: backend: wizard`. You (the wizard) type which object ids match each command; the strategies, questions, overlay and speech work as in the final system.
- Or fully paper-based: objects on the table, you read the system's replies aloud from a script, and point at candidates with a pen.
- Participant in front of the table; wizard behind a screen or at the laptop, out of sight if possible.

## Script for the wizard
- Clear command (one object fits): type its id with `!` (e.g. `3!`).
- Ambiguous command: type all ids that fit, most likely first (e.g. `2 4`).
- Nothing fits: press Enter with no ids.
- Switch strategy between rounds with keys 1, 2, 3.

## What to observe and note
- How do people phrase commands? Do they add positions without being asked?
- How do they answer questions: numbers, "the left one", or a full description?
- Where do they hesitate or get annoyed?
- Wording that confuses them ("on the left" from whose point of view?).

## Changes that typically come out of this
- Question wording (e.g. "left" is from the operator's side; say so on the screen).
- Whether to show numbers on screen as well as saying them.
- Whether the confirm question should name the position too ("the red square on the right?").

Write down each change and why; it becomes the "iteration 1" part of your Method section.
