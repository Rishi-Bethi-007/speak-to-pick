"""Speech benchmark: run recorded voice commands through Whisper + the matcher.

    python -m speak_to_pick speechbench --dir recordings              # 1st run: writes recordings/recordings.csv to fill in
    python -m speak_to_pick speechbench --dir recordings              # 2nd run: scores every recording
    python -m speak_to_pick speechbench --dir recordings --compare-prompt   # also without the vocabulary prompt

recordings.csv has one row per audio file (wav, mp3, m4a, ogg, flac):

    file,speaker,layout,said,expect
    s01_01.wav,S01,lab,pick the red square,0
    s01_02.wav,S01,lab,the star,3 4
    s01_03.wav,S01,lab,the yellow cube,-

- speaker: an anonymous code (S01, S02 ...), never a name
- layout:  a layout name from tasks/benchmark.yaml ("lab" or "dup")
- said:    what the person actually said (typed by you after listening)
- expect:  object indices in that layout that fit, "-" if nothing fits, empty = transcription only

For each recording it reports the transcript, the word error rate against
`said`, and what the matcher does with (a) the transcript and (b) the exact
words. If (b) is right and (a) is wrong, speech recognition caused the error;
if both are wrong, the matcher did.

Results: <out>/speech_results.csv and <out>/speech_summary.md
Recordings are personal data: keep them out of git (see .gitignore).
"""

from __future__ import annotations

import csv
import os
import re
import statistics
import time
from collections import defaultdict

import yaml

from .benchmark import parse_matcher
from .io_audio import clean_transcript, speech_prompt
from .vision import MockCamera

AUDIO_EXT = (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm")
FIELDS = ["file", "speaker", "layout", "said", "expect"]


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", (text or "").lower()).split()


def wer(ref: str, hyp: str) -> float | None:
    """Word error rate (substitutions + deletions + insertions) / words in ref."""
    r, h = words(ref), words(hyp)
    if not r:
        return None
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def outcome(expected: list[int] | None, got: list[int]) -> str:
    if expected is None:
        return ""
    if sorted(got) == sorted(expected):
        return "correct"
    if expected and set(expected) <= set(got):
        return "asks"
    if expected and not got:
        return "missed"
    return "wrong"


def parse_expect(s: str) -> list[int] | None:
    s = (s or "").strip()
    if not s:
        return None
    if s == "-":
        return []
    return [int(x) for x in re.split(r"[ ,;]+", s) if x]


def write_template(folder: str, path: str) -> int:
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(AUDIO_EXT))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for name in files:
            w.writerow({"file": name, "speaker": "", "layout": "lab", "said": "", "expect": ""})
    return len(files)


def load_list(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if (r.get("file") or "").strip()]


def run(cfg: dict, folder: str, list_path: str | None = None, matcher_spec: str = "config",
        layouts_path: str = "tasks/benchmark.yaml", out_dir: str = "logs/speech",
        model_size: str | None = None, compare_prompt: bool = False, transcriber=None) -> dict | None:
    list_path = list_path or os.path.join(folder, "recordings.csv")
    if not os.path.exists(list_path):
        n = write_template(folder, list_path)
        print(f"Wrote {list_path} with {n} audio files.\n"
              "Fill in speaker, layout, said and expect for each row, then run this command again.")
        return None

    rows_in = load_list(list_path)
    with open(layouts_path, encoding="utf-8") as f:
        layouts = yaml.safe_load(f)["layouts"]
    cam = MockCamera()
    scenes = {}
    for name, layout in layouts.items():
        cam.set_layout(layout)
        scenes[name] = (cam.scene, dict(cam.index_to_id))

    if transcriber is None:  # pragma: no cover - needs faster-whisper
        from faster_whisper import WhisperModel

        sp = cfg.get("speech", {})
        model = WhisperModel(model_size or sp.get("model", "small.en"), device=sp.get("device", "cpu"),
                             compute_type="int8")

        def transcriber(path, prompt):
            segs, _ = model.transcribe(path, language=sp.get("language", "en"), beam_size=5, vad_filter=True,
                                       initial_prompt=prompt, condition_on_previous_text=False,
                                       temperature=(0.0, 0.2, 0.4), compression_ratio_threshold=2.0)
            return clean_transcript(" ".join(s.text.strip() for s in segs).strip())

    mname, matcher = parse_matcher(matcher_spec, cfg)
    os.makedirs(out_dir, exist_ok=True)
    variants = [("prompt", True)] + ([("no_prompt", False)] if compare_prompt else [])
    results = []
    for r in rows_in:
        path = os.path.join(folder, r["file"].strip())
        layout = (r.get("layout") or "lab").strip()
        if layout not in scenes:
            print(f"  skip {r['file']}: unknown layout {layout!r}")
            continue
        if not os.path.exists(path):
            print(f"  skip {r['file']}: file not found")
            continue
        scene, idx2id = scenes[layout]
        id2idx = {v: k for k, v in idx2id.items()}
        exp = parse_expect(r.get("expect", ""))
        said = (r.get("said") or "").strip()
        out = {"file": r["file"], "speaker": (r.get("speaker") or "").strip(), "layout": layout, "said": said,
               "expect": "" if exp is None else (" ".join(map(str, exp)) or "-")}
        if said and exp is not None:
            got = [id2idx[c] for c in matcher.match(scene, said).candidates if c in id2idx]
            out["text_got"] = " ".join(map(str, sorted(got))) or "-"
            out["text_outcome"] = outcome(exp, got)
        for tag, use_prompt in variants:
            t0 = time.perf_counter()
            text = transcriber(path, speech_prompt(scene) if use_prompt else None)
            out[f"{tag}_asr_s"] = round(time.perf_counter() - t0, 2)
            out[f"{tag}_transcript"] = text
            w = wer(said, text) if said else None
            out[f"{tag}_wer"] = "" if w is None else round(w, 3)
            if exp is not None:
                got = [id2idx[c] for c in matcher.match(scene, text).candidates if c in id2idx]
                out[f"{tag}_got"] = " ".join(map(str, sorted(got))) or "-"
                out[f"{tag}_outcome"] = outcome(exp, got)
        results.append(out)
        print(f"  {out['file']:22s} said {said!r:32s} heard {out['prompt_transcript']!r:32s} "
              f"{out.get('prompt_outcome', '')}")

    if not results:
        print("No recordings scored. Check recordings.csv.")
        return None
    fields = list(dict.fromkeys(k for r in results for k in r))
    with open(os.path.join(out_dir, "speech_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)

    summary = summarise(results, variants, mname)
    with open(os.path.join(out_dir, "speech_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary["markdown"])
    print("\n" + summary["markdown"])
    print(f"Saved: {out_dir}/speech_results.csv and speech_summary.md")
    return summary


def _pct(rows, key, value="correct"):
    vals = [r[key] for r in rows if r.get(key)]
    return (100 * sum(v == value for v in vals) / len(vals), len(vals)) if vals else (None, 0)


def summarise(results: list[dict], variants, mname: str) -> dict:
    lines = ["# Speech benchmark\n",
             f"{len(results)} recordings from {len({r['speaker'] for r in results})} speakers. Matcher: {mname}.\n",
             "| Input | Recordings | Mean WER | Correct | Asks | Missed | **Wrong** | Median ASR time |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    stats = {}
    rows_def = [("Exact words (no ASR)", "text", None)] + [
        (f"Speech, {'with' if tag == 'prompt' else 'without'} vocabulary prompt", tag, tag) for tag, _ in variants]
    for label, key, tag in rows_def:
        oc = [r[f"{key}_outcome"] for r in results if r.get(f"{key}_outcome")]
        wers = [r[f"{tag}_wer"] for r in results if tag and r.get(f"{tag}_wer") != ""] if tag else []
        times = [r[f"{tag}_asr_s"] for r in results] if tag else []
        n = len(oc) if oc else (len(results) if tag else 0)
        if not n:
            continue
        cnt = {k: sum(o == k for o in oc) for k in ("correct", "asks", "missed", "wrong")}
        mean_wer = statistics.mean(wers) if wers else None
        stats[key] = {"n": n, "wer": mean_wer, **cnt}
        pc = f"{100 * cnt['correct'] / len(oc):.0f}%" if oc else "–"
        lines.append(f"| {label} | {n} | {'' if mean_wer is None else f'{100 * mean_wer:.1f}%'} | {pc} | "
                     f"{cnt['asks']} | {cnt['missed']} | **{cnt['wrong']}** | "
                     f"{f'{statistics.median(times):.1f} s' if times else '–'} |")
    by_spk = defaultdict(list)
    for r in results:
        by_spk[r["speaker"] or "?"].append(r)
    lines += ["\n## Per speaker (with prompt)\n", "| Speaker | Recordings | Mean WER | Correct |", "| --- | --- | --- | --- |"]
    for spk, rs in sorted(by_spk.items()):
        ws = [r["prompt_wer"] for r in rs if r.get("prompt_wer") != ""]
        pc, n = _pct(rs, "prompt_outcome")
        lines.append(f"| {spk} | {len(rs)} | {'' if not ws else f'{100 * statistics.mean(ws):.1f}%'} | "
                     f"{'' if pc is None else f'{pc:.0f}%'} |")
    asr_caused = sum(1 for r in results if r.get("text_outcome") == "correct" and r.get("prompt_outcome")
                     not in ("", "correct"))
    lines += ["", f"Errors caused by speech recognition (exact words right, transcript not): {asr_caused}",
              "WER: word error rate of the transcript against what was said (lower is better).",
              "Asks: the right object is among several, so the system would ask (safe). "
              "Wrong: it would pick or offer only objects the speaker did not mean (unsafe)."]
    return {"markdown": "\n".join(lines) + "\n", "stats": stats, "asr_caused": asr_caused}
