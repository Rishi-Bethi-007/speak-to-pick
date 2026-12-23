"""Matcher benchmark: rule matcher vs LLMs on the same commands.

    python -m speak_to_pick benchmark                                  # rule + the matcher in config.yaml
    python -m speak_to_pick benchmark -m rule ollama:qwen2.5:3b hybrid:ollama:qwen2.5:3b

A command counts as correct only if the matcher returns EXACTLY the objects
that fit (all of them for ambiguous commands, none for not-found commands).
Results: logs/benchmark/<name>.csv per matcher and logs/benchmark/summary.md.
"""

from __future__ import annotations

import csv
import os
import statistics
import time
from collections import defaultdict

import yaml

from .matcher import AnthropicMatcher, HybridMatcher, OpenAICompatibleMatcher, RuleMatcher, make_matcher
from .vision import MockCamera


def parse_matcher(spec: str, cfg: dict):
    """'rule', 'config', 'ollama:<model>', 'openai:<model>', 'anthropic:<model>', 'hybrid:ollama:<model>'."""
    if spec == "rule":
        return "rule", RuleMatcher()
    if spec == "config":
        m = cfg.get("matcher", {})
        name = f"{m.get('backend', 'rule')}:{m.get('model', '')}".rstrip(":")
        return name, make_matcher(m)
    if spec.startswith("hybrid:"):
        _n, llm = parse_matcher(spec[len("hybrid:"):], cfg)
        return spec, HybridMatcher(llm)
    backend, _, model = spec.partition(":")
    timeout = float(cfg.get("matcher", {}).get("timeout_s", 20))
    if backend == "ollama":
        return spec, OpenAICompatibleMatcher(model, base_url="http://localhost:11434/v1", api_key_env="",
                                             timeout=timeout, json_mode=True)
    if backend == "openai":
        return spec, OpenAICompatibleMatcher(model, timeout=timeout)
    if backend == "anthropic":
        return spec, AnthropicMatcher(model, timeout=timeout)
    raise ValueError(f"unknown matcher spec {spec!r}")


def run(cfg: dict, specs: list[str], path: str = "tasks/benchmark.yaml", out_dir: str = "logs/benchmark",
        warmup: bool = True) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        bench = yaml.safe_load(f)
    os.makedirs(out_dir, exist_ok=True)
    cam = MockCamera()
    scenes = {}
    for name, layout in bench["layouts"].items():
        cam.set_layout(layout)
        scenes[name] = (cam.scene, dict(cam.index_to_id))

    summaries = []
    for spec in specs:
        name, matcher = parse_matcher(spec, cfg)
        if warmup and name != "rule":  # first LLM call loads the model; don't count it
            matcher.match(scenes["lab"][0], "the white circle")
        rows = []
        print(f"\n=== {name} ===")
        for cmd in bench["commands"]:
            scene, idx2id = scenes[cmd["layout"]]
            expected = sorted(idx2id[i] for i in cmd["expect"])
            t0 = time.perf_counter()
            res = matcher.match(scene, cmd["text"])
            dt = time.perf_counter() - t0
            got = sorted(res.candidates)
            ok = got == expected
            # What the robot would do with this answer:
            #   correct  - exactly the right objects
            #   asks     - the right object is among several, so the system asks (safe, one extra question)
            #   missed   - says "can't find it" although the object is there (safe, operator repeats)
            #   wrong    - would pick (or offer only) objects the operator did not mean
            if ok:
                outcome = "correct"
            elif expected and set(expected) <= set(got):
                outcome = "asks"
            elif expected and not got:
                outcome = "missed"
            else:
                outcome = "wrong"
            rows.append({"type": cmd["type"], "command": cmd["text"], "expected": expected, "got": got,
                         "correct": int(ok), "outcome": outcome, "exact_flag": int(res.exact), "latency_s": round(dt, 3),
                         "fallback": int(bool(res.error)), "error": res.error,
                         "interpretation": res.interpretation})
            mark = {"correct": "ok ", "asks": "?? ", "missed": "-- ", "wrong": "XX "}[outcome]
            print(f"  {mark} {cmd['type']:12s} {cmd['text']!r:45s} expected {expected} got {got}"
                  + (f"  [fallback: {res.error[:60]}]" if res.error else ""))
        safe = name.replace(":", "_").replace("/", "_")
        with open(os.path.join(out_dir, f"{safe}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        by_type = defaultdict(list)
        for r in rows:
            by_type[r["type"]].append(r["correct"])
        lat = [r["latency_s"] for r in rows]
        summaries.append({
            "matcher": name,
            "accuracy": 100 * sum(r["correct"] for r in rows) / len(rows),
            "by_type": {t: 100 * sum(v) / len(v) for t, v in by_type.items()},
            "median_latency_s": statistics.median(lat),
            "max_latency_s": max(lat),
            "fallbacks": sum(r["fallback"] for r in rows),
            "asks": sum(r["outcome"] == "asks" for r in rows),
            "missed": sum(r["outcome"] == "missed" for r in rows),
            "wrong": sum(r["outcome"] == "wrong" for r in rows),
            "n": len(rows),
        })

    types = list(dict.fromkeys(c["type"] for c in bench["commands"]))
    lines = ["# Matcher benchmark\n",
             f"{len(bench['commands'])} commands. Correct = returned exactly the objects that fit.\n",
             "| Matcher | All | " + " | ".join(types) + " | Asks instead | Missed | **Wrong** | Median latency | Fallbacks |",
             "| --- | --- | " + " | ".join("---" for _ in types) + " | --- | --- | --- | --- | --- |"]
    for s in summaries:
        cells = " | ".join(f"{s['by_type'].get(t, 0):.0f}%" for t in types)
        lines.append(f"| {s['matcher']} | **{s['accuracy']:.0f}%** | {cells} | {s['asks']} | {s['missed']} | "
                     f"**{s['wrong']}** | {s['median_latency_s'] * 1000:.0f} ms | {s['fallbacks']} |")
    lines.append("\nAsks instead: the right object was among several candidates, so the system would ask (safe).")
    lines.append("Missed: 'I can't find that' although the object is there (safe, the operator repeats).")
    lines.append("Wrong: the system would pick or offer only objects the operator did not mean (unsafe).")
    lines.append("Fallbacks: LLM replies that failed (bad JSON or timeout) and were answered by the rule matcher.")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {out_dir}/summary.md and one CSV per matcher")
    return summaries
