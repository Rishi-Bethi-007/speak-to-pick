"""Analyse the study logs: descriptives, Friedman tests, post-hoc tests, plots.

    python analysis/analyze.py --logs logs --out analysis/results
    python analysis/analyze.py --logs logs/simulated --out analysis/results_simulated   # test run

Within-subjects design with 3 conditions -> Friedman test per measure
(non-parametric, fine for small samples and bounded scores), Kendall's W as
effect size, then pairwise Wilcoxon signed-rank tests with Holm correction.
p <= 0.05 counts as significant.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

CONDS = ["guess", "confirm", "adaptive"]
LABELS = {"guess": "Guess", "confirm": "Always confirm", "adaptive": "Adaptive"}

TRIAL_MEASURES = [
    ("accuracy", "Correct picks, all trials (%)"),
    ("accuracy_amb", "Correct picks, ambiguous trials (%)"),
    ("time_s", "Task time, all trials (s)"),
    ("questions", "Questions per trial"),
    ("questions_unamb", "Unneeded questions per unambiguous trial"),
]
Q_MEASURES = [
    ("sus", "SUS (0-100)"),
    ("rtlx", "NASA-RTLX workload (0-100)"),
    ("trust", "Trust (1-7)"),
    ("questions_amount", "Amount of questions (4 = about right)"),
]


def load_trials(log_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(log_dir, "*_trials.csv")))
    if not files:
        raise SystemExit(f"no *_trials.csv files in {log_dir}")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df = df[df["correct"].notna() & (df["correct"].astype(str) != "")]
    df["correct"] = df["correct"].astype(int)
    return df


def per_participant(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (p, c), g in df.groupby(["participant", "condition"]):
        amb, unamb = g[g.ambiguous == 1], g[g.ambiguous == 0]
        rows.append({
            "participant": p, "condition": c,
            "accuracy": 100 * g.correct.mean(),
            "accuracy_amb": 100 * amb.correct.mean() if len(amb) else np.nan,
            "time_s": g.time_s.mean(),
            "time_amb_s": amb.time_s.mean() if len(amb) else np.nan,
            "time_unamb_s": unamb.time_s.mean() if len(unamb) else np.nan,
            "questions": g.n_questions.mean(),
            "questions_unamb": unamb.n_questions.mean() if len(unamb) else np.nan,
            "not_found": g.n_not_found.mean(),
            "n_trials": len(g),
        })
    return pd.DataFrame(rows)


def wide(data: pd.DataFrame, measure: str) -> pd.DataFrame:
    w = data.pivot(index="participant", columns="condition", values=measure)
    return w.reindex(columns=[c for c in CONDS if c in w.columns]).dropna()


def friedman(w: pd.DataFrame) -> dict:
    n, k = w.shape
    if n < 2 or k < 3:
        return {"n": n, "chi2": np.nan, "p": np.nan, "W": np.nan, "note": "not enough data"}
    if np.allclose(w.values, w.values[0, 0]):
        return {"n": n, "chi2": 0.0, "p": 1.0, "W": 0.0, "note": "all values identical"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2, p = stats.friedmanchisquare(*[w[c] for c in w.columns])
    return {"n": n, "chi2": chi2, "p": p, "W": chi2 / (n * (k - 1)), "note": ""}


def posthoc(w: pd.DataFrame) -> list[dict]:
    out = []
    for a, b in itertools.combinations(w.columns, 2):
        d = w[a] - w[b]
        if np.allclose(d, 0):
            out.append({"pair": f"{a} vs {b}", "p": 1.0, "r": 0.0})
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.wilcoxon(w[a], w[b], zero_method="wilcox", method="approx")
        z = getattr(res, "zstatistic", np.nan)
        out.append({"pair": f"{a} vs {b}", "p": res.pvalue, "r": abs(z) / np.sqrt(len(d)) if z == z else np.nan})
    # Holm correction
    order = np.argsort([o["p"] for o in out])
    m = len(out)
    running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * out[i]["p"])
        running = max(running, adj)
        out[i]["p_holm"] = running
    return out


def describe(w: pd.DataFrame) -> dict:
    return {c: (w[c].mean(), w[c].std(ddof=1), w[c].median()) for c in w.columns}


def fmt_p(p: float) -> str:
    if p != p:
        return "n/a"
    return "< .001" if p < 0.001 else f"{p:.3f}"


def boxplot(w: pd.DataFrame, title: str, path: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    data = [w[c].values for c in w.columns]
    ax.boxplot(data, widths=0.5, showmeans=True, meanprops={"marker": "D", "markerfacecolor": "white",
                                                            "markeredgecolor": "black", "markersize": 5})
    for i, d in enumerate(data, start=1):
        jitter = np.random.default_rng(i).uniform(-0.08, 0.08, len(d))
        ax.scatter(np.full(len(d), i) + jitter, d, s=12, alpha=0.6, color="0.3", zorder=3)
    ax.set_xticks(range(1, len(data) + 1), [LABELS.get(c, c) for c in w.columns])
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def section(name: str, label: str, w: pd.DataFrame, out_dir: str, lines: list[str]) -> dict:
    fr = friedman(w)
    desc = describe(w)
    lines.append(f"### {label}\n")
    lines.append("| Strategy | Mean | SD | Median |")
    lines.append("| --- | --- | --- | --- |")
    for c, (m, sd, med) in desc.items():
        lines.append(f"| {LABELS.get(c, c)} | {m:.2f} | {sd:.2f} | {med:.2f} |")
    lines.append("")
    sig = "significant" if fr["p"] == fr["p"] and fr["p"] <= 0.05 else "not significant"
    lines.append(f"Friedman: chi2({len(w.columns) - 1}) = {fr['chi2']:.2f}, p = {fmt_p(fr['p'])}, "
                 f"Kendall's W = {fr['W']:.2f}, N = {fr['n']} ({sig}) {fr['note']}".rstrip())
    if fr["p"] == fr["p"] and fr["p"] <= 0.05:
        lines.append("")
        lines.append("| Pair | p (Holm) | r |")
        lines.append("| --- | --- | --- |")
        for ph in posthoc(w):
            lines.append(f"| {ph['pair']} | {fmt_p(ph['p_holm'])} | {ph['r']:.2f} |")
    lines.append("")
    png = os.path.join(out_dir, f"{name}.png")
    boxplot(w, label, png)
    lines.append(f"![{label}]({os.path.basename(png)})\n")
    return {"measure": name, **fr}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="analysis/results")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    trials = load_trials(args.logs)
    pp = per_participant(trials)
    pp.to_csv(os.path.join(args.out, "per_participant.csv"), index=False)

    lines = ["# Speak-to-Pick results\n",
             f"Participants: {trials.participant.nunique()}, trials: {len(trials)}, "
             f"mode: {', '.join(sorted(trials['mode'].astype(str).unique()))}\n",
             "## Logged measures\n"]
    tests = []
    for m, label in TRIAL_MEASURES:
        w = wide(pp, m)
        if len(w):
            tests.append(section(m, label, w, args.out, lines))

    qpath = os.path.join(args.logs, "questionnaires.csv")
    if os.path.exists(qpath):
        q = pd.read_csv(qpath)
        q = q.groupby(["participant", "condition"], as_index=False).last()
        lines.append("## Questionnaires\n")
        for m, label in Q_MEASURES:
            w = wide(q, m)
            if len(w):
                tests.append(section(m, label, w, args.out, lines))
        q.to_csv(os.path.join(args.out, "questionnaires_clean.csv"), index=False)

    # first commands: how often did people's natural command fit more than one object?
    amb = trials[trials.ambiguous == 1]
    if "initial_candidates" in amb and len(amb):
        share = (amb.initial_candidates > 1).mean() * 100
        lines.append("## Natural commands\n")
        lines.append(f"On ambiguous tasks, {share:.0f}% of first commands fitted more than one object "
                     f"(the rest already said where the object was).\n")

    pd.DataFrame(tests).to_csv(os.path.join(args.out, "tests.csv"), index=False)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[analysis] wrote {args.out}/results.md, tests.csv, per_participant.csv and plots")


if __name__ == "__main__":
    main()
