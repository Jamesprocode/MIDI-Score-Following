"""Read a student run (run_student.py): bar accuracy against the fixed weights, and what the student did to the
weights.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.student_report RUN [MORE_RUNS ...] \\
      [--base fixed] [--md OUT.md] [--json OUT.json]

MORE_RUNS: other runs on the same takes whose followers are added to the accuracy tables (for example the saved
fixed-weight test run, for B5+v2). The accuracy tables are weight_grid_report's (means over takes, per-song paired
Wilcoxon tests against the base).

The weights table, per student and cue, from ``weights_used`` (the weights at the update of each check); per take
first, then the mean over takes with at least 10 checks in the section:
  mean      the mean number of doublings away from the fixed weight (0 = the fixed weight on average)
  low       the share of checks with the cue at less than half its fixed weight
  high      the share of checks with the cue at more than 1.5 times its fixed weight
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .sections import COARSE_KINDS
from .teacher import REFERENCE
from .weight_grid_report import load_runs, overall_table, section_table

SECTIONS = ("all", *COARSE_KINDS)
MIN_CHECKS = 10
CUE_NAMES = {"harmony": "harmony", "rhythm": "rhythm", "melody_v2": "melody"}


def weights_table(run):
    """{student: {cue: {section: [mean doublings, share low, share high, takes]}}} and the cue names."""
    rows, cues = {}, None
    for f in sorted((Path(run) / "frames").glob("*.npz")):
        if f.stem.endswith(".tmp"):
            continue
        z = np.load(f)
        cues = [str(c) for c in z["cues"]]
        kind = np.array([k if k in COARSE_KINDS else "other" for k in z["kind"].astype(str)])
        for i, v in enumerate(str(x) for x in z["variants"]):
            doublings = np.log2(z["weights_used"][i].astype(float) / np.asarray(REFERENCE))
            for s in SECTIONS:
                here = np.ones(len(kind), bool) if s == "all" else kind == s
                if here.sum() < MIN_CHECKS:
                    continue
                for c, cue in enumerate(cues):
                    d = doublings[here, c]
                    rows.setdefault(v, {}).setdefault(cue, {}).setdefault(s, []).append(
                        [d.mean(), np.mean(d < -1), np.mean(d > np.log2(1.5))])
    return {v: {cue: {s: [*np.mean(x, axis=0).tolist(), len(x)] for s, x in by.items()} for cue, by in per.items()}
            for v, per in rows.items()}, cues


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="the student run first, then any runs to add to the accuracy tables")
    parser.add_argument("--base", default="fixed")
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    values, counts, _ = load_runs(args.runs)
    if not values:
        raise SystemExit("no frames")
    followers = list(dict.fromkeys(v for row in values.values() for v in row))
    if args.base not in followers:
        raise SystemExit(f"no follower {args.base!r} in the runs (they have {followers}); give --base")
    out = [f"{len(values)} takes, {len({t.rsplit('/', 1)[0] for t in values})} songs; base {args.base}", "",
           "### Overall (bar accuracy)", ""]
    text, overall = overall_table(values, args.base)
    out += [text, "", "### By section (bar accuracy; in brackets: Δ vs base, per-song p, songs better/worse)", ""]
    text, sections, share = section_table(values, counts, args.base)
    out += [text, "", "### What the student did to the weights", "",
            "Per cue: mean doublings away from the fixed weight / share of checks below half the fixed weight / "
            "share above 1.5 times it. In brackets: takes.", ""]
    table, cues = weights_table(args.runs[0])
    out += ["| student | cue | " + " | ".join(SECTIONS) + " |", "|---|---|" + "---|" * len(SECTIONS)]
    for v, per in table.items():
        for cue in cues:
            cells = []
            for s in SECTIONS:
                x = per.get(cue, {}).get(s)
                cells.append("–" if x is None else f"{x[0]:+.2f} / {x[1]:.2f} / {x[2]:.2f} ({x[3]})")
            out.append(f"| {v} | {CUE_NAMES.get(cue, cue)} | " + " | ".join(cells) + " |")
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")
    if args.json:
        args.json.write_text(json.dumps({"overall": overall, "sections": sections, "share": share,
                                         "weights": table}, indent=1, default=float))


if __name__ == "__main__":
    main()
