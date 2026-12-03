"""Read a teacher run (run_teacher.py): what the labels look like, and how far the teacher itself gets.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.teacher_report RUN [--md OUT.md] [--json OUT.json]

Every number is worked out per take first and then averaged over takes, each take counting the same (as metrics.py),
over the takes that have the thing counted (a section, a state). Updates within a take are not independent, so the
label tables are descriptions, not tests; the only tests are the per-song paired Wilcoxon tests of the accuracy tables.

Tables:
  accuracy     bar accuracy of each variant's own trajectory, overall, live / click, lost takes, and by section,
               against a base (weight_grid_report's tables)
  labels       per cue: of the updates where the cue had an opinion and a label exists, how often the label puts the
               cue at its highest weight ("up"), its lowest ("down"), or in between ("mid"), by section
  settings     the settings the oracle applies most
  targets      how often the two targets (half a beat, the true bar) name the same best setting from the same belief
  helps        per cue: how often turning it up would raise the belief on the true place (slope > 0), by section and
               by where the follower is: on track (within half a beat), off (up to 4 beats), lost (beyond 4 beats)
  gain         how much the best setting beats the applied one, in log belief on the target per second, by section
               and state
  persistence  per cue: the chance that "helps" has the same answer a while later, against the chance for two
               unrelated moments (p^2 + (1 - p)^2, p = the share of "helps")
  corners      from the 125 scores kept at each check: how often the best setting has every cue at an end level, and
               how far the best is from the worst and from the reference setting
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .sections import COARSE_KINDS
from .weight_grid_report import load_runs, overall_table, section_table

SECTIONS = ("all", *COARSE_KINDS)
STATES = {"on track": (0., .5), "off": (.5, 4.), "lost": (4., np.inf)}     # |place error| in beats: (above, up to]
LAGS = (.05, .25, 1., 2., 4., 8.)                                           # seconds
MIN_UPDATES = 40                                                            # a take counts in a cell from 2 s of it
CUE_NAMES = {"harmony": "harmony", "rhythm": "rhythm", "melody_v2": "melody"}


def frames(run):
    for f in sorted((Path(run) / "frames").glob("*.npz")):
        if not f.stem.endswith(".tmp"):
            yield f.stem.replace("__", "/"), np.load(f)


def levels_of(menu):
    """(settings x cues) each setting's level per cue, and the number of levels per cue."""
    values = [np.unique(menu[:, c]) for c in range(menu.shape[1])]
    return np.stack([np.searchsorted(v, menu[:, c]) for c, v in enumerate(values)], axis=1), [len(v) for v in values]


def section_masks(z):
    kinds = [str(k) for k in z["sections"]]
    section = z["section"]
    return {"all": np.ones(len(section), bool), **{k: section == kinds.index(k) for k in COARSE_KINDS}}


def state_masks(error):
    size = np.abs(error)
    return {name: (size > lo) & (size <= hi) if lo else size <= hi for name, (lo, hi) in STATES.items()}


class Mean:
    """Means over takes of per-take numbers, per key."""

    def __init__(self):
        self.values = {}

    def add(self, key, value):
        if value is not None and np.all(np.isfinite(value)):
            self.values.setdefault(key, []).append(np.asarray(value, dtype=float))

    def get(self, key):
        v = self.values.get(key)
        return (None, 0) if not v else (np.mean(v, axis=0), len(v))


def collect(run):
    """Every table's per-take numbers, averaged over takes."""
    acc = {name: Mean() for name in ("labels", "settings", "targets", "helps", "gain", "persistence", "corners",
                                     "switches", "spoke")}
    cues, menu, takes = None, None, 0
    for take, z in frames(run):
        takes += 1
        variants = [str(v) for v in z["variants"]]
        cues, menu = [str(c) for c in z["cues"]], z["menu"]
        level, n_levels = levels_of(menu)
        sections = section_masks(z)
        step = float(np.median(np.diff(z["update_times"])))
        for i, v in enumerate(variants):
            best, applied, spoke = z["best"][i], z["applied"][i], z["spoke"][i]
            slope, gain, error = z["slope"][i], z["gain"][i], z["error"][i]
            decided = best >= 0
            states = state_masks(error)
            acc["switches"].add(v, np.mean(np.diff(applied) != 0) / step)
            share = np.bincount(applied, minlength=len(menu)) / len(applied)
            acc["settings"].add(v, share)
            both = decided & (z["alt_best"][i] >= 0)
            if both.sum() >= MIN_UPDATES:
                acc["targets"].add(v, np.mean(z["alt_best"][i][both] == best[both]))
            for s, here in sections.items():
                for c, cue in enumerate(cues):
                    keep = here & decided & spoke[:, c]
                    acc["spoke"].add((v, cue, s), spoke[here, c].mean() if here.any() else None)
                    if keep.sum() >= MIN_UPDATES:
                        l = level[best[keep], c]
                        up, down = np.mean(l == n_levels[c] - 1), np.mean(l == 0)
                        acc["labels"].add((v, cue, s), [up, down, 1 - up - down])
                    for state, there in states.items():
                        ok = here & there & np.isfinite(slope[:, c])
                        if ok.sum() >= MIN_UPDATES:
                            acc["helps"].add((v, cue, s, state), [np.mean(slope[ok, c] > 0), np.mean(slope[ok, c])])
                for state, there in states.items():
                    ok = here & there & np.isfinite(gain)
                    if ok.sum() >= MIN_UPDATES:
                        acc["gain"].add((v, s, state), [np.mean(gain[ok]) / step, np.mean(here & there)])
            for c, cue in enumerate(cues):
                ok = np.isfinite(slope[:, c])
                helps = slope[:, c] > 0
                if ok.sum() < MIN_UPDATES:
                    continue
                p = helps[ok].mean()
                row = [p, p * p + (1 - p) * (1 - p)]
                for lag in LAGS:
                    k = int(round(lag / step))
                    pair = ok[:-k] & ok[k:]
                    row.append(np.mean(helps[:-k][pair] == helps[k:][pair]) if pair.sum() >= MIN_UPDATES else np.nan)
                if np.all(np.isfinite(row)):
                    acc["persistence"].add((v, cue), row)
        if "scores" in z.files and len(z["scores"]):
            reference = int(np.flatnonzero((menu == np.array([1., .5, .5])).all(axis=1))[0])
            for j, v in enumerate(str(x) for x in z["scores_variants"]):
                x = z["scores"][j]
                x = x[np.isfinite(x).all(axis=1)].astype(float)
                if len(x) < MIN_UPDATES:
                    continue
                arg = level[x.argmax(axis=1)]
                ends = ((arg == 0) | (arg == np.array(n_levels) - 1)).all(axis=1)
                acc["corners"].add(v, [ends.mean(), np.median(x.max(axis=1) - x.min(axis=1)),
                                       np.median(x.max(axis=1) - x[:, reference])])
    return acc, cues, menu, takes


def cell(mean, key, fmt):
    value, n = mean.get(key)
    return "–" if value is None else fmt(value, n)


def tables(run):
    acc, cues, menu, takes = collect(run)
    variants = list(acc["switches"].values)
    drivers = [v for v in variants if v.startswith(("oracle", "fixed"))]
    fixed = [v for v in variants if v.startswith("fixed")]
    out, dump = [], {}
    name = lambda cue: CUE_NAMES.get(cue, cue)  # noqa: E731

    out += ["### The label, per cue: up / down / in between",
            "", "Of the updates where the cue had an opinion: the label puts it at its highest weight / its lowest / "
            "a middle one. Mean over takes.", "",
            "| variant | cue | " + " | ".join(SECTIONS) + " |", "|---|---|" + "---|" * len(SECTIONS)]
    for v in drivers:
        for cue in cues:
            out.append(f"| {v} | {name(cue)} | " + " | ".join(
                cell(acc["labels"], (v, cue, s), lambda x, n: f"{x[0]:.2f} / {x[1]:.2f} / {x[2]:.2f}")
                for s in SECTIONS) + " |")
            dump.setdefault("labels", {}).setdefault(v, {})[cue] = {
                s: None if acc["labels"].get((v, cue, s))[0] is None else acc["labels"].get((v, cue, s))[0].tolist()
                for s in SECTIONS}

    out += ["", "### How often each cue has an opinion", "",
            "| variant | cue | " + " | ".join(SECTIONS) + " |", "|---|---|" + "---|" * len(SECTIONS)]
    for v in fixed[:1] or variants[:1]:
        for cue in cues:
            out.append(f"| {v} | {name(cue)} | " + " | ".join(
                cell(acc["spoke"], (v, cue, s), lambda x, n: f"{float(x):.2f}") for s in SECTIONS) + " |")

    out += ["", "### What each variant applies", "",
            "| variant | changes per second | most applied settings (harmony/rhythm/melody: share of updates) |",
            "|---|---|---|"]
    for v in variants:
        share, _ = acc["settings"].get(v)
        top = np.argsort(share)[::-1][:5]
        switches, _ = acc["switches"].get(v)
        out.append(f"| {v} | {float(switches):.2f} | " + ", ".join(
            "/".join(f"{w:g}" for w in menu[k]) + f": {share[k]:.2f}" for k in top if share[k] >= .005) + " |")
        dump.setdefault("settings", {})[v] = {"/".join(f"{w:g}" for w in menu[k]): float(share[k]) for k in top}

    out += ["", "### Do the two targets name the same best setting?", "",
            "| variant | same setting (share of updates) |", "|---|---|"]
    for v in variants:
        out.append(f"| {v} | " + cell(acc["targets"], v, lambda x, n: f"{float(x):.2f}") + " |")

    out += ["", "### Does turning a cue up help right now? (share of updates with slope > 0)", "",
            "By where the follower is: on track = within half a beat of the true place, off = up to 4 beats, lost = "
            "beyond 4 beats. In brackets: the number of takes with at least 2 s in that cell.", "",
            "| variant | cue | state | " + " | ".join(SECTIONS) + " |", "|---|---|---|" + "---|" * len(SECTIONS)]
    for v in fixed:
        for cue in cues:
            for state in STATES:
                out.append(f"| {v} | {name(cue)} | {state} | " + " | ".join(
                    cell(acc["helps"], (v, cue, s, state), lambda x, n: f"{x[0]:.2f} ({n})") for s in SECTIONS) + " |")
                dump.setdefault("helps", {}).setdefault(v, {}).setdefault(cue, {})[state] = {
                    s: None if acc["helps"].get((v, cue, s, state))[0] is None
                    else [*acc["helps"].get((v, cue, s, state))[0].tolist(), acc["helps"].get((v, cue, s, state))[1]]
                    for s in SECTIONS}

    out += ["", "### How much the best setting beats the applied one (log belief on the true place, per second)", "",
            "In brackets: the share of the take's updates in that cell.", "",
            "| variant | state | " + " | ".join(SECTIONS) + " |", "|---|---|" + "---|" * len(SECTIONS)]
    for v in fixed + [x for x in variants if x.startswith("trail")]:
        for state in STATES:
            out.append(f"| {v} | {state} | " + " | ".join(
                cell(acc["gain"], (v, s, state), lambda x, n: f"{x[0]:.2f} ({x[1]:.0%}, {n})") for s in SECTIONS) + " |")

    out += ["", "### How long does \"this cue helps\" last?", "",
            "The chance that \"helps\" (slope > 0) has the same answer after the lag. \"Unrelated\" is that chance for "
            "two moments that have nothing to do with each other.", "",
            "| variant | cue | helps | unrelated | " + " | ".join(f"{lag:g} s" for lag in LAGS) + " |",
            "|---|---|---|---|" + "---|" * len(LAGS)]
    for v in drivers:
        for cue in cues:
            value, n = acc["persistence"].get((v, cue))
            if value is None:
                continue
            out.append(f"| {v} | {name(cue)} | {value[0]:.2f} | {value[1]:.2f} | "
                       + " | ".join(f"{x:.2f}" for x in value[2:]) + " |")
            dump.setdefault("persistence", {}).setdefault(v, {})[cue] = value.tolist()

    out += ["", "### The 125 scores at a check", "",
            "| variant | best setting has every cue at an end level | best − worst (median) | best − reference (median) |",
            "|---|---|---|---|"]
    for v in acc["corners"].values:
        value, n = acc["corners"].get(v)
        out.append(f"| {v} | {value[0]:.3f} | {value[1]:.4f} | {value[2]:.4f} |")
        dump.setdefault("corners", {})[v] = value.tolist()
    return out, dump, takes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--base", default="fixed_best")
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    values, counts, _ = load_runs([args.run])
    if not values:
        raise SystemExit("no frames")
    out = [f"{len(values)} takes, {len({t.rsplit('/', 1)[0] for t in values})} songs; base {args.base}", "",
           "### Accuracy of each variant's own trajectory (bar)", ""]
    text, overall = overall_table(values, args.base)
    out += [text, "", "### By section (bar; in brackets: Δ vs base, per-song p, songs better/worse)", ""]
    text, sections, share = section_table(values, counts, args.base)
    out += [text, ""]
    more, dump, _ = tables(args.run)
    out += more
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")
    if args.json:
        args.json.write_text(json.dumps({"overall": overall, "sections": sections, "share": share, **dump},
                                        indent=1, default=float))


if __name__ == "__main__":
    main()
