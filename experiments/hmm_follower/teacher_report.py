"""Read a teacher run (run_teacher.py): how far the teacher itself gets, and what its labels look like.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.teacher_report RUN [--base fixed_best] \\
      [--grid GRID_RUN ...] [--md OUT.md] [--json OUT.json]

Every number is worked out per take first and then averaged over takes, each take counting the same (as metrics.py).
A take counts in a cell only if it has at least 2 s of updates there (MIN_UPDATES); the number of takes behind a cell
is printed in brackets. Updates within a take are not independent, so the label tables are descriptions, not tests;
the only tests are the per-song paired Wilcoxon tests of the accuracy tables.

Left out of the label tables (their share is in the last table):
  - updates where nothing was decided (no target on the grid, or no belief on it), and updates where the belief on
    the target is so small that the scores are rounding noise (log share below -700);
  - per cue, updates where the cue had no opinion, or where its weight makes no difference to the score
    (|slope| below 1e-6: every level ties, and the saved label only repeats the last one).

Tables:
  accuracy     bar accuracy of each variant's own trajectory, overall, live / click, lost takes, and by section,
               against a base (weight_grid_report's tables, as in RESULTS_weight_grid_2026-11-30.md). With --grid:
               the best of the fixed-weight grid followers per take, picked with the truth (an optimistic rung)
  labels       per cue: how often the label puts the cue at the highest weight the variant may pick ("up"), the
               lowest ("down"), or in between ("mid"), by section
  together     of the updates where at least two cues count: every such cue up, every one down, or mixed, by where
               the follower is. "All up / all down" is a label about the total amount of evidence; "mixed" is a
               label about the balance between cues
  helps        per cue: how often turning it up would raise the belief on the true place (slope > 0), by section and
               by where the follower is: on track (within half a beat), off (up to 4 beats), lost (beyond 4 beats)
  gain         how much the best setting of the whole menu beats the applied one, in log belief on the target per
               second, by section and state (whole-menu variants only)
  persistence  per cue: how much more often "helps" has the same answer after a lag than it would for unrelated
               moments. Both moments lie in the same section; the chance level is worked out from the same pairs
               (a b + (1 - a)(1 - b), a and b = the share of "helps" at the first and at the second moment)
  settings     what each variant applies most, and how often it changes
  targets      how often the two targets (half a beat, the true bar) name the same best setting from the same belief
  corners      from the 125 scores kept at each check: how often every cue that spoke is at an end level in the best
               setting; how far the best is from the worst and from the reference setting, per second
  left out     the shares of updates left out of the label tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import GROUPS, song_test
from .sections import COARSE_KINDS
from .weight_grid_report import by_group, load_runs, mean, overall_table, section_table

SECTIONS = ("all", *COARSE_KINDS)
STATES = {"on track": (0., .5), "off": (.5, 4.), "lost": (4., np.inf)}     # |place error| in beats: (above, up to]
LAGS = (.05, .25, 1., 2., 4., 8.)                                           # seconds
MIN_UPDATES = 40                                                            # a take counts in a cell from 2 s of it
NO_DIFFERENCE = 1e-6                                                        # |slope| below this: the weight is moot
NO_BELIEF = -700.                                                           # log share below this: rounding noise
REFERENCE = (1., .5, .5)
CUE_NAMES = {"harmony": "harmony", "rhythm": "rhythm", "melody_v2": "melody"}
PATTERNS = ("all up", "all down", "mixed")


def frames(run):
    for f in sorted((Path(run) / "frames").glob("*.npz")):
        if not f.stem.endswith(".tmp"):
            yield f.stem.replace("__", "/"), np.load(f)


def levels_of(menu):
    """(settings x cues) each setting's level per cue, and the number of levels per cue."""
    values = [np.unique(menu[:, c]) for c in range(menu.shape[1])]
    return np.stack([np.searchsorted(v, menu[:, c]) for c, v in enumerate(values)], axis=1), np.array(
        [len(v) for v in values])


def ends_of(z, variant, level, n_levels, reference):
    """The highest and the lowest level per cue that ``variant`` may pick (its reach, from the frame's info)."""
    reach = json.loads(str(z["info"]))[variant]["teacher"].get("reach")
    if reach is None:
        return n_levels - 1, np.zeros_like(n_levels)
    centre = level[reference]
    return np.minimum(n_levels - 1, centre + reach), np.maximum(0, centre - reach)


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


TABLES = ("labels", "together", "helps", "gain", "share", "persistence", "settings", "switches", "targets",
          "corners", "spoke", "left_out")


def collect(run):
    """Every table's per-take numbers, averaged over takes."""
    acc = {name: Mean() for name in TABLES}
    cues, menu, takes = None, None, 0
    for take, z in frames(run):
        takes += 1
        variants = [str(v) for v in z["variants"]]
        cues, menu = [str(c) for c in z["cues"]], z["menu"]
        level, n_levels = levels_of(menu)
        reference = int(np.flatnonzero((menu == np.array(REFERENCE)).all(axis=1))[0])
        sections = section_masks(z)
        section = z["section"]
        step = float(np.median(np.diff(z["update_times"])))
        for i, v in enumerate(variants):
            best, applied, spoke = z["best"][i], z["applied"][i], z["spoke"][i]
            slope, gain, error, prior = z["slope"][i], z["gain"][i], z["error"][i], z["prior"][i]
            top, bottom = ends_of(z, v, level, n_levels, reference)
            whole_menu = bool((top == n_levels - 1).all() and (bottom == 0).all())
            decided = (best >= 0) & (prior > NO_BELIEF)
            matters = spoke & (np.abs(np.nan_to_num(slope, nan=0.)) > NO_DIFFERENCE) & decided[:, None]
            states = state_masks(error)
            acc["switches"].add(v, np.mean(np.diff(applied) != 0) / step)
            acc["settings"].add(v, np.bincount(applied, minlength=len(menu)) / len(applied))
            acc["left_out"].add(v, [np.mean(best < 0), np.mean((best >= 0) & ~(prior > NO_BELIEF)),
                                    *[np.mean(spoke[:, c] & decided & ~matters[:, c]) for c in range(len(cues))],
                                    np.mean(spoke & ~np.isfinite(slope) & decided[:, None])])
            both = decided & (z["alt_best"][i] >= 0)
            if both.sum() >= MIN_UPDATES:
                acc["targets"].add(v, np.mean(z["alt_best"][i][both] == best[both]))
            lab = level[np.maximum(best, 0)]                      # (updates x cues); only used where decided
            up, down = lab == top, lab == bottom
            for s, here in sections.items():
                enough = here.sum() >= MIN_UPDATES
                for c, cue in enumerate(cues):
                    if enough:
                        acc["spoke"].add((v, cue, s), spoke[here, c].mean())
                    keep = here & matters[:, c]
                    if keep.sum() >= MIN_UPDATES:
                        u, d = up[keep, c].mean(), down[keep, c].mean()
                        acc["labels"].add((v, cue, s), [u, d, max(0., 1 - u - d)])
                    for state, there in states.items():
                        ok = here & there & matters[:, c]
                        if ok.sum() >= MIN_UPDATES:
                            acc["helps"].add((v, cue, s, state), np.mean(slope[ok, c] > 0))
                for state, there in states.items():
                    if enough:
                        acc["share"].add((v, s, state), np.mean(there[here]))
                    ok = here & there & np.isfinite(gain) & decided
                    if whole_menu and ok.sum() >= MIN_UPDATES:
                        acc["gain"].add((v, s, state), np.mean(gain[ok]) / step)
            several = matters.sum(axis=1) >= 2
            every_up, every_down = (up | ~matters).all(axis=1), (down | ~matters).all(axis=1)
            for state, there in {"any": np.ones(len(best), bool), **states}.items():
                ok = several & there
                if ok.sum() >= MIN_UPDATES:
                    a, b = every_up[ok].mean(), every_down[ok].mean()
                    acc["together"].add((v, state), [a, b, max(0., 1 - a - b)])
            for c, cue in enumerate(cues):
                helps = slope[:, c] > 0
                for lag in LAGS:
                    k = int(round(lag / step))
                    if k >= len(helps):
                        continue
                    pair = matters[:-k, c] & matters[k:, c] & (section[:-k] == section[k:])
                    if pair.sum() < MIN_UPDATES:
                        continue
                    a, b = helps[:-k][pair].mean(), helps[k:][pair].mean()
                    same = np.mean(helps[:-k][pair] == helps[k:][pair])
                    acc["persistence"].add((v, cue, lag), [same - (a * b + (1 - a) * (1 - b)), same])
        if "scores" in z.files and len(z["scores"]):
            at = z["check_update"]
            for j, v in enumerate(str(x) for x in z["scores_variants"]):
                i = variants.index(v)
                x, said = z["scores"][j].astype(float), z["spoke"][i][at]
                ok = np.isfinite(x).all(axis=1) & said.any(axis=1) & (z["prior"][i][at] > NO_BELIEF)
                if ok.sum() < MIN_UPDATES:
                    continue
                x, said = x[ok], said[ok]
                arg = level[x.argmax(axis=1)]
                ends = (((arg == 0) | (arg == n_levels - 1)) | ~said).all(axis=1)
                acc["corners"].add(v, [ends.mean(), np.median(x.max(axis=1) - x.min(axis=1)) / step,
                                       np.median(x.max(axis=1) - x[:, reference]) / step])
    return acc, cues, menu, takes


def cell(mean_of, key, fmt):
    value, n = mean_of.get(key)
    return "–" if value is None else fmt(value, n)


def as_list(mean_of, key):
    value, n = mean_of.get(key)
    return None if value is None else {"value": np.asarray(value).tolist(), "takes": n}


def grid_rung(grid_runs):
    """The best of the fixed-weight grid followers per take, picked with the truth: {(song, take): bar}, and how
    many followers there were."""
    values, _, _ = load_runs(grid_runs)
    followers = list(dict.fromkeys(v for row in values.values() for v in row))
    best = {}
    for take, row in values.items():
        p, s, t = take.split("/")
        best[(f"{p}/{s}", t)] = max(row[v]["overall"]["bar"] for v in followers if v in row)
    return best, len(followers)


def label_tables(run):
    acc, cues, menu, takes = collect(run)
    variants = list(acc["switches"].values)
    fixed = [v for v in variants if v.startswith("fixed")]
    labelled = [v for v in variants if v.startswith(("oracle", "fixed"))]
    name = lambda cue: CUE_NAMES.get(cue, cue)  # noqa: E731
    out, dump = [], {}

    out += ["### The label, per cue: up / down / mid", "",
            "Of the updates where the cue counts: the label puts it at the highest weight the variant may pick / the "
            "lowest / one in between. In brackets: takes.", "",
            "| variant | cue | " + " | ".join(SECTIONS) + " |", "|---|---|" + "---|" * len(SECTIONS)]
    for v in labelled:
        for cue in cues:
            out.append(f"| {v} | {name(cue)} | " + " | ".join(
                cell(acc["labels"], (v, cue, s), lambda x, n: f"{x[0]:.2f} / {x[1]:.2f} / {x[2]:.2f} ({n})")
                for s in SECTIONS) + " |")
            dump.setdefault("labels", {}).setdefault(v, {})[cue] = {s: as_list(acc["labels"], (v, cue, s))
                                                                    for s in SECTIONS}

    out += ["", "### Do the cues move together? all up / all down / mixed", "",
            "Of the updates where at least two cues count. \"All up\" and \"all down\" are about the total amount of "
            "evidence; \"mixed\" is about the balance between cues. In brackets: takes.", "",
            "| variant | any state | " + " | ".join(STATES) + " |", "|---|---|" + "---|" * len(STATES)]
    for v in labelled:
        out.append(f"| {v} | " + " | ".join(
            cell(acc["together"], (v, state), lambda x, n: f"{x[0]:.2f} / {x[1]:.2f} / {x[2]:.2f} ({n})")
            for state in ("any", *STATES)) + " |")
        dump.setdefault("together", {})[v] = {state: as_list(acc["together"], (v, state))
                                              for state in ("any", *STATES)}

    out += ["", "### Does turning a cue up help right now? (share of updates with slope > 0)", "",
            "By where the follower is: on track = within half a beat of the true place, off = up to 4 beats, lost = "
            "beyond 4 beats. In brackets: takes with at least 2 s in that cell.", "",
            "| variant | cue | state | " + " | ".join(SECTIONS) + " |", "|---|---|---|" + "---|" * len(SECTIONS)]
    for v in fixed:
        for cue in cues:
            for state in STATES:
                out.append(f"| {v} | {name(cue)} | {state} | " + " | ".join(
                    cell(acc["helps"], (v, cue, s, state), lambda x, n: f"{float(x):.2f} ({n})")
                    for s in SECTIONS) + " |")
                dump.setdefault("helps", {}).setdefault(v, {}).setdefault(cue, {})[state] = {
                    s: as_list(acc["helps"], (v, cue, s, state)) for s in SECTIONS}

    out += ["", "### How much the best setting beats the applied one (log belief on the true place, per second)", "",
            "Whole-menu variants only. In brackets: the state's share of the section's updates (mean over all takes "
            "with the section), then the takes behind the gain.", "",
            "| variant | state | " + " | ".join(SECTIONS) + " |", "|---|---|" + "---|" * len(SECTIONS)]
    for v in [x for x in variants if x.startswith(("fixed", "trail")) and not x.endswith("_near")]:
        for state in STATES:
            cells = []
            for s in SECTIONS:
                share, _ = acc["share"].get((v, s, state))
                cells.append(cell(acc["gain"], (v, s, state), lambda x, n: f"{float(x):.2f} "
                                  f"({0. if share is None else float(share):.0%}, {n})"))
                dump.setdefault("gain", {}).setdefault(v, {}).setdefault(state, {})[s] = {
                    "gain": as_list(acc["gain"], (v, s, state)), "share": as_list(acc["share"], (v, s, state))}
            out.append(f"| {v} | {state} | " + " | ".join(cells) + " |")

    out += ["", "### How long does \"this cue helps\" last?", "",
            "How much more often \"helps\" has the same answer after the lag than it would for unrelated moments "
            "(0 = no memory). Both moments in the same section. In brackets: how often the answer is the same; takes.",
            "", "| variant | cue | " + " | ".join(f"{lag:g} s" for lag in LAGS) + " |",
            "|---|---|" + "---|" * len(LAGS)]
    for v in labelled:
        for cue in cues:
            out.append(f"| {v} | {name(cue)} | " + " | ".join(
                cell(acc["persistence"], (v, cue, lag), lambda x, n: f"{x[0]:+.2f} ({x[1]:.2f}; {n})")
                for lag in LAGS) + " |")
            dump.setdefault("persistence", {}).setdefault(v, {})[cue] = {
                f"{lag:g}": as_list(acc["persistence"], (v, cue, lag)) for lag in LAGS}

    out += ["", "### What each variant applies", "",
            "| variant | changes per second | most applied settings (harmony/rhythm/melody: share of updates) |",
            "|---|---|---|"]
    for v in variants:
        share, _ = acc["settings"].get(v)
        top = np.argsort(share)[::-1][:5]
        switches, _ = acc["switches"].get(v)
        out.append(f"| {v} | {float(switches):.2f} | " + ", ".join(
            "/".join(f"{w:g}" for w in menu[k]) + f": {share[k]:.2f}" for k in top if share[k] >= .005) + " |")
        dump.setdefault("settings", {})[v] = {"changes_per_second": float(switches), "applied": {
            "/".join(f"{w:g}" for w in menu[k]): float(share[k]) for k in top}}

    out += ["", "### Do the two targets name the same best setting?", "",
            "| variant | same setting (share of updates; takes) |", "|---|---|"]
    for v in variants:
        out.append(f"| {v} | " + cell(acc["targets"], v, lambda x, n: f"{float(x):.2f} ({n})") + " |")
        dump.setdefault("targets", {})[v] = as_list(acc["targets"], v)

    out += ["", "### How often each cue has an opinion", "",
            "| variant | cue | " + " | ".join(SECTIONS) + " |", "|---|---|" + "---|" * len(SECTIONS)]
    for v in fixed[:1] or variants[:1]:
        for cue in cues:
            out.append(f"| {v} | {name(cue)} | " + " | ".join(
                cell(acc["spoke"], (v, cue, s), lambda x, n: f"{float(x):.2f} ({n})") for s in SECTIONS) + " |")
            dump.setdefault("opinion", {}).setdefault(v, {})[cue] = {s: as_list(acc["spoke"], (v, cue, s))
                                                                     for s in SECTIONS}

    out += ["", "### The 125 scores at a check", "",
            "| variant | every cue that spoke is at an end level in the best setting | best − worst (median, per "
            "second) | best − reference (median, per second) | takes |", "|---|---|---|---|---|"]
    for v in acc["corners"].values:
        value, n = acc["corners"].get(v)
        out.append(f"| {v} | {value[0]:.3f} | {value[1]:.3f} | {value[2]:.3f} | {n} |")
        dump.setdefault("corners", {})[v] = as_list(acc["corners"], v)

    out += ["", "### Left out of the label tables (share of all updates)", "",
            "| variant | nothing decided | belief on the target is rounding noise | "
            + " | ".join(f"{name(c)}'s weight makes no difference" for c in cues)
            + " | a cue spoke but its slope is not a number |", "|---|---|---|" + "---|" * (len(cues) + 1)]
    for v in variants:
        value, _ = acc["left_out"].get(v)
        out.append(f"| {v} | " + " | ".join(f"{x:.4f}" for x in value) + " |")
        dump.setdefault("left_out", {})[v] = as_list(acc["left_out"], v)
    return out, dump, takes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--base", default="fixed_best")
    parser.add_argument("--grid", nargs="*", default=[], help="fixed-weight grid runs, for the per-take-best rung")
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    values, counts, _ = load_runs([args.run])
    if not values:
        raise SystemExit("no frames")
    followers = list(dict.fromkeys(v for row in values.values() for v in row))
    if args.base not in followers:
        raise SystemExit(f"the run has no variant {args.base!r} (it has {followers}); give --base")
    out = [f"{len(values)} takes, {len({t.rsplit('/', 1)[0] for t in values})} songs; base {args.base}", "",
           "### Accuracy of each variant's own trajectory (bar)", ""]
    text, overall = overall_table(values, args.base)
    out += [text]
    dump = {"overall": overall}
    if args.grid:
        best, n = grid_rung(args.grid)
        base = by_group(values, args.base, "overall")
        d, p, up, down, songs = song_test(best, base)
        row = {g: mean({k: v for k, v in best.items() if k[0].split("/")[0] in ps}) for g, ps in GROUPS.items()}
        out += ["", f"Best of the {n} fixed-weight grid followers per take, picked with the truth ({len(best)} "
                f"takes): all {row['all']:.3f}, live {row['live']:.3f}, click {row['click']:.3f}; against "
                f"{args.base} {d:+.3f} (per-song p {p:.2g}, {up}/{down} of {songs} songs; it cannot be lower "
                f"than any single grid follower, so the test only says how large the gap is)."]
        dump["grid_rung"] = {**row, "followers": n, "delta": d, "p": p}
    out += ["", "### By section (bar; in brackets: Δ vs base, per-song p, songs better/worse)", ""]
    text, sections, share = section_table(values, counts, args.base)
    out += [text, ""]
    more, labels, _ = label_tables(args.run)
    out += more
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")
    if args.json:
        args.json.write_text(json.dumps({**dump, "sections": sections, "share": share, **labels}, indent=1,
                                        default=float))


if __name__ == "__main__":
    main()
