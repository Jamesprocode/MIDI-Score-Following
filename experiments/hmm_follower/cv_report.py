"""Read the cross-validation runs (cv_split.py, run_cv.py): per fold, pick the best fixed weights on the training folds,
score every method on the held-out fold, and pool the held-out scores over all 152 takes.

Inputs, per fold F (defaults below: the run folders under melody_evidence/runs/):
  --grid F=RUN[,RUN...]  runs of the 19 grid followers with fold F's melody tables, together covering every take
                         (fold 0: the 11-30 train grid + extension, made with crepe_split = fold 0's tables, and
                         the fold-0 held-out run)
  --z F=RUN              the run with B5+v2z (fold F's z-score) and B5+v2 on fold F's takes (fold 0: the 11-13 run)

What is computed (metrics.take_metrics; every take counts the same; "lost" = median error > 4 beats, a count):
  pick        per fold, the grid follower with the highest mean bar accuracy over the training folds' takes (in the
              fold's own run: in-sample for its melody tables, as the 11-30 train grid). Ties: the first in grid order.
              Two candidate sets: all 19 points ("best fixed", the task's grid) and the 14 set before any grid result
              ("best fixed 14": weight_grid.grid_points()). The other 5 were added on 11-30 after seeing the train grid,
              i.e. folds 1-4's takes, so only "best fixed 14" has a candidate list blind to folds 1-4
  held out    each take scored by its own fold's run: B5+v2, the fold's pick ("best fixed"), the fixed 1 / 0.5 / 0.5
              (s0.5_h2_m1; chosen 11-30 on folds 1-4's songs, so held out only on fold 0), B5+v2z, the overall-scale curve (B5+v2 x2, x1, x1/2, x1/4, x1/8) and every grid point
  pooled      over the 152 held-out takes: all, live (sync), click (async); bar, beat, off, ms, lost
  paired      per song, both takes averaged, method - B5+v2, Wilcoxon signed-rank (metrics.song_test): 76 songs for
              all, 26 live, 50 click
  by section  only the checks in one coarse section (sections.py: head, horn_solo, other_solo, other)
  lost takes  which held-out takes each method loses; the mean Δ bar over B5+v2's lost takes, and the per-song test over
              the other takes

Checks (printed and in the JSON): every take scored once per method; each frame file used the expected melody
tables (its ``info``); B5+v2 in each z run equals the grid run's B5+v2 bit for bit; the fold-0 held-out run's B5+v2
and 1 / 0.5 / 0.5 equal the saved 11-30 test run (--reference) bit for bit.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.cv_report --samba "../Dataset/SAMBA dataset" \\
      --horns ../Dataset/horn_sets/crepe_all --md hmm_follower/cv_tables_2026-12-02.md --json RUNS/cv_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import cv_split
from .metrics import METRICS, song_test, take_metrics
from .run_cv import grid
from .weight_grid import grid_points
from .sections import COARSE_KINDS, labels

RUNS = Path(__file__).resolve().parents[1] / "melody_evidence" / "runs"
DEFAULT_GRID = {0: [RUNS / "hmmf_wgrid_train", RUNS / "hmmf_wgrid_ext_train", RUNS / "hmmf_cv5_grid_f0"],
                **{f: [RUNS / f"hmmf_cv5_grid_f{f}"] for f in range(1, cv_split.FOLDS)}}
DEFAULT_Z = {0: RUNS / "hmmf_zscore_whole_test", **{f: RUNS / f"hmmf_cv5_z_f{f}" / "follow"
                                                    for f in range(1, cv_split.FOLDS)}}
DEFAULT_REFERENCE = RUNS / "hmmf_wgrid_test"
PARTS = ("overall", *COARSE_KINDS)
GROUPS = {"all": ("sync", "async"), "live": ("sync",), "click": ("async",)}
BASE = "B5+v2"
FIXED = "s0.5_h2_m1"          # harmony 1, rhythm 0.5, melody 0.5: the 11-30 best fixed set
SCALE = (("x2", "s2"), ("x1", "B5+v2"), ("x1/2", "s0.5"), ("x1/4", "s0.25"), ("x1/8", "s0.125"))
MAIN = ("B5+v2", "best fixed", "best fixed 14", "1/0.5/0.5", "B5+v2z")


def weights_text(label):
    h, r, m = grid()[label]
    return f"{h:g} / {r:g} / {m:g}"


# ---- loading --------------------------------------------------------------------------------------------------------

class Loader:
    """Per-take metrics of every follower in a set of runs, with the notes and section labels computed once."""

    def __init__(self, samba, takes=None):
        self.samba, self.takes = samba, takes
        self._notes, self._sections = {}, {}

    def notes(self, pid):
        if self.takes is None:
            return None
        if pid not in self._notes:
            from . import legacy  # noqa: F401
            from run_jiang_resets import note_onsets
            self._notes[pid] = note_onsets(self.takes[pid], self.samba)
        return self._notes[pid]

    def coarse(self, pid, times):
        got = self._sections.get(pid)
        if got is None or len(got[0]) != len(times) or not np.array_equal(got[0], times):
            got = (np.asarray(times), labels(self.samba, pid, times)["coarse"])
            self._sections[pid] = got
        return got[1]

    def frame(self, path):
        """(pid, {follower: {part: metrics}}, {follower: (bar, position)}, info)"""
        z = np.load(path)
        pid = path.stem.replace("__", "/")
        notes = self.notes(pid)
        coarse = self.coarse(pid, z["times"])
        per = {"overall": take_metrics(z, notes)}
        for kind in COARSE_KINDS:
            if (coarse == kind).any():
                per[kind] = take_metrics(z, notes, coarse == kind)
        names = [str(v) for v in z["variants"]]
        values = {v: {part: m[v] for part, m in per.items()} for v in names}
        arrays = {v: (z["predicted_bar"][k], z["predicted_position"][k]) for k, v in enumerate(names)}
        info = json.loads(str(z["info"])) if "info" in z.files else {}
        return pid, values, arrays, info


def load_runs(loader, runs, expect_params=None):
    """{pid: {follower: {part: metrics}}}, {pid: {follower: arrays}}, problems. A follower of a take found in two runs
    must be bit-identical in both. ``expect_params``: a function(run, pid) -> the melody tables' file name the frame
    must have used."""
    values, arrays, problems = {}, {}, []
    wrong = {}  # (run, follower) -> [count, an example]: tables checks, summed so one bad run is one line
    for run in runs:
        files = [f for f in sorted((Path(run) / "frames").glob("*.npz")) if not f.stem.endswith(".tmp")]
        if not files:
            problems.append(f"{run}: no frames")
        for f in files:
            pid, v, a, info = loader.frame(f)
            for follower, numbers in v.items():
                if follower in values.get(pid, {}):
                    old = arrays[pid][follower]
                    if not all(np.array_equal(x, y) for x, y in zip(old, a[follower])):
                        problems.append(f"{pid} {follower}: two runs differ")
                    continue
                values.setdefault(pid, {})[follower] = numbers
                arrays.setdefault(pid, {})[follower] = a[follower]
                used = info.get(follower, {}).get("melody_v2", {}).get("params_file")
                if expect_params is not None and used is not None:
                    want = expect_params(run, pid)
                    if not used.endswith(want):
                        w = wrong.setdefault((str(run), follower), [0, f"{pid}: {used}, expected .../{want}"])
                        w[0] += 1
                elif expect_params is not None and used is None and "melody_v2" in json.dumps(info.get(follower, {})):
                    w = wrong.setdefault((str(run), follower), [0, f"{pid}: no params_file in info"])
                    w[0] += 1
    problems += [f"{run} {follower}: wrong melody tables on {n} take(s), e.g. {example}"
                 for (run, follower), (n, example) in wrong.items()]
    return values, arrays, problems


# ---- tables ---------------------------------------------------------------------------------------------------------

def keyed(rows, method, part="overall", metric="bar", protocols=("sync", "async")):
    """{(protocol/song, take): value} as metrics.group, for metrics.song_test."""
    out = {}
    for pid, row in rows.items():
        p, s, t = pid.split("/")
        if p in protocols and method in row and part in row[method]:
            out[(f"{p}/{s}", t)] = row[method][part][metric]
    return out


def mean(d):
    x = [v for v in d.values() if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else float("nan")


def stat_row(rows, method, part="overall", protocols=("sync", "async")):
    out = {}
    for m in METRICS:
        d = keyed(rows, method, part, m, protocols)
        out[m] = int(sum(bool(x) for x in d.values())) if m == "lost" else mean(d)
    out["takes"] = len(keyed(rows, method, part, "bar", protocols))
    return out


def paired(rows, method, part="overall", metric="bar", protocols=("sync", "async")):
    d, p, up, down, n = song_test(keyed(rows, method, part, metric, protocols),
                                  keyed(rows, BASE, part, metric, protocols))
    return {"delta": d, "p": p, "up": up, "down": down, "songs": n}


def fmt(x, digits=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def sign(x, digits=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{digits}f}"


def main_table(rows, methods, names, group="all"):
    protocols = GROUPS[group]
    lines = [f"| method | weights h / r / m | bar | beat | off | ms | lost | Δ bar vs B5+v2 | p | songs +/− "
             f"| Δ beat | p | Δ ms | p |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for method in methods:
        s = stat_row(rows, method, "overall", protocols)
        pb, pbeat, pms = (paired(rows, method, "overall", m, protocols) for m in ("bar", "beat", "ms"))
        out[method] = {**s, "paired_bar": pb, "paired_beat": pbeat, "paired_ms": pms}
        base = method == BASE
        lines.append(f"| {method} | {names.get(method, '')} | {fmt(s['bar'])} | {fmt(s['beat'])} | {fmt(s['off'])} | "
                     f"{fmt(s['ms'], 0)} | {s['lost']} | "
                     + (" — | — | — | — | — | — | — |" if base else
                        f"{sign(pb['delta'])} | {pb['p']:.2g} | {pb['up']}/{pb['down']} | {sign(pbeat['delta'])} | "
                        f"{pbeat['p']:.2g} | {sign(pms['delta'], 1)} | {pms['p']:.2g} |"))
    return "\n".join(lines), out


def section_table(rows, methods, share):
    lines = ["| method | " + " | ".join(f"{k} ({share[k]:.0%})" for k in COARSE_KINDS) + " |",
             "|---|" + "---|" * len(COARSE_KINDS)]
    out = {}
    for method in methods:
        cells = []
        for k in COARSE_KINDS:
            m = mean(keyed(rows, method, k))
            if method == BASE:
                cells.append(f"**{fmt(m)}**")
                out.setdefault(method, {})[k] = {"bar": m}
                continue
            pb = paired(rows, method, k)
            out.setdefault(method, {})[k] = {"bar": m, **pb}
            cells.append(f"{fmt(m)} ({sign(pb['delta'])}, p {pb['p']:.2g}, {pb['up']}/{pb['down']})")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines), out


def lost_analysis(rows, methods):
    lost_base = sorted(pid for pid, r in rows.items() if r[BASE]["overall"]["lost"])
    lines = [f"B5+v2 loses {len(lost_base)} of {len(rows)} held-out takes"
             + (": " + ", ".join(lost_base) if lost_base else "") + ".", "",
             "| method | lost | lost by B5+v2 and this | rescued | newly lost | Δ bar on B5+v2's lost takes | "
             "Δ bar on the other takes | p (other takes, per song) | songs +/− |", "|---|---|---|---|---|---|---|---|---|"]
    out = {}
    rest = {pid: r for pid, r in rows.items() if pid not in set(lost_base)}
    for method in methods:
        lost = sorted(pid for pid, r in rows.items() if r[method]["overall"]["lost"])
        both = sorted(set(lost) & set(lost_base))
        rescued, new = sorted(set(lost_base) - set(lost)), sorted(set(lost) - set(lost_base))
        on_lost = mean({p: rows[p][method]["overall"]["bar"] - rows[p][BASE]["overall"]["bar"] for p in lost_base})
        on_rest = paired(rest, method)
        out[method] = {"lost": lost, "rescued": rescued, "newly_lost": new, "delta_on_base_lost": on_lost,
                       "rest": on_rest}
        if method == BASE:
            continue
        lines.append(f"| {method} | {len(lost)} | {len(both)} | {len(rescued)} | {len(new)} | {sign(on_lost)} | "
                     f"{sign(on_rest['delta'])} | {on_rest['p']:.2g} | {on_rest['up']}/{on_rest['down']} |")
    newly = {m: out[m]["newly_lost"] for m in methods if out[m]["newly_lost"]}
    if newly:
        lines += ["", "Newly lost (not lost by B5+v2): " + "; ".join(f"{m}: {', '.join(v)}" for m, v in newly.items())]
    return "\n".join(lines), out


# ---- main -----------------------------------------------------------------------------------------------------------

def parse_map(items, default, many):
    out = dict(default)
    for item in items:
        fold, _, runs = item.partition("=")
        out[int(fold)] = [Path(r) for r in runs.split(",")] if many else Path(runs)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samba", type=Path, required=True)
    parser.add_argument("--horns", default=None, help='the horn set the runs used (for "off"); see metrics.horn_set')
    parser.add_argument("--grid", nargs="*", default=[], help="F=RUN[,RUN...] (default: melody_evidence/runs/...)")
    parser.add_argument("--z", nargs="*", default=[], help="F=RUN")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="saved fold-0 held-out run whose followers must match bit for bit")
    parser.add_argument("--split-file", type=Path, default=cv_split.SPLIT_FILE)
    parser.add_argument("--no-notes", action="store_true", help='skip "off" (no takes to load)')
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    split = cv_split.load(args.split_file)
    folds = range(len(split["folds"]))
    grid_runs = parse_map(args.grid, DEFAULT_GRID, True)
    z_runs = parse_map(args.z, DEFAULT_Z, False)
    labels_ = list(grid())
    names = {"B5+v2": weights_text("B5+v2"), "1/0.5/0.5": weights_text(FIXED), "B5+v2z": "1 / 1 / 1, z-scored", "best fixed": "picked per fold", "best fixed 14": "picked per fold, 14 pre-set points",
             **{label: weights_text(label) for label in labels_}}

    takes = None
    if not args.no_notes:
        from .metrics import horn_set
        from .takes import load
        horn_set([r for f in folds for r in grid_runs[f]] + [z_runs[f] for f in folds], args.horns)
        takes = {d["performance_id"]: d for d, _ in load(args.samba)}
    loader = Loader(args.samba, takes)

    problems, checks = [], []
    picks, picks14, training_means, heldout = {}, {}, {}, {}
    preset = list(grid_points())
    zfiles = {}
    for f in folds:
        def expect(run, pid, f=f):
            return ("crepe_split/fit_train.json" if Path(run).name in ("hmmf_wgrid_train", "hmmf_wgrid_ext_train",
                                                                       "hmmf_zscore_whole_test", "hmmf_wgrid_test")
                    else f"crepe_cv5/fold{f}/fit_fold{f}.json")
        values, arrays, bad = load_runs(loader, grid_runs[f], expect)
        problems += [f"fold {f} grid: {b}" for b in bad]
        held, train = set(cv_split.heldout_takes(f, split)), set(cv_split.training_takes(f, split))
        for label in labels_:
            missing = sorted(p for p in held | train if label not in values.get(p, {}))
            if missing:
                problems.append(f"fold {f}: {label} missing on {len(missing)} takes, e.g. {missing[:2]}")
        extra = sorted(set(values) - held - train)
        if extra:
            problems.append(f"fold {f}: frames of unknown takes {extra[:3]}")
        means = {label: mean({p: values[p][label]["overall"]["bar"] for p in train if label in values.get(p, {})})
                 for label in labels_}
        training_means[f] = means
        picks[f] = max(labels_, key=lambda label: (np.nan_to_num(means[label], nan=-1), -labels_.index(label)))
        picks14[f] = max(preset, key=lambda label: (np.nan_to_num(means[label], nan=-1), -preset.index(label)))
        ties = [label for label in labels_ if label != picks[f] and means[label] == means[picks[f]]]
        if ties:
            checks.append(f"fold {f}: the pick {picks[f]} ties with {ties} (first in grid order kept)")

        zvalues, zarrays, zbad = load_runs(loader, [z_runs[f]], expect)
        problems += [f"fold {f} z: {b}" for b in zbad]
        same = sum(np.array_equal(zarrays[p][BASE][0], arrays[p][BASE][0])
                   and np.array_equal(zarrays[p][BASE][1], arrays[p][BASE][1]) for p in held
                   if BASE in zarrays.get(p, {}) and BASE in arrays.get(p, {}))
        checks.append(f"fold {f}: B5+v2 in the z run equals the grid run's on {same}/{len(held)} held-out takes")
        if same != len(held):
            problems.append(f"fold {f}: B5+v2 differs between the z run and the grid run")
        zfile = Path(z_runs[f]).parent / f"zscore_fold{f}.json"
        if zfile.exists():
            zfiles[f] = json.loads(zfile.read_text())["cues"]
        if f == 0 and args.reference.exists():
            ref_values, ref_arrays, _ = load_runs(loader, [args.reference])
            for follower in sorted({v for r in ref_arrays.values() for v in r}):
                ok = sum(all(np.array_equal(x, y) for x, y in zip(ref_arrays[p][follower], arrays[p][follower]))
                         for p in ref_arrays if follower in ref_arrays[p] and p in arrays and follower in arrays[p])
                checks.append(f"fold 0: {follower} equals the saved {args.reference.name} on {ok}/{len(ref_arrays)} "
                              f"takes")
                if ok != len(ref_arrays):
                    problems.append(f"fold 0: {follower} differs from {args.reference.name}")

        for p in sorted(held):
            if (p not in values or p not in zvalues or "B5+v2z" not in zvalues[p]
                    or any(label not in values[p] for label in labels_)):
                problems.append(f"fold {f}: held-out take {p} lacks a grid follower or the z run; left out")
                continue
            row = {"B5+v2": values[p][BASE], "best fixed": values[p][picks[f]],
                   "best fixed 14": values[p][picks14[f]], "1/0.5/0.5": values[p][FIXED],
                   "B5+v2z": zvalues[p]["B5+v2z"]}
            row.update({name: values[p][label] for name, label in SCALE})
            row.update({f"grid:{label}": values[p][label] for label in labels_})
            heldout[p] = {**row, "_fold": f, "_pick": picks[f], "_pick14": picks14[f]}

    rows = {p: {k: v for k, v in r.items() if not k.startswith("_")} for p, r in heldout.items()}
    n_songs = len({cv_split.song_of(p) for p in rows})
    out = [f"# Cross-validation tables ({len(rows)} held-out takes, {n_songs} songs; made by cv_report.py)", ""]
    if problems:
        out += ["## PROBLEMS", ""] + [f"- {p}" for p in problems] + [""]
    out += ["## Checks", ""] + [f"- {c}" for c in checks] + [""]

    # per-fold picks
    out += ["## Per-fold picks (training folds' mean bar accuracy, in-sample melody tables)", "",
            "| fold | songs (live / click) | pick | weights | its training bar | runner-up | B5+v2 training bar | "
            "pick among the 14 | held-out bar: B5+v2 | pick | pick 14 | 1/0.5/0.5 | B5+v2z | "
            "lost B5+v2 / pick / pick 14 / fixed / z |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    per_fold = {}
    for f in folds:
        g = split["folds"][f]
        fr = {p: r for p, r in rows.items() if heldout[p]["_fold"] == f}
        ranked = sorted(labels_, key=lambda label: -np.nan_to_num(training_means[f][label], nan=-1))
        bars = {m: mean({p: r[m]["overall"]["bar"] for p, r in fr.items()}) for m in MAIN}
        lost = {m: sum(r[m]["overall"]["lost"] for r in fr.values()) for m in MAIN}
        per_fold[f] = {"pick": picks[f], "pick14": picks14[f], "training_means": training_means[f],
                       "heldout_bar": bars, "lost": lost, "ranked": ranked[:5]}
        out.append(f"| {f} | {g['live_songs']} / {g['click_songs']} | {picks[f]} | {weights_text(picks[f])} | "
                   f"{fmt(training_means[f][picks[f]])} | {ranked[1]} ({weights_text(ranked[1])}) "
                   f"{fmt(training_means[f][ranked[1]])} | {fmt(training_means[f][BASE])} | "
                   f"{picks14[f]} ({weights_text(picks14[f])}) {fmt(training_means[f][picks14[f]])} | "
                   f"{fmt(bars['B5+v2'])} | {fmt(bars['best fixed'])} | {fmt(bars['best fixed 14'])} | "
                   f"{fmt(bars['1/0.5/0.5'])} | {fmt(bars['B5+v2z'])} | {lost['B5+v2']} / {lost['best fixed']} / "
                   f"{lost['best fixed 14']} / {lost['1/0.5/0.5']} / {lost['B5+v2z']} |")
    out.append("")
    out += ["Top 5 on the training folds, per fold: " + "; ".join(
        f"fold {f}: " + ", ".join(f"{label} {fmt(training_means[f][label])}" for label in per_fold[f]["ranked"])
        for f in folds), ""]

    dump = {"picks": picks, "picks14": picks14, "per_fold": per_fold, "problems": problems, "checks": checks, "zscore": zfiles}
    for group in GROUPS:
        text, numbers = main_table(rows, MAIN, names, group)
        out += [f"## Pooled held-out, {group} "
                f"({stat_row(rows, BASE, 'overall', GROUPS[group])['takes']} takes)", "", text, "",
                "1/0.5/0.5 was chosen on 11-30 on the official train songs = folds 1-4, so it is held out only on fold 0 "
                "(per-fold table); best fixed's 19 candidates include 5 added after seeing folds 1-4; best fixed 14 "
                "picks from the 14 points set before any result.", ""]
        dump[f"main_{group}"] = numbers
    text, numbers = main_table(rows, [m for m, _ in SCALE], {m: weights_text(lab) for m, lab in SCALE}, "all")
    out += ["## Overall-scale curve (B5+v2's balance, all weights times the factor), held out, all takes", "", text,
            ""]
    dump["scale_all"] = numbers
    for group in ("live", "click"):
        text, numbers = main_table(rows, [m for m, _ in SCALE], {m: weights_text(lab) for m, lab in SCALE}, group)
        out += [f"### Scale curve, {group}", "", text, ""]
        dump[f"scale_{group}"] = numbers

    counts = {k: 0 for k in COARSE_KINDS}
    for p in rows:
        z = loader._sections.get(p)
        if z is not None:
            for k in COARSE_KINDS:
                counts[k] += int((z[1] == k).sum())
    total = max(sum(counts.values()), 1)
    share = {k: counts[k] / total for k in COARSE_KINDS}
    for group in ("all",):
        text, numbers = section_table(rows, list(MAIN) + ["x1/2"], share)
        out += ["## By section, held out (bar accuracy; Δ vs B5+v2, per-song p, songs better/worse)", "", text, ""]
        dump["sections"] = numbers
    for group in ("live", "click"):
        sub = {p: r for p, r in rows.items() if p.split("/")[0] in GROUPS[group]}
        text, numbers = section_table(sub, list(MAIN), share)
        out += [f"### By section, {group}", "", text, ""]
        dump[f"sections_{group}"] = numbers

    text, numbers = lost_analysis(rows, list(MAIN) + [m for m, _ in SCALE if m != "x1"])
    out += ["## Lost takes (median error > 4 beats), held out", "", text, ""]
    dump["lost"] = numbers

    grid_rows = [f"grid:{label}" for label in labels_]
    text, numbers = main_table(rows, grid_rows, {f"grid:{label}": weights_text(label) for label in labels_}, "all")
    lines = text.split("\n")
    extra = [f"| grid point | mean training-fold bar ({len(folds)} folds) | held-out bar | optimism |", "|---|---|---|---|"]
    for label in labels_:
        tm = float(np.mean([training_means[f][label] for f in folds]))
        hb = numbers[f"grid:{label}"]["bar"]
        extra.append(f"| {label} ({weights_text(label)}) | {fmt(tm)} | {fmt(hb)} | {sign(tm - hb)} |")
    out += [f"## Every grid point, held out (all {len(rows)} takes)", "", *lines, "",
            "Training-fold scores (in-sample melody tables) against held-out:", "", *extra, ""]
    dump["grid_all"] = numbers
    if zfiles:
        out += ["## Fitted z-score per fold (base max: mean / std)", "",
                "| fold | harmony | rhythm | melody v2 |", "|---|---|---|---|"]
        for f, cues in sorted(zfiles.items()):
            out.append(f"| {f} | " + " | ".join(f"{cues[c]['max']['mean']:+.3f} / {cues[c]['max']['std']:.3f}"
                                                 for c in ("harmony", "rhythm", "melody_v2")) + " |")
        out.append("")
    dump["per_take"] = {p: {k: v for k, v in r.items()} for p, r in heldout.items()}
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(dump, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    if problems:
        raise SystemExit(f"{len(problems)} problem(s), see above")


if __name__ == "__main__":
    main()
