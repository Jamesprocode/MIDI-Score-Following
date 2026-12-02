"""Driver for the cross-validation runs (cv_split.py), one ICE job per call. It only chooses, per fold, which fitted
files and which takes the existing runners get; the followers are run.py's and the cue checks check_cue.py's,
unchanged.

  grid     the 19 fixed-weight followers of the 11-30 weight grid (weight_grid.py's 12 grid points and 2 scale checks,
           plus the 5 extension points of RESULTS_weight_grid_2026-11-30.md, same labels and weights), run by run.py
           with fold F's melody tables (melody_evidence/params/crepe_cv5/foldF, cv_fit.py). A follower's output on a
           take depends on the melody tables only (harmony and rhythm fit nothing on SAMBA), so one run with fold F's
           tables gives both what fold F's pick is chosen on (the other folds' takes, in-sample for these tables, as
           the official train grid was) and fold F's held-out scores.
             --part all       every take (folds 1-4)
             --part heldout   fold F's takes only (fold 0: its training side is the 11-30 train grid, already run with
                              the same tables, crepe_split)
  zscore   the global per-cue z-score (B5+v2z), fitted on the training folds only, in three steps:
             1. check_cue.py, melody v2 with fold F's tables, on the training folds' takes (in-sample for the
                tables, as the 11-10 check_cue run that the 11-13 fit used)
             2. cv_fit.py zscore: harmony and rhythm from the given check_cue runs on all takes (they fit nothing),
                melody v2 from step 1, over the training folds' takes -> OUT/zscore_foldF.json
             3. run.py: B5+v2z with that file, and B5+v2 (a check: it must equal the grid run's B5+v2 bit for bit),
                on fold F's takes

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.run_cv grid --fold 1 --out RUN \\
      --samba "../Dataset/SAMBA dataset" --horns ../Dataset/horn_sets/crepe_all \\
      --checkpoint yamaha_timing/runs/lakh_r3b/best_model.pt --lead-sheets ../Dataset/JazzSAMBA-MIDI --shard 0 10
  ... run_cv zscore --fold 1 --out RUN ... --check-runs harmony=RUN_H rhythm=RUN_R

--only ID ... restricts every step to those takes (smoke tests; the z fit is then partial). --dry-run prints the
commands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from . import cv_split
from .weight_grid import grid_points, written

EXPERIMENTS = Path(__file__).resolve().parents[1]
MELODY_ROOT = EXPERIMENTS / "melody_evidence" / "params" / "crepe_cv5"

# the 11-30 extension (RESULTS_weight_grid_2026-11-30.md; ICE runs wgx_s*), harmony / rhythm / melody v2
EXTENSION = {"s0.25": (.25, .25, .125), "s0.125": (.125, .125, .0625), "s0.5_h2_m1": (1., .5, .5),
             "s0.5_h2_m0.5": (1., .5, .25), "s0.5_m1": (.5, .5, .5)}
Z_FOLLOWERS = ("B5+v2", "B5+v2z")


def grid():
    """{label: (harmony, rhythm, melody v2)}: the 19 points, in the 11-30 runs' order and labels."""
    points = dict(grid_points())
    points.update(EXTENSION)
    return points


def grid_followers():
    return [written(k, w) for k, w in grid().items()]


def melody_params(fold, root=MELODY_ROOT):
    folder = Path(root) / f"fold{fold}"
    if not (folder / "assign.json").exists():
        raise SystemExit(f"no fitted tables for fold {fold} in {folder} (cv_fit.py melody)")
    return folder


def _restrict(takes, only):
    return [t for t in takes if t in set(only)] if only else list(takes)


def _run(command, dry):
    print("$ " + " ".join(shlex.quote(str(c)) for c in command), flush=True)
    if not dry:
        subprocess.run([str(c) for c in command], check=True, cwd=EXPERIMENTS)


def _common(args):
    return ["--samba", args.samba, "--horns", args.horns, "--lead-sheets", args.lead_sheets,
            "--melody-params", melody_params(args.fold, args.melody_root)]


def grid_commands(args, split):
    followers = args.followers or grid_followers()
    command = [sys.executable, "-m", "hmm_follower.run", "--mode", "whole", "--out", args.out,
               "--followers", *followers, *_common(args), "--checkpoint", args.checkpoint,
               "--workers", args.workers, "--shard", *args.shard]
    takes = None
    if args.part == "heldout":
        takes = _restrict(cv_split.heldout_takes(args.fold, split), args.only)
    elif args.only:
        takes = list(args.only)
    if takes is not None:
        if not takes:
            raise SystemExit("no takes left")
        command += ["--takes", *takes]
    return [command]


def zscore_commands(args, split):
    out = Path(args.out)
    training = _restrict(cv_split.training_takes(args.fold, split), args.only)
    heldout = _restrict(cv_split.heldout_takes(args.fold, split), args.only)
    if not training or not heldout:
        raise SystemExit("--only leaves no training or no held-out take")
    zfile = out / f"zscore_fold{args.fold}.json"
    runs = dict(r.split("=", 1) for r in args.check_runs)
    if set(runs) != {"harmony", "rhythm"}:
        raise SystemExit("--check-runs harmony=RUN rhythm=RUN (check_cue runs on all takes)")
    check = [sys.executable, "-m", "hmm_follower.check_cue", "--cue", "melody_v2", "--out", out / "check_melody_v2",
             *_common(args), "--workers", args.workers, "--takes", *training]
    fit = [sys.executable, "-m", "hmm_follower.cv_fit", "zscore", "--fold", args.fold, "--out", zfile,
           "--split-file", args.split_file, f"harmony={runs['harmony']}", f"rhythm={runs['rhythm']}",
           f"melody_v2={out / 'check_melody_v2'}", *(["--partial"] if args.only else [])]
    follow = [sys.executable, "-m", "hmm_follower.run", "--mode", "whole", "--out", out / "follow",
              "--followers", *Z_FOLLOWERS, *_common(args), "--checkpoint", args.checkpoint,
              "--scaling-params", zfile, "--workers", args.workers, "--takes", *heldout]
    return [check, fit, follow]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("grid", "zscore"))
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samba", type=Path, required=True)
    parser.add_argument("--horns", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--lead-sheets", required=True)
    parser.add_argument("--part", choices=("all", "heldout"), default="all", help="grid: which takes")
    parser.add_argument("--followers", nargs="*", default=None, help="grid: instead of the 19 (smoke tests)")
    parser.add_argument("--check-runs", nargs="*", default=[], help="zscore: harmony=RUN rhythm=RUN")
    parser.add_argument("--melody-root", type=Path, default=MELODY_ROOT)
    parser.add_argument("--split-file", type=Path, default=cv_split.SPLIT_FILE)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    parser.add_argument("--only", nargs="*", default=[], help="restrict to these take ids (smoke tests)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    # absolute paths: the runners are started from experiments/, whatever the caller's folder
    args.out, args.samba, args.split_file = args.out.resolve(), args.samba.resolve(), args.split_file.resolve()
    args.checkpoint, args.lead_sheets = str(Path(args.checkpoint).resolve()), str(Path(args.lead_sheets).resolve())
    args.horns = args.horns if args.horns == "raw" else str(Path(args.horns).resolve())
    args.check_runs = [f"{c}={Path(r).resolve()}" for c, _, r in (x.partition("=") for x in args.check_runs)]
    split = cv_split.load(args.split_file)
    if not 0 <= args.fold < len(split["folds"]):
        raise SystemExit(f"fold {args.fold}: the split has {len(split['folds'])} folds")
    commands = grid_commands(args, split) if args.what == "grid" else zscore_commands(args, split)
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        record = {"what": args.what, "fold": args.fold, "part": args.part if args.what == "grid" else None,
                  "melody_params": str(melody_params(args.fold, args.melody_root)),
                  "split_file": str(args.split_file), "seed": split["seed"], "only": args.only,
                  "followers": (args.followers or list(grid())) if args.what == "grid" else list(Z_FOLLOWERS),
                  "shard": list(args.shard), "commands": [[str(c) for c in cmd] for cmd in commands]}
        name = f"cv_s{args.shard[0]}.json" if args.what == "grid" else "cv.json"
        (args.out / name).write_text(json.dumps(record, indent=1))
    for command in commands:
        _run(command, args.dry_run)


if __name__ == "__main__":
    main()
