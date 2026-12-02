"""What the cross-validation (cv_split.py) fits per fold, on the other four folds only: the melody v2 tables and the
global per-cue z-score. (The third fitted thing, the best fixed weights, is picked from follower runs by
cv_report.py.) Rhythm (the timing network, trained on Lakh) and harmony (fixed triad templates) fit nothing on SAMBA.

melody   melody v2's note-HMM tables, exactly as the 11-04 crepe_split fit (melody_evidence/fit_note_hmm_split.py):
         note_hmm.fit with its defaults (6 Viterbi passes, add-one counts) on the heads of every take of the training
         folds, live and click together, horns from the CREPE horn set, lead sheets from JazzSAMBA-MIDI. Fold 0's
         training folds are the 60 official train songs, so its fit must equal crepe_split/fit_train.json
         (--compare). Writes OUT/fold{F}/fit_fold{F}.json and OUT/fold{F}/assign.json, which sends every song to that
         one file (note_hmm.NoteHMMEvidence reads it): a follower run with fold F's folder scores fold F's takes
         held out, and the other folds' takes in-sample (as the official train grid was, with crepe_split).
         Each fit took ~35 s on the Mac on 11-04 (fit_split.log), so this runs locally.

zscore   each cue's pooled mean and std, exactly as fit_scaling.py did for the 11-13 run (its ``pooled``, same pool,
         same file order), over the training folds' takes only. Harmony and rhythm come from the check_cue runs on
         all 152 takes (they fit nothing, so any fold can reuse them); melody v2's from a check_cue run with fold F's
         tables (run_cv.py makes it on ICE). Same file layout as fit_scaling.py's, so scaling.resolve reads it. Fold
         0 from the 11-10 check_cue runs must equal params/zscore_train.json.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.cv_fit melody --samba "../Dataset/SAMBA dataset" \\
      --horns ../Dataset/horn_sets/crepe_all --lead-sheets ../Dataset/JazzSAMBA-MIDI \\
      --out melody_evidence/params/crepe_cv5 --compare melody_evidence/params/crepe_split/fit_train.json
  yamaha_timing/.venv/bin/python -m hmm_follower.cv_fit zscore --fold 0 --out /tmp/z0.json \\
      harmony=melody_evidence/runs/hmmf_check_harmony rhythm=melody_evidence/runs/hmmf_check_rhythm \\
      melody_v2=melody_evidence/runs/hmmf_check_melody_v2 --compare hmm_follower/params/zscore_train.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from . import cv_split
from .fit_scaling import pooled

ITERATIONS = 6  # note_hmm.fit's default, as fit_note_hmm_split.py


# ---- melody v2 tables -------------------------------------------------------------------------------------------

def _fit_fold(fold, training, samba, horns, lead_sheets, iterations):
    """One fold's tables, in a fresh process (the horn set is read at import)."""
    from . import takes as T
    T.use_horns(horns)
    from . import legacy  # noqa: F401
    import note_hmm
    takes = [(d, None) for d, _ in T.load(samba, ("sync", "async"), "all", training)]
    lines = []
    params = note_hmm.fit(takes, samba, lead_sheets, iterations, log=lines.append)
    return fold, len(takes), params, lines


def fit_melody(samba, horns, lead_sheets, out, folds, workers, split, iterations=ITERATIONS):
    jobs = {f: cv_split.training_takes(f, split) for f in folds}
    songs = sorted(split["fold_of_song"])
    with ProcessPoolExecutor(max(1, min(workers, len(jobs)))) as pool:
        futures = [pool.submit(_fit_fold, f, t, str(samba), horns, str(lead_sheets), iterations)
                   for f, t in jobs.items()]
        for future in futures:
            fold, n, params, lines = future.result()
            if n != len(jobs[fold]):
                raise SystemExit(f"fold {fold}: loaded {n} of {len(jobs[fold])} training takes")
            folder = Path(out) / f"fold{fold}"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"fit_fold{fold}.json"
            (folder / name).write_text(json.dumps(params, indent=1))
            (folder / "assign.json").write_text(json.dumps({s: name for s in songs}, indent=1))
            (folder / "fit_info.json").write_text(json.dumps(
                {"fold": fold, "fitted_on": f"the {n} takes of the other folds (cv5_split.json)",
                 "training_takes": jobs[fold], "iterations": iterations, "horns": Path(horns).name,
                 "lead_sheets": Path(lead_sheets).name, "how": "note_hmm.fit, as fit_note_hmm_split.py"}, indent=1))
            print(f"== fold {fold}: {n} training takes\n" + "\n".join(lines), flush=True)
            print(json.dumps(params["measured"]), flush=True)


def same(a, b, path=""):
    """Where two parsed JSON values differ (exact), as a list of paths."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [p for k in sorted(set(a) | set(b)) for p in (same(a.get(k), b.get(k), f"{path}/{k}")
                                                             if k in a and k in b else [f"{path}/{k} (missing)"])]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} (length)"]
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in same(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


# ---- the per-cue z-score ----------------------------------------------------------------------------------------

def checks(run, takes, partial=False):
    """fit_scaling.checks over the given take ids instead of a split: the run's per-check numbers, files in sorted
    order (so the sums match fit_scaling.py's to the last bit)."""
    files = [f for f in sorted((Path(run) / "frames").glob("*.npz"))
             if not f.stem.endswith(".tmp") and f.stem.replace("__", "/") in set(takes)]
    if len(files) != len(set(takes)) and not partial:
        found = {f.stem.replace("__", "/") for f in files}
        raise SystemExit(f"{run} lacks {len(set(takes) - found)} of the {len(set(takes))} takes, e.g. "
                         f"{sorted(set(takes) - found)[:3]}")
    if not files:
        raise SystemExit(f"no frames of these takes in {run}")
    zs = [np.load(f) for f in files]
    return {k: np.concatenate([z[k] for z in zs]) for k in ("fired", "mean", "std", "max")}, len(files)


def fit_zscore(runs, fold, split, partial=False):
    takes = cv_split.training_takes(fold, split)
    cues, sources = {}, {}
    for cue, run in runs.items():
        p, n = checks(run, takes, partial)
        cues[cue] = {base: pooled(p, base) for base in ("max", "raw", "within")}
        record = json.loads((Path(run) / "run.json").read_text())
        sources[cue] = {"run": str(run), "run_commit": record.get("commit"), "run_split": record.get("split"),
                        "run_melody_params": record.get("resources", {}).get("melody_params"),
                        "bpm_hint": record.get("hint"), "takes": n, "checks": int(len(p["fired"])),
                        "checks_fired": int(p["fired"].astype(bool).sum())}
    return {"what": "per-cue mean and std of every score, for scaling.py's z (base max), zraw (base raw) and zw "
                    "(base within)",
            "split": f"cv5 fold {fold}: the training folds (every fold but {fold})", "fold": fold,
            "pool": "every chart place at every check where the cue fired; each check counts the same",
            "cues": cues, "sources": sources, "partial": bool(partial)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    m = sub.add_parser("melody")
    m.add_argument("--samba", type=Path, required=True)
    m.add_argument("--horns", required=True)
    m.add_argument("--lead-sheets", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--folds", type=int, nargs="+", default=list(range(cv_split.FOLDS)))
    m.add_argument("--workers", type=int, default=5)
    m.add_argument("--compare", type=Path, default=None, help="fold 0's fit must equal this file (crepe_split)")
    z = sub.add_parser("zscore")
    z.add_argument("runs", nargs="+", help="cue=check_cue run folder")
    z.add_argument("--fold", type=int, required=True)
    z.add_argument("--out", type=Path, required=True)
    z.add_argument("--compare", type=Path, default=None, help="the fit must equal this file's numbers (fold 0)")
    z.add_argument("--partial", action="store_true", help="allow missing takes (smoke tests only)")
    for p in (m, z):
        p.add_argument("--split-file", type=Path, default=cv_split.SPLIT_FILE)
    args = parser.parse_args()
    split = cv_split.load(args.split_file)

    if args.what == "melody":
        fit_melody(args.samba, args.horns, args.lead_sheets, args.out, args.folds, args.workers, split)
        if args.compare is not None and 0 in args.folds:
            diff = same(json.loads((args.out / "fold0" / "fit_fold0.json").read_text()),
                        json.loads(args.compare.read_text()))
            print(f"fold 0 vs {args.compare}: " + ("IDENTICAL" if not diff else f"DIFFER at {diff[:10]}"))
            if diff:
                raise SystemExit(1)
        return

    result = fit_zscore(dict(r.split("=", 1) for r in args.runs), args.fold, split, args.partial)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for cue, numbers in result["cues"].items():
        print(f"{cue:10s} " + "   ".join(f"{b}: mean {v['mean']:+.4f} std {v['std']:.4f}" for b, v in numbers.items())
              + f"   ({result['sources'][cue]['takes']} takes)")
    if args.compare is not None:
        diff = same(result["cues"], json.loads(args.compare.read_text())["cues"])
        print(f"vs {args.compare}: " + ("IDENTICAL" if not diff else f"DIFFER at {diff[:10]}"))
        if diff:
            raise SystemExit(1)
    print(args.out)


if __name__ == "__main__":
    main()
