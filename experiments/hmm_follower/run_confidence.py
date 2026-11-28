"""Runner for per-cue sureness weighting (confidence.py, 11-23): B5+v2 with each cue's weight set at every update
from that cue's sureness. Whole takes only.

Followers (all are B5+v2: harmony 1, rhythm 1, melody v2 0.5, scaling "max"; only the weights per update differ):
  fixed                      f = 1: B5+v2 itself (the frames match run.py's B5+v2)
  linear_a<a>                f = max(0, 1 + a z)
  relu_t<t>                  f = max(0, z - t) / its training mean
  sigmoid_a<a>_b<b>          f = 2 sigma(a (z - b))
  --followers grid           fixed and every point of confidence.GRIDS (13 followers)

Frames: run.py's layout (metrics.py reads them), plus ``z`` and ``w`` (followers x checks x cues: each cue's
sureness z and weight at the update of each check; NaN where the cue was silent) and ``cues`` (the cue names).

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.run_confidence --out RUN \\
      --samba "../Dataset/SAMBA dataset" --horns ../Dataset/horn_sets/crepe_all \\
      --checkpoint yamaha_timing/runs/lakh_r3b/best_model.pt --melody-params melody_evidence/params/crepe_split \\
      --sureness-params hmm_follower/params/sureness_z_train.json --split train --followers grid --workers 10 \\
      --shard 0 8
"""
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np

from . import takes as T
from .confidence import BASE, GRIDS, Curve, curves_for, follow_sureness, label, z_fit_of
from .followers import FOLLOWERS, Inputs, Resources, build
from .run import check_record, commit, init_worker, shard

FOLLOWER = "B5+v2"
NAMES = list(BASE)


def catalogue():
    """label -> (curve, params)."""
    out = {"fixed": ("fixed", {})}
    for curve, grid in GRIDS.items():
        for params in grid:
            out[label(curve, params)] = (curve, params)
    return out


def run_one(data, take, name, samba, resources, params_file):
    sample = T.check_frames(data)
    check_times = data["times"][sample]
    times = T.update_times(data)
    spec = FOLLOWERS[FOLLOWER]
    if list(spec.cues) != NAMES or [spec.cues[c] for c in NAMES] != [BASE[c] for c in NAMES]:
        raise RuntimeError("B5+v2 is no longer harmony 1, rhythm 1, melody_v2 0.5")
    cues, config, info = build(spec, Inputs(data, take, times, Path(samba), resources))
    curve, params = catalogue()[name]
    curves = [Curve("fixed", {})] * len(NAMES) if curve == "fixed" else curves_for(params_file, curve, params, NAMES)
    out = follow_sureness(times, cues, NAMES, data["chord_ends_beats"][-1], data["bar_starts_beats"],
                          T.played_bpm(data), start_time=data["start_time"], config=config,
                          z_fit=z_fit_of(params_file), curves=curves)
    at = T.update_index(times, check_times)
    info = {**info, "sureness": {"curve": curve, "params": params,
                                 "relu_mean": [c.relu_mean for c in curves]}}
    return {"performance_id": data["performance_id"], "label": name, "keep": sample, "bar": out["bar_index"][at],
            "position": out["position_beats"][at], "z": out["z"][at], "w": out["w"][at], "info": info}


def save_take(folder, data, samba, labels, parts):
    first = parts[labels[0]]
    keep = first["keep"]
    times = data["times"][keep]
    role, kind = T.labels(samba, data["performance_id"], times)
    path = folder / f"{data['performance_id'].replace('/', '__')}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, times=times, variants=np.array(labels), truth_bar=data["truth_bar_index"][keep],
                        truth_position=data["truth_position_beats"][keep],
                        predicted_bar=np.array([parts[v]["bar"] for v in labels]),
                        predicted_position=np.array([parts[v]["position"] for v in labels]),
                        z=np.array([parts[v]["z"] for v in labels]), w=np.array([parts[v]["w"] for v in labels]),
                        cues=np.array(NAMES), role=role, kind=kind,
                        info=json.dumps({v: parts[v]["info"] for v in labels}))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--followers", nargs="+", required=True, help="labels (see above) or 'grid'")
    parser.add_argument("--sureness-params", type=Path, required=True, help="confidence.py's fitted file")
    parser.add_argument("--samba", type=Path, required=True)
    parser.add_argument("--horns", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--melody-params", required=True)
    parser.add_argument("--lead-sheets", default="")
    parser.add_argument("--protocols", nargs="+", choices=("sync", "async"), default=["sync", "async"])
    parser.add_argument("--split", choices=("all", "train", "test"), required=True)
    parser.add_argument("--takes", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    args = parser.parse_args()

    known = catalogue()
    labels = list(known) if args.followers == ["grid"] else list(args.followers)
    unknown = [v for v in labels if v not in known]
    if unknown or len(set(labels)) != len(labels):
        raise SystemExit(f"unknown or repeated followers {unknown}; known: {list(known)}")
    params_file = str(args.sureness_params.resolve())
    z_fit_of(params_file)  # a bad file is refused before any work
    for v in labels:
        if known[v][0] != "fixed":
            curves_for(params_file, *known[v], NAMES)
    resources = Resources(*(str(Path(p).resolve()) if p else "" for p in
                            (args.checkpoint, args.melody_params, args.lead_sheets, "")))
    horns = T.use_horns(args.horns)
    import torch  # noqa: F401
    record = {"mode": "whole", "runner": "run_confidence",
              "followers": {v: {**FOLLOWERS[FOLLOWER].record(), "sureness": dict(zip(("curve", "params"), known[v]))}
                            for v in labels},
              "sureness_params": params_file,
              "sureness_fit": {c: list(m) for c, m in z_fit_of(params_file).items()},
              "horns": horns, "resources": asdict(resources), "split": args.split,
              "protocols": sorted(args.protocols), "takes": sorted(args.takes), "samba": str(args.samba.resolve()),
              **commit(), "started": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
              "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
              "steps": {"update_s": T.STEP, "check_every_data_frames": T.CHECK_EVERY}}
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    k, n = args.shard
    check_record(args.out / f"run_s{k}.json", record)

    takes = shard(T.load(args.samba, args.protocols, args.split, args.takes), k, n, "whole")
    done = {f.stem.replace("__", "/") for f in frames.glob("*.npz") if not f.stem.endswith(".tmp")}
    takes = sorted((t for t in takes if t[0]["performance_id"] not in done), key=lambda t: -len(t[0]["times"]))
    print(json.dumps({"takes": len(takes), "skipped_done": len(done), "followers": labels, "workers": args.workers,
                      "shard": [k, n], "horns": horns}), flush=True)
    if not takes:
        return
    by_id = {d["performance_id"]: d for d, _ in takes}
    pending = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(resources, True)) as pool:
        jobs = [pool.submit(run_one, data, take, v, args.samba, resources, params_file) for data, take in takes
                for v in labels]
        for count, job in enumerate(as_completed(jobs), 1):
            r = job.result()
            parts = pending.setdefault(r["performance_id"], {})
            parts[r["label"]] = r
            if len(parts) == len(labels):
                save_take(frames, by_id[r["performance_id"]], args.samba, labels, parts)
                pending.pop(r["performance_id"])
                print(json.dumps({"done_take": r["performance_id"], "tasks_done": count, "of": len(jobs)}),
                      flush=True)


if __name__ == "__main__":
    main()
