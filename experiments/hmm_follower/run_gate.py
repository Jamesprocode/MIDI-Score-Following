"""Runner for the melody solo gate (gate.py, 11-18): B5+v2 with melody's weight switched per update. Whole takes only.

Followers (all are B5+v2: harmony 1, rhythm 1, melody v2 0.5, scaling "max"; only melody's weight per update differs):
  B5+v2          no gate (the baseline; frames bit-identical to run.py's B5+v2)
  gate_oracle    melody 0 where the true section is a solo                       (gate.py: oracle)
  gate_live      melody 0 when the previous update's place estimate is in a solo chorus   (live)
  gate_live_m1   as gate_live, melody back on 1 bar before the estimated start of a head   (live+m, m = 1)

The follower steps one update at a time (hmm.Follower.step with per-update weights), since the live gate depends on
the follower's own estimate. With no gate this is hmm.follow exactly (the same weights, the same order).

Frames: run.py's layout (metrics.py reads them), plus ``melody_on`` (followers x checks: was melody on at the update
of each check) and ``oracle_on`` (checks: would the oracle gate have it on), to count how often a gate is wrong.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.run_gate --out RUN \\
      --samba "../Dataset/SAMBA dataset" --horns ../Dataset/horn_sets/crepe_all \\
      --checkpoint yamaha_timing/runs/lakh_r3b/best_model.pt --melody-params melody_evidence/params/crepe_split \\
      --split test --workers 10 --shard 0 2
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
from .followers import FOLLOWERS, Inputs, Resources, build
from .gate import LiveGate, bar_form, bar_gate, oracle_gate
from .hmm import KEYS, Follower, bar_indices
from .run import check_record, commit, init_worker, shard

BASE = "B5+v2"
GATED = "melody_v2"
VARIANTS = {"B5+v2": ("none", 0), "gate_oracle": ("oracle", 0), "gate_live": ("live", 0),
            "gate_live_m1": ("live", 1)}


def follow_gated(times, cues, score_end_beats, bar_starts_beats, initial_bpm, *, start_time, config, gate,
                 oracle_on=None, live=None):
    """hmm.follow, one update at a time, with the gated cue's weight set per update. ``gate``: "none", "oracle"
    (``oracle_on`` per update) or "live" (``live``: a LiveGate on the previous estimate)."""
    follower = Follower(cues, score_end_beats, initial_bpm, start_time=start_time, config=config)
    normal = np.array([p.weight for p in follower.cues], dtype=float)
    k = [i for i, p in enumerate(follower.cues) if p.cue.name == "melody"]
    if len(k) != 1:
        raise ValueError("the gate needs exactly one melody cue")
    k = k[0]
    out = {key: np.empty(len(times)) for key in KEYS}
    out["melody_on"] = np.ones(len(times), bool)
    previous = 0.  # the start place (follow's start_position default)
    for frame, now in enumerate(times):
        on = True if gate == "none" else bool(oracle_on[frame]) if gate == "oracle" else live(previous)
        weights = normal.copy()
        if not on:
            weights[k] = 0.
        estimate = follower.step(now, weights)
        out["melody_on"][frame] = on
        for key in KEYS:
            out[key][frame] = estimate[key]
        previous = estimate["position_beats"]
    out["bar_index"] = bar_indices(out["position_beats"], bar_starts_beats, score_end_beats)
    return out


def run_one(data, take, label, samba, resources):
    sample = T.check_frames(data)
    check_times = data["times"][sample]
    times = T.update_times(data)
    cues, config, info = build(FOLLOWERS[BASE], Inputs(data, take, times, Path(samba), resources))
    gate, margin = VARIANTS[label]
    kinds, bars = bar_form(samba, data)
    oracle_on = oracle_gate(samba, data, times)
    live = LiveGate(bar_gate(kinds, margin), bars)
    out = follow_gated(times, cues, data["chord_ends_beats"][-1], data["bar_starts_beats"], T.played_bpm(data),
                       start_time=data["start_time"], config=config, gate=gate, oracle_on=oracle_on, live=live)
    at = T.update_index(times, check_times)
    info = {**info, "gate": {"gate": gate, "margin_bars": margin, "solo_bars": int((~bar_gate(kinds)).sum()),
                             "bars": len(bars)}}
    return {"performance_id": data["performance_id"], "label": label, "keep": sample, "bar": out["bar_index"][at],
            "position": out["position_beats"][at], "melody_on": out["melody_on"][at], "oracle_on": oracle_on[at],
            "info": info}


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
                        melody_on=np.array([parts[v]["melody_on"] for v in labels]), oracle_on=first["oracle_on"],
                        role=role, kind=kind, info=json.dumps({v: parts[v]["info"] for v in labels}))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--samba", type=Path, required=True)
    parser.add_argument("--horns", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--melody-params", required=True)
    parser.add_argument("--lead-sheets", default="")
    parser.add_argument("--protocols", nargs="+", choices=("sync", "async"), default=["sync", "async"])
    parser.add_argument("--split", choices=("all", "train", "test"), default="test")
    parser.add_argument("--takes", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    args = parser.parse_args()

    resources = Resources(*(str(Path(p).resolve()) if p else "" for p in
                            (args.checkpoint, args.melody_params, args.lead_sheets, "")))
    horns = T.use_horns(args.horns)
    import torch  # noqa: F401
    labels = list(args.variants)
    record = {"mode": "whole", "runner": "run_gate",
              "followers": {v: {**FOLLOWERS[BASE].record(), "gate": dict(zip(("gate", "margin_bars"), VARIANTS[v])),
                                "gated_cue": GATED} for v in labels},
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
    print(json.dumps({"takes": len(takes), "skipped_done": len(done), "variants": labels, "workers": args.workers,
                      "shard": [k, n], "horns": horns}), flush=True)
    if not takes:
        return
    by_id = {d["performance_id"]: d for d, _ in takes}
    pending = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(resources, True)) as pool:
        jobs = [pool.submit(run_one, data, take, label, args.samba, resources) for data, take in takes
                for label in labels]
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
