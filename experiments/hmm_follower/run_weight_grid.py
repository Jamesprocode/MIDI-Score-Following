"""Runner for section-rule followers (weight_grid.py): harmony, rhythm and melody v2 with weights that change with the
section the follower is in. Whole takes only. (The fixed-weight grid itself runs with run.py; see weight_grid.py.)

A follower is LABEL=RULE@SOURCE:
  RULE    kind=harmony,rhythm,melody parts joined by ";" (kinds: head, horn_solo, other_solo, other, or * for the rest;
          kinds left out keep B5+v2's 1,1,0.5)
  SOURCE  live (the section at the follower's own previous place estimate, in the chart's form) or oracle (the true
          section; an upper bound)

  "B5+v2=*=1,1,0.5@live"                              fixed B5+v2 through this runner (bit-identical to run.py's)
  "rule=head=1,1,1;horn_solo=2,1,0;other_solo=2,1,0@live"

The follower steps one update at a time (hmm.Follower.step with that update's weights). With the same weights in
every section this is hmm.follow exactly. Scaling is "max" for every cue (as B5+v2).

Frames: run.py's layout (metrics.py reads them), plus ``section_used`` (followers x checks: the coarse kind whose
weights were used at the update of each check, an index into sections.COARSE_KINDS) and ``weights_used`` (followers x
checks x 3), so how often the live section is wrong can be counted.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.run_weight_grid --out RUN \\
      --samba "../Dataset/SAMBA dataset" --horns ../Dataset/horn_sets/crepe_all \\
      --checkpoint yamaha_timing/runs/lakh_r3b/best_model.pt --melody-params melody_evidence/params/crepe_split \\
      --lead-sheets ../Dataset/JazzSAMBA-MIDI --split test --followers "B5+v2=*=1,1,0.5@live" ... --shard 0 2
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
from .followers import Inputs, Resources, Spec, build
from .hmm import KEYS, Follower, bar_indices
from .run import check_record, commit, init_worker, shard
from .sections import COARSE_KINDS
from .weight_grid import CUE_ORDER, LiveSection, bar_form, oracle_sections, parse_rule, rule_text

SOURCES = ("live", "oracle")
ALL_CUES = Spec({c: 1. for c in CUE_ORDER})  # every cue built; the weights come from the rule at each update


def parse_follower(text):
    label, eq, body = text.partition("=")
    rule, at, source = body.rpartition("@")
    if not eq or not label or not at or source not in SOURCES:
        raise ValueError(f"bad follower {text!r}: LABEL=RULE@live|oracle")
    return label, {"rule": parse_rule(rule), "source": source}


def follow_rule(times, cues, score_end_beats, bar_starts_beats, initial_bpm, *, start_time, config, rule, source,
                oracle=None, live=None):
    """hmm.follow, one update at a time, each update's weights from ``rule`` at the section given by ``source``:
    "oracle" (``oracle``: the true kind per update) or "live" (``live``: a LiveSection on the previous estimate)."""
    follower = Follower(cues, score_end_beats, initial_bpm, start_time=start_time, config=config)
    names = [p.cue.name for p in follower.cues]
    if len(names) != len(CUE_ORDER):
        raise ValueError(f"expected the cues {CUE_ORDER}, got {names}")
    table = {k: np.array(rule[k], dtype=float) for k in COARSE_KINDS}
    out = {key: np.empty(len(times)) for key in KEYS}
    out["section"] = np.zeros(len(times), int)
    previous = 0.  # the start place (follow's start_position default)
    for frame, now in enumerate(times):
        kind = str(oracle[frame]) if source == "oracle" else live(previous)
        estimate = follower.step(now, table[kind])
        out["section"][frame] = COARSE_KINDS.index(kind)
        for key in KEYS:
            out[key][frame] = estimate[key]
        previous = estimate["position_beats"]
    out["bar_index"] = bar_indices(out["position_beats"], bar_starts_beats, score_end_beats)
    return out


def run_one(data, take, label, follower, samba, resources):
    sample = T.check_frames(data)
    check_times = data["times"][sample]
    times = T.update_times(data)
    cues, config, info = build(ALL_CUES, Inputs(data, take, times, Path(samba), resources))
    kinds, bars = bar_form(samba, data)
    out = follow_rule(times, cues, data["chord_ends_beats"][-1], data["bar_starts_beats"], T.played_bpm(data),
                      start_time=data["start_time"], config=config, rule=follower["rule"], source=follower["source"],
                      oracle=oracle_sections(samba, data, times), live=LiveSection(kinds, bars))
    at = T.update_index(times, check_times)
    section = out["section"][at]
    rule = follower["rule"]
    weights = np.array([rule[COARSE_KINDS[s]] for s in section]).reshape(len(section), 3)
    info = {**info, "rule": {"rule": rule_text(rule), "source": follower["source"],
                             "bars_per_kind": {k: int((kinds == k).sum()) for k in COARSE_KINDS}}}
    return {"performance_id": data["performance_id"], "label": label, "keep": sample, "bar": out["bar_index"][at],
            "position": out["position_beats"][at], "section": section, "weights": weights, "info": info}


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
                        section_used=np.array([parts[v]["section"] for v in labels]),
                        weights_used=np.array([parts[v]["weights"] for v in labels]),
                        role=role, kind=kind, info=json.dumps({v: parts[v]["info"] for v in labels}))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--followers", nargs="+", required=True, help="LABEL=RULE@live|oracle")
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

    try:
        followers = dict(parse_follower(f) for f in args.followers)
    except ValueError as error:
        raise SystemExit(str(error))
    if len(followers) != len(args.followers):
        raise SystemExit("two followers have the same label")
    resources = Resources(*(str(Path(p).resolve()) if p else "" for p in
                            (args.checkpoint, args.melody_params, args.lead_sheets, "")))
    horns = T.use_horns(args.horns)
    import torch  # noqa: F401
    labels = list(followers)
    record = {"mode": "whole", "runner": "run_weight_grid",
              "followers": {v: {**ALL_CUES.record(), "rule": rule_text(f["rule"]), "source": f["source"]}
                            for v, f in followers.items()},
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
        jobs = [pool.submit(run_one, data, take, label, followers[label], args.samba, resources)
                for data, take in takes for label in labels]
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
