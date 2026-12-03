"""Runner for the weight teacher (teacher.py, 12-02): harmony, rhythm and melody v2, with every setting of the
teacher's menu (125 weight settings) scored at every update against the true place. Whole takes only.

The teacher looks at the true place, so this run is for the training songs: any other split needs --allow-test.

--scaling: how every cue's log-likelihood becomes evidence (scaling.py): "max" (as B5+v2, the default) or "z" (each
cue divided by its training std, from --scaling-params: the z-normalized followers of 12-03, needed for a rhythm
network whose scores have another spread). The menu's weights are in the units of the scaling.

Variants (VARIANTS; all use scaling "max", as B5+v2):
  oracle        the best setting of each update is applied; target = within half a beat of the true place
  oracle_bar    the same, target = the true bar
  oracle_near   as oracle, but only the 27 settings within one doubling step of the best fixed set may be picked
  trail_1s      the setting changes only every 1 s (20 updates): the best over the second just finished, held
  trail_4s      the same, every 4 s (80 updates)
  trail_1s_near, trail_4s_near    the same two, picking among the 27 near settings
  fixed_best    harmony 1, rhythm 0.5, melody 0.5 drive the follower (the 11-30 best fixed set, bit-identical to
                run.py's); every setting is scored from that follower's belief
  fixed_B5+v2   the same with B5+v2's 1, 1, 0.5

Frames: run.py's layout (metrics.py reads them: each variant's own trajectory at the checks), plus
  update_times (U)                 the follower's update times (every 50 ms)
  check_update (checks)            the update each check falls on
  section (U), sections            the true coarse section at each update, as an index into ``sections``
  menu (125 x 3), cues             each setting's weights; the cue names, in the menu's order
  per variant and update (V x U ...):
    applied    the setting whose weights were used
    best       the label: the best setting from this follower's belief, by the variant's target (-1: none)
    alt_best   the best setting by the other target, from the same belief (-1: none)
    spoke      (x 3) did the cue give an opinion
    slope      (x 3) d score / d weight at the reference setting (1, 0.5, 0.5), per second of evidence
    agree      (x 3) the cue's mean scaled log-likelihood over the places the follower believes in, before the
               update (no truth in it: a live system can see it)
    confidence the belief on the follower's best place after the update (hmm.py's position_confidence; no truth)
    tempo      the follower's mean tempo in BPM after the update (no truth)
    prior      log share of the belief on the target before this update's evidence
    mass       the same after the applied setting's evidence
    gain       the best setting's score minus the applied setting's
    error      the follower's place minus the true place, in beats
  scores (S x checks x 125), scores_variants    every setting's score at each check, for the variants in SCORES_FOR

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.run_teacher --out RUN \\
      --samba "../Dataset/SAMBA dataset" --horns ../Dataset/horn_sets/crepe_all \\
      --checkpoint yamaha_timing/runs/lakh_r3b/best_model.pt --melody-params melody_evidence/params/crepe_split \\
      --lead-sheets ../Dataset/JazzSAMBA-MIDI --split train --shard 0 10
"""
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from . import takes as T
from .followers import Inputs, Resources, Spec, build
from .run import check_record, commit, init_worker, shard
from .scaling import resolve
from .sections import COARSE_KINDS, labels as section_labels
from .teacher import B5V2, CUE_ORDER, HALF_BEAT, MARGIN, REFERENCE, Menu, Truth, follow_teacher

SCALINGS = ("max", "z")


def all_cues(scaling="max"):
    """Every cue built, with one scaling rule for all; the weights come from the teacher at each update."""
    return Spec({c: 1. for c in CUE_ORDER}, scaling={} if scaling == "max" else {c: scaling for c in CUE_ORDER})


UPDATES_PER_SECOND = int(round(1 / T.STEP))
VARIANTS = {
    "oracle": {"drive": "oracle", "target": "place"},
    "oracle_bar": {"drive": "oracle", "target": "bar"},
    "oracle_near": {"drive": "oracle", "target": "place", "reach": 1},
    "trail_1s": {"drive": "trail", "target": "place", "block": UPDATES_PER_SECOND},
    "trail_4s": {"drive": "trail", "target": "place", "block": 4 * UPDATES_PER_SECOND},
    "trail_1s_near": {"drive": "trail", "target": "place", "block": UPDATES_PER_SECOND, "reach": 1},
    "trail_4s_near": {"drive": "trail", "target": "place", "block": 4 * UPDATES_PER_SECOND, "reach": 1},
    "fixed_best": {"drive": "fixed", "target": "place", "fixed": REFERENCE},
    "fixed_B5+v2": {"drive": "fixed", "target": "place", "fixed": B5V2},
}
SCORES_FOR = ("oracle", "fixed_best", "fixed_B5+v2")   # the variants whose 125 scores per check are kept
PER_UPDATE = ("applied", "best", "alt_best", "spoke", "slope", "agree", "prior", "mass", "gain", "error",
              "confidence", "tempo")


def run_one(data, take, label, samba, resources, scaling="max"):
    """One teacher variant on one take."""
    variant = VARIANTS[label]
    sample = T.check_frames(data)
    check_times = data["times"][sample]
    times = T.update_times(data)
    cues, config, info = build(all_cues(scaling), Inputs(data, take, times, Path(samba), resources))
    end = data["chord_ends_beats"][-1]
    truth = Truth(data["times"], data["truth_position_beats"], data["bar_starts_beats"], end)
    out = follow_teacher(times, cues, end, data["bar_starts_beats"], T.played_bpm(data),
                         start_time=data["start_time"], truth=truth, config=config, **variant)
    at = T.update_index(times, check_times)
    out["error"] = (out["position_beats"] - np.interp(times, truth.times, truth.position)).astype(np.float32)
    out["confidence"] = out["position_confidence"].astype(np.float32)
    out["tempo"] = out["mean_tempo_bpm"].astype(np.float32)
    return {"performance_id": data["performance_id"], "label": label, "keep": sample, "bar": out["bar_index"][at],
            "position": out["position_beats"][at], **{key: out[key] for key in PER_UPDATE},
            "scores": out["scores"][at] if label in SCORES_FOR else None, "info": {**info, "teacher": variant}}


def save_take(folder, data, samba, labels, parts):
    first = parts[labels[0]]
    keep = first["keep"]
    times = data["times"][keep]
    updates = T.update_times(data)
    role, kind = T.labels(samba, data["performance_id"], times)
    coarse = section_labels(samba, data["performance_id"], updates)["coarse"]
    with_scores = [v for v in labels if parts[v]["scores"] is not None]
    path = folder / f"{data['performance_id'].replace('/', '__')}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, times=times, variants=np.array(labels), truth_bar=data["truth_bar_index"][keep],
                        truth_position=data["truth_position_beats"][keep],
                        predicted_bar=np.array([parts[v]["bar"] for v in labels]),
                        predicted_position=np.array([parts[v]["position"] for v in labels]),
                        role=role, kind=kind, info=json.dumps({v: parts[v]["info"] for v in labels}),
                        update_times=updates, check_update=T.update_index(updates, times),
                        section=np.array([COARSE_KINDS.index(c) for c in coarse], dtype=np.uint8),
                        sections=np.array(COARSE_KINDS), menu=Menu().weights, cues=np.array(CUE_ORDER),
                        **{key: np.array([parts[v][key] for v in labels]) for key in PER_UPDATE},
                        scores=np.array([parts[v]["scores"] for v in with_scores]),
                        scores_variants=np.array(with_scores))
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
    parser.add_argument("--scaling", choices=SCALINGS, default="max")
    parser.add_argument("--scaling-params", default="", help="fit_scaling.py's file (needed by --scaling z)")
    parser.add_argument("--protocols", nargs="+", choices=("sync", "async"), default=["sync", "async"])
    parser.add_argument("--split", choices=("all", "train", "test"), default="train")
    parser.add_argument("--allow-test", action="store_true",
                        help="let the teacher (which looks at the true place) run on songs outside the training split")
    parser.add_argument("--takes", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    args = parser.parse_args()

    labels = list(args.variants)
    if len(set(labels)) != len(labels):
        raise SystemExit("a variant is named twice")
    if args.split != "train" and not args.allow_test:
        raise SystemExit("the teacher looks at the true place: --split train, or say --allow-test")
    if (args.scaling != "max") != bool(args.scaling_params):
        raise SystemExit("--scaling z needs --scaling-params, and --scaling max takes none")
    resources = Resources(*(str(Path(p).resolve()) if p else "" for p in
                            (args.checkpoint, args.melody_params, args.lead_sheets, args.scaling_params)))
    spec = all_cues(args.scaling)
    for cue in CUE_ORDER:        # a bad scaling file is refused before any work
        if args.scaling != "max":
            resolve(args.scaling, cue, resources.scaling_params)
    horns = T.use_horns(args.horns)
    import torch  # noqa: F401
    menu = Menu()
    record = {"mode": "whole", "runner": "run_teacher",
              "followers": {v: {**spec.record(), "teacher": VARIANTS[v]} for v in labels},
              "scaling": {"rule": args.scaling, "params_sha256": hashlib.sha256(
                  Path(resources.scaling_params).read_bytes()).hexdigest() if args.scaling_params else ""},
              "teacher": {"menu": menu.record(), "reference": list(REFERENCE), "half_beat": HALF_BEAT,
                          "margin": MARGIN, "scores_for": [v for v in labels if v in SCORES_FOR]},
              "horns": horns, "resources": asdict(resources), "split": args.split,
              "protocols": sorted(args.protocols), "takes": sorted(args.takes), "samba": str(args.samba.resolve()),
              **commit(), "started": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
              "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
              "steps": {"update_s": T.STEP, "check_every_data_frames": T.CHECK_EVERY}}
    record = json.loads(json.dumps(record))  # tuples become lists, as in a record read back from disk (resuming)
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
        jobs = [pool.submit(run_one, data, take, label, args.samba, resources, args.scaling) for data, take in takes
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
