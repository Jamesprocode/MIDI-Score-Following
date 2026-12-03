"""Runner for the weight student (student.py, 12-03): harmony, rhythm and melody v2, with the cue weights set at every
update by the fitted HMM from what the follower itself can see. No truth is used while following. Whole takes only.

Students (STUDENTS; all use scaling "max", as B5+v2; the weights move around the best fixed set 1 / 0.5 / 0.5):
  fixed       step 0: the fixed set itself (the control: its frames must equal run.py's for 1 / 0.5 / 0.5)
  hmm_s0.5, hmm_s1, hmm_s2     inputs "agree" (section + how much each cue likes the believed places), with memory,
                               centred; a sure guess moves a weight by up to 2 x step doublings
  sec_s1, sec_s2               inputs "opinion" (section + which cues have an opinion), with memory, centred
  nomem_s1, nomem_s2           inputs "agree", no memory (every update judged on its own), centred
  naive                        inputs "agree", with memory, not centred, step 1: the teacher's labels copied as they are
A student can also be written out: LABEL=inputs,memory,step,centred  (e.g. "mine=agree,1,1.5,1").

--scaling and --scaling-params as run_teacher.py's. They, and the rhythm network (--checkpoint), must be the ones of
the teacher run the student was fitted on: the fit records them, and a run with others is refused.

Frames: run.py's layout (metrics.py reads them), plus per student and check: ``weights_used`` (x 3, the weights at
the update of the check), ``up`` (x 3, the student's chance that each cue's label is "up") and ``state`` (its
likeliest state), and ``cues`` (the cue names).

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.run_student --out RUN \\
      --student-params hmm_follower/params/student_hmm_train.json --students fixed hmm_s1 \\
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
import functools
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from . import takes as T
from .followers import Inputs, Resources, Spec, build
from .gate import bar_form
from .run import check_record, commit, init_worker, shard
from .run_teacher import SCALINGS, all_cues
from .scaling import resolve
from .student import INPUTS, Student, follow_student, named
from .teacher import CUE_ORDER
from .weight_grid import LiveSection


def how(inputs, memory, step, centred):
    return {"inputs": inputs, "memory": bool(memory), "step": float(step), "centred": bool(centred)}


STUDENTS = {
    "fixed": how("agree", True, 0., True),
    "hmm_s0.5": how("agree", True, .5, True), "hmm_s1": how("agree", True, 1., True),
    "hmm_s2": how("agree", True, 2., True),
    "sec_s1": how("opinion", True, 1., True), "sec_s2": how("opinion", True, 2., True),
    "nomem_s1": how("agree", False, 1., True), "nomem_s2": how("agree", False, 2., True),
    "naive": how("agree", True, 1., False),
}


def parse_student(text):
    """(label, how) for a student named in STUDENTS or written out as LABEL=inputs,memory,step,centred."""
    if text in STUDENTS:
        return text, STUDENTS[text]
    label, eq, body = text.partition("=")
    parts = body.split(",")
    if label in STUDENTS:
        raise ValueError(f"{label!r} is the name of a built-in student; pick another label")
    if not eq or not label or len(parts) != 4 or parts[0] not in INPUTS:
        raise ValueError(f"unknown student {text!r}: name one of {sorted(STUDENTS)} or write "
                         f"LABEL=inputs,memory,step,centred with inputs in {INPUTS}")
    return label, how(parts[0], int(parts[1]), float(parts[2]), int(parts[3]))


def other_run(old, new):
    """The result-changing fields in which two shard records of one --out differ ([]: the same run). File paths are
    compared by their last two parts: on ICE every shard runs from its own copy of the code, so the folders differ."""
    def names(record):
        return {key: named(value) for key, value in record["resources"].items()}
    differ = [key for key in ("mode", "followers", "split", "protocols", "takes", "shards", "scaling")
              if old.get(key) != new.get(key)]
    if Path(str(old.get("horns"))).name != Path(str(new.get("horns"))).name:
        differ.append("horns")
    if names(old) != names(new):
        differ.append("resources")
    return differ


@functools.lru_cache(maxsize=None)
def read_params(path):
    return json.loads(Path(path).read_text())


def run_one(data, take, label, student_how, samba, resources, params_file, scaling="max"):
    """One student on one take."""
    sample = T.check_frames(data)
    check_times = data["times"][sample]
    times = T.update_times(data)
    cues, config, info = build(all_cues(scaling), Inputs(data, take, times, Path(samba), resources))
    kinds, bars = bar_form(samba, data)
    out = follow_student(times, cues, data["chord_ends_beats"][-1], data["bar_starts_beats"], T.played_bpm(data),
                         start_time=data["start_time"], config=config, section_at=LiveSection(kinds, bars),
                         student=Student(read_params(params_file), **student_how))
    at = T.update_index(times, check_times)
    return {"performance_id": data["performance_id"], "label": label, "keep": sample, "bar": out["bar_index"][at],
            "position": out["position_beats"][at], "weights": out["weights"][at].astype(np.float32),
            "up": out["up"][at].astype(np.float32), "state": out["state"][at],
            "info": {**info, "student": student_how}}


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
                        weights_used=np.array([parts[v]["weights"] for v in labels]),
                        up=np.array([parts[v]["up"] for v in labels]),
                        state=np.array([parts[v]["state"] for v in labels]), cues=np.array(CUE_ORDER),
                        role=role, kind=kind, info=json.dumps({v: parts[v]["info"] for v in labels}))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--students", nargs="+", required=True, help="names (see above) or LABEL=inputs,memory,step,centred")
    parser.add_argument("--student-params", type=Path, required=True, help="student.py's fitted file")
    parser.add_argument("--samba", type=Path, required=True)
    parser.add_argument("--horns", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--melody-params", required=True)
    parser.add_argument("--lead-sheets", default="")
    parser.add_argument("--scaling", choices=SCALINGS, default="max")
    parser.add_argument("--scaling-params", default="", help="fit_scaling.py's file (needed by --scaling z)")
    parser.add_argument("--protocols", nargs="+", choices=("sync", "async"), default=["sync", "async"])
    parser.add_argument("--split", choices=("all", "train", "test"), required=True)
    parser.add_argument("--takes", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    args = parser.parse_args()

    try:
        students = dict(parse_student(s) for s in args.students)
    except ValueError as error:
        raise SystemExit(str(error))
    if len(students) != len(args.students):
        raise SystemExit("two students have the same label")
    k, n = args.shard
    if not 0 <= k < n:
        raise SystemExit("--shard K N needs 0 <= K < N")
    params_file = str(args.student_params.resolve())
    params = read_params(params_file)
    for label, student_how in students.items():      # a bad file or student is refused before any work
        Student(params, **student_how)
    if (args.scaling != "max") != bool(args.scaling_params):
        raise SystemExit("--scaling z needs --scaling-params, and --scaling max takes none")
    resources = Resources(*(str(Path(p).resolve()) if p else "" for p in
                            (args.checkpoint, args.melody_params, args.lead_sheets, args.scaling_params)))
    spec = all_cues(args.scaling)
    for cue in CUE_ORDER:        # a bad scaling file is refused before any work
        if args.scaling != "max":
            resolve(args.scaling, cue, resources.scaling_params)
    scaling = {"rule": args.scaling, "params_sha256": hashlib.sha256(
        Path(resources.scaling_params).read_bytes()).hexdigest() if args.scaling_params else ""}
    fitted_on = (params.get("source") or {}).get("follower") or {"scaling": {"rule": "max", "params_sha256": ""},
                                                                "checkpoint": "lakh_r3b/best_model.pt"}
    mine = {"scaling": scaling, "checkpoint": named(resources.checkpoint)}
    if mine != fitted_on:
        raise SystemExit(f"the student was fitted on a follower with {fitted_on}; this run has {mine}")
    horns = T.use_horns(args.horns)
    import torch  # noqa: F401
    labels = list(students)
    fitted = {"sha256": hashlib.sha256(Path(params_file).read_bytes()).hexdigest(), "source": params.get("source")}
    record = {"mode": "whole", "runner": "run_student",
              "followers": {v: {**spec.record(), "student": students[v], "student_params": fitted}
                            for v in labels},
              "scaling": scaling,
              "student_params_file": params_file, "shards": n, "horns": horns, "resources": asdict(resources),
              "split": args.split, "protocols": sorted(args.protocols), "takes": sorted(args.takes),
              "samba": str(args.samba.resolve()), **commit(), "started": datetime.now(timezone.utc).isoformat(),
              "host": platform.node(), "python": platform.python_version(), "numpy": np.__version__,
              "torch": torch.__version__, "steps": {"update_s": T.STEP, "check_every_data_frames": T.CHECK_EVERY}}
    record = json.loads(json.dumps(record))   # as a record read back from disk (resuming)
    frames = args.out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for other in sorted(args.out.glob("run_s*.json")):     # every shard of one folder must be the same run
        differ = other_run(json.loads(other.read_text()), record)
        if differ and other.name != f"run_s{k}.json":
            raise SystemExit(f"{other} describes another run (differs in {differ}); use a new --out")
    check_record(args.out / f"run_s{k}.json", record)

    takes = shard(T.load(args.samba, args.protocols, args.split, args.takes), k, n, "whole")
    done = {f.stem.replace("__", "/") for f in frames.glob("*.npz") if not f.stem.endswith(".tmp")}
    takes = sorted((t for t in takes if t[0]["performance_id"] not in done), key=lambda t: -len(t[0]["times"]))
    print(json.dumps({"takes": len(takes), "skipped_done": len(done), "students": labels, "workers": args.workers,
                      "shard": [k, n], "horns": horns}), flush=True)
    if not takes:
        return
    by_id = {d["performance_id"]: d for d, _ in takes}
    pending = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(resources, True)) as pool:
        jobs = [pool.submit(run_one, data, take, label, students[label], args.samba, resources, params_file,
                            args.scaling) for data, take in takes for label in labels]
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
