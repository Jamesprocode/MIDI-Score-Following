"""Numbers for RESULTS_sureness_weighting_2026-11-23.md, from run_confidence.py's frames (and the saved 11-13 z-score
run for the two baselines).

  pick     train run: bar accuracy (mean over takes, metrics.py) of every follower; the best point of each curve
  weights  a run: each cue's mean weight and how often it is switched off (w = 0), by coarse section and follower

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.sureness_report pick RUN_TRAIN --samba ...
  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.sureness_report weights RUN --samba ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import GROUPS, per_take, summary
from .sections import COARSE_KINDS, labels


def pick(run, samba):
    values = per_take(run, samba, notes=False)
    followers = list(dict.fromkeys(v for m in values.values() for v in m))
    s = summary(values, followers)
    rows = {v: {g: s[g][v]["bar"] for g in GROUPS} for v in followers}
    best = {}
    for v, r in rows.items():
        curve = v.split("_")[0]
        if curve != "fixed" and (curve not in best or r["all"] > rows[best[curve]]["all"]):
            best[curve] = v
    takes = s["all"][followers[0]]["takes"]
    return {"takes": takes, "bar": rows, "best": best}


def weights(run, samba):
    out = {}
    for f in sorted((Path(run) / "frames").glob("*.npz")):
        if f.stem.endswith(".tmp"):
            continue
        z = np.load(f)
        coarse = labels(samba, f.stem.replace("__", "/"), z["times"])["coarse"]
        for i, v in enumerate(str(x) for x in z["variants"]):
            for c, cue in enumerate(str(x) for x in z["cues"]):
                for section in ("all", *COARSE_KINDS):
                    keep = np.ones(len(coarse), bool) if section == "all" else coarse == section
                    w = z["w"][i][keep, c]
                    w = w[np.isfinite(w)]
                    acc = out.setdefault(v, {}).setdefault(cue, {}).setdefault(section, [0., 0, 0])
                    acc[0] += w.sum()
                    acc[1] += (w == 0).sum()
                    acc[2] += len(w)
    return {v: {cue: {s: {"mean_w": a[0] / a[2] if a[2] else None, "off": a[1] / a[2] if a[2] else None,
                          "checks": a[2]} for s, a in secs.items()} for cue, secs in cues.items()}
            for v, cues in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("pick", "weights"))
    parser.add_argument("run")
    parser.add_argument("--samba", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    result = pick(args.run, args.samba) if args.what == "pick" else weights(args.run, args.samba)
    text = json.dumps(result, indent=1)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
