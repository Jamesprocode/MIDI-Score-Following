"""Per-cue "sureness" weighting (2026-11-23): the closing test of confidence weighting before the idea is set aside.

Alex (11-18) rejected weighting a cue by how peaked its output is: a flat output means the system does not know where
it is, which is no reason to trust one cue more or less. James asked for this run anyway, as a final test for the
12-04 report. Nothing here changes hmm.py or any other module; SurenessFollower is a Follower whose step works out
each cue's weight from that cue's own output before it adds the evidence.

The signal, per cue c, at every update where c speaks:
  sureness_c  softmax of the cue's log scores over the chart's places (the follower's 1/8-beat grid, places from the
              first bar line to the end of the chart, as check_cue.chart), and the probability on the single best
              place. Melody: places with no tune already get the average score inside the cue; when melody is silent
              (too few notes) it gives no scores, has no sureness and adds nothing, as today.
  z_c         (sureness_c - mean_c) / std_c, mean and std fitted on the 60 official training songs (samba_split.py).
  w_c         base_c x f(z_c), base = B5+v2's weights (harmony 1, rhythm 1, melody v2 0.5).

The curves f (one shared shape and parameter for all three cues; ours):
  linear   f = max(0, 1 + a z)
  relu     f = max(0, z - t) / m_c(t), m_c(t) = the mean of max(0, z - t) over cue c's training checks, so f's mean
           on train is 1
  sigmoid  f = 2 sigma(a (z - b)); f = 1 at z = b (b = 0: at average sureness)

Labelled choices (all ours):
  * mean_c and std_c come from the check_cue runs (melody_evidence/runs/hmmf_check_*, commit 3b89580): checks every
    0.2 s, the cue given the annotated tempo as its BPM hint. Inside a follower the cue gets the follower's own tempo
    and is asked every 0.05 s. Same source as params/zscore_train.json (11-13).
  * Each training check counts the same; checks where the cue did not speak, or the true place was off the chart,
    are left out (check_cue's "fired").
  * Melody's tables (crepe_split) were fitted on the training takes, so its training sureness is in-sample.
  * The grids (GRIDS) are a few values per parameter, picked before any run.
  * "Right" for the calibration table: one of the cue's best places (ties count) lies in the true measure of the form
    (any chorus) within half a beat of the true place: check_cue's "beat" > 0. Exact-place and right-measure rates
    are given too. For rhythm, every bar's same phase ties, so "right measure" is always true and means nothing.
    Ties favour a flat cue (many tied best places cover the truth more easily), so two tie-free numbers are given as
    well: check_cue's measure AUC, and the median of truth - max (what the follower adds at the true place).

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.confidence \\
      --out hmm_follower/params/sureness_z_train.json \\
      harmony=melody_evidence/runs/hmmf_check_harmony rhythm=melody_evidence/runs/hmmf_check_rhythm \\
      melody_v2=melody_evidence/runs/hmmf_check_melody_v2
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import numpy as np

from .hmm import KEYS, Follower, bar_indices

BASE = {"harmony": 1., "rhythm": 1., "melody_v2": .5}       # B5+v2 (followers.py), in the order evidence is added
GRIDS = {  # ours, fixed before any run
    "linear": [{"a": a} for a in (.25, .5, 1.)],
    "relu": [{"t": t} for t in (-1., -.5, 0.)],
    "sigmoid": [{"a": a, "b": b} for a in (1., 3.) for b in (-.5, 0., .5)],
}
Z_BINS = (-np.inf, -.5, 0., .5, 1., 2., np.inf)


def sureness(log_l, on_chart):
    """Probability on the single best chart place after a softmax over the chart's places."""
    s = np.asarray(log_l, dtype=float)[:len(on_chart)][on_chart]
    return 1. / np.exp(s - s.max()).sum()


def label(curve, params):
    return curve + "_" + "_".join(f"{k}{v:g}" for k, v in params.items())


class Curve:
    """f(z) for one cue: ``curve`` in GRIDS (or "fixed": f = 1), with its parameters and the cue's relu scale."""

    def __init__(self, curve, params, relu_mean=None):
        if curve not in (*GRIDS, "fixed"):
            raise ValueError(f"unknown curve {curve!r}")
        self.curve, self.params, self.relu_mean = curve, dict(params), relu_mean
        if curve == "relu" and not (relu_mean and relu_mean > 0):
            raise ValueError("relu needs the cue's training mean of max(0, z - t)")

    def __call__(self, z):
        p = self.params
        if self.curve == "fixed":
            return 1.
        if self.curve == "linear":
            return max(0., 1. + p["a"] * z)
        if self.curve == "relu":
            return max(0., z - p["t"]) / self.relu_mean
        return 2. / (1. + np.exp(-p["a"] * (z - p["b"])))


class SurenessFollower(Follower):
    """A Follower whose cue weights are set at each update from each cue's own sureness. ``z_fit``: {cue name: (mean,
    std)}; ``curves``: one Curve per plugged cue. With every curve "fixed" this is Follower.step exactly (the same
    weights, the same order of sums)."""

    def __init__(self, cues, score_end_beats, initial_bpm, *, start_time, first_bar_beats, z_fit, curves, names,
                 config):
        super().__init__(cues, score_end_beats, initial_bpm, start_time=start_time, config=config)
        self.score_end, self.first_bar = float(score_end_beats), float(first_bar_beats)
        self.z_fit, self.curves, self.names = z_fit, curves, names
        self.last_z = np.full(len(self.cues), np.nan)
        self.last_w = np.full(len(self.cues), np.nan)

    def step(self, now, weights=None):
        config = self.config
        if config.feedback and self._elapsed:
            self.hint += min(1., self._elapsed / config.feedback_time_constant) * (self._mean_tempo - self.hint)
        elapsed = now - self.previous
        self.last_z[:], self.last_w[:] = np.nan, np.nan
        if elapsed:
            self._predict(elapsed)
            on_chart = (self.positions >= self.first_bar - 1e-9) & (self.positions < self.score_end)
            log_weight = np.zeros(len(self.positions))
            for k, plug in enumerate(self.cues):
                if not plug.weight:
                    continue
                log_l = plug.cue.log_likelihood(now, self.hint, self.positions)
                if log_l is None:
                    continue
                mean, std = self.z_fit[self.names[k]]
                z = (sureness(log_l, on_chart) - mean) / std
                w = plug.weight * self.curves[k](z)
                self.last_z[k], self.last_w[k] = z, w
                if w:
                    log_weight += (log_l - log_l.max()) * elapsed * w   # scaling "max", as B5+v2
            self.posterior *= np.exp(log_weight)[None, :]
        total = self.posterior.sum()
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("follower lost all probability mass")
        self.posterior /= total
        self._elapsed, self.previous = elapsed, now
        return self._estimate()


def follow_sureness(times, cues, names, score_end_beats, bar_starts_beats, initial_bpm, *, start_time, config,
                    z_fit, curves):
    """hmm.follow with SurenessFollower; also each update's z and weight per cue (NaN where the cue was silent)."""
    follower = SurenessFollower(cues, score_end_beats, initial_bpm, start_time=start_time,
                                first_bar_beats=float(bar_starts_beats[0]), z_fit=z_fit, curves=curves, names=names,
                                config=config)
    out = {key: np.empty(len(times)) for key in KEYS}
    out["z"] = np.full((len(times), len(names)), np.nan)
    out["w"] = np.full((len(times), len(names)), np.nan)
    for frame, now in enumerate(times):
        estimate = follower.step(now)
        for key in KEYS:
            out[key][frame] = estimate[key]
        out["z"][frame], out["w"][frame] = follower.last_z, follower.last_w
    out["bar_index"] = bar_indices(out["position_beats"], bar_starts_beats, score_end_beats)
    return out


@functools.lru_cache(maxsize=None)
def read(path):
    return json.loads(Path(path).read_text())


def curves_for(params_file, curve, params, names):
    """One Curve per cue name, from the fitted file."""
    fit = read(str(Path(params_file).resolve()))
    out = []
    for name in names:
        relu_mean = None
        if curve == "relu":
            relu_mean = fit["cues"][name]["relu_mean"][f"{params['t']:g}"]
        out.append(Curve(curve, params, relu_mean))
    return out


def z_fit_of(params_file):
    fit = read(str(Path(params_file).resolve()))
    return {c: (v["mean"], v["std"]) for c, v in fit["cues"].items()}


# ------------------------------------------------------------------------------- fitting on the training songs


def training_checks(run, split="train"):
    """Per firing check of a check_cue run in ``split``: sureness, right (beat > 0), exact, right measure, coarse
    section, and the take."""
    from . import legacy  # noqa: F401
    from samba_split import in_split
    out = {k: [] for k in ("sureness", "right", "exact", "measure", "measure_auc", "gap", "coarse", "take")}
    for f in sorted((Path(run) / "frames").glob("*.npz")):
        pid = f.stem.replace("__", "/")
        if f.stem.endswith(".tmp") or not in_split(pid, split):
            continue
        z = np.load(f)
        fired = z["fired"].astype(bool)
        # truth_log_softmax - truth_minus_max = max - logsumexp = log of the best place's softmax probability
        out["sureness"].append(np.exp(z["truth_log_softmax"][fired] - z["truth_minus_max"][fired]))
        out["right"].append(z["beat"][fired] > 0)
        out["exact"].append(z["truth_minus_max"][fired] > -1e-9)
        out["measure"].append(z["bar"][fired] > 0)
        out["measure_auc"].append(z["measure_auc"][fired])
        out["gap"].append(z["truth_minus_max"][fired])
        out["coarse"].append(z["coarse"][fired].astype(str))
        out["take"].append(np.full(fired.sum(), pid))
    if not out["take"]:
        raise SystemExit(f"no {split} frames in {run}")
    return {k: np.concatenate(v) for k, v in out.items()}


def calibration(p, z, keep=None):
    """By z bin: right (beat > 0), exact (the true place is a best place), measure (a best place in the true measure),
    and two tie-free numbers: measure_auc (check_cue's: the true place against places in other measures) and the
    median truth - max (the evidence the follower adds at the true place, per second of weight)."""
    keep = np.ones(len(z), bool) if keep is None else keep
    rows = []
    for lo, hi in zip(Z_BINS[:-1], Z_BINS[1:]):
        m = keep & (z >= lo) & (z < hi)
        row = {"z_from": None if np.isinf(lo) else lo, "z_to": None if np.isinf(hi) else hi, "checks": int(m.sum())}
        if m.any():
            row.update({k: float(p[k][m].mean()) for k in ("right", "exact", "measure", "measure_auc")})
            row["median_truth_minus_max"] = float(np.median(p["gap"][m]))
        rows.append(row)
    return rows


def fit(runs, split="train"):
    cues, sources = {}, {}
    for cue, run in runs.items():
        p = training_checks(run, split)
        s = p["sureness"]
        mean, std = float(s.mean()), float(s.std())
        z = (s - mean) / std
        take_means = np.array([s[p["take"] == t].mean() for t in np.unique(p["take"])])
        cues[cue] = {
            "mean": mean, "std": std,
            "sureness_percentiles": {str(q): float(v) for q, v in zip((5, 25, 50, 75, 95),
                                                                      np.percentile(s, (5, 25, 50, 75, 95)))},
            "between_take_std_share": float(take_means.var() / s.var()),
            "relu_mean": {f"{g['t']:g}": float(np.maximum(0., z - g["t"]).mean()) for g in GRIDS["relu"]},
            "calibration": calibration(p, z),
            "calibration_by_section": {str(c): calibration(p, z, p["coarse"] == c) for c in np.unique(p["coarse"])},
            "right_rate": float(p["right"].mean()),
            "corr_z_right": float(np.corrcoef(z, p["right"])[0, 1]),
        }
        record = json.loads((Path(run) / "run.json").read_text())
        sources[cue] = {"run": str(run), "run_commit": record.get("commit"), "bpm_hint": record.get("hint"),
                        "takes": int(len(np.unique(p["take"]))), "checks_fired": int(len(s))}
    return {"what": "per-cue mean and std of sureness (softmax probability on the best chart place), for "
                    "confidence.py's z; relu_mean = training mean of max(0, z - t); calibration: how often the cue "
                    "is right, by z bin (right = a best place within half a beat in the true measure of the form)",
            "split": split, "pool": "every check where the cue fired; each check counts the same",
            "base_weights": BASE, "grids": GRIDS, "cues": cues, "sources": sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="cue=check_cue run folder")
    parser.add_argument("--split", choices=("train", "test", "all"), default="train")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = fit(dict(r.split("=", 1) for r in args.runs), args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for cue, v in result["cues"].items():
        print(f"{cue:10s} mean {v['mean']:.5f} std {v['std']:.5f} right {v['right_rate']:.3f} "
              f"corr(z, right) {v['corr_z_right']:+.3f} between-take share {v['between_take_std_share']:.2f}")
        for r in v["calibration"]:
            print(f"   z [{r['z_from']}, {r['z_to']}) n={r['checks']:6d} right {r.get('right', float('nan')):.3f}")
    print(args.out)


if __name__ == "__main__":
    main()
