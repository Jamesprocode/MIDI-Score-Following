"""The weight student (2026-12-03): a small HMM that guesses the teacher's label from what a live system can see, and
sets the cue weights from its guess. The second half of James's "teacher, then student" design (teacher.py).

What it learns from: the teacher's labels on the training songs (run_teacher.py's frames, variant ``fixed_best``: the
labels for the moments a real follower meets). At every update the label says, for each cue, whether more of it
would have put more belief on the true place ("up") or less ("down"). The label's size carries no information (it
sits at the edge of the menu, RESULTS_teacher_2026-12-03.md), so only its direction is used.

The model (trained by counting, as the melody note HMM):
  hidden state   one of 8: up or down for each of the three cues (harmony, rhythm, melody)
  transitions    how often each state follows each state from one update (50 ms) to the next
  what it sees   at each update, with no truth in it:
                   section   the kind of section the follower believes it is in (head, horn solo, other solo, other),
                             from the chart's form at its own previous place (weight_grid.LiveSection)
                   per cue   inputs "opinion": does the cue have an opinion now
                             inputs "agree":   no opinion, or how much the cue likes the places the follower believes
                                               in (teacher.py's ``agree``), in a few bins
                 given the state, these are counted as if independent of each other (naive Bayes)
  memory         with memory the state is filtered forward in time (the HMM); without it the transitions are
                 replaced by the states' overall shares, so every update is judged on its own (the comparison that
                 says whether the stickiness adds anything)

From guess to weights (ours): the filter gives, per cue, the chance p that the label is "up". The weight moves from
the best fixed set (1, 0.5, 0.5) by doublings:
    centred    log2(weight / fixed) = 2 x step x (p - base)     base = the cue's mean p over the training songs,
                                                                 over the updates where it has an opinion
    naive      log2(weight / fixed) = step x (2 p - 1)
"Centred" leaves the weights at the fixed set when the student knows nothing new (p at its usual value), so the total
amount of evidence stays, on average, where the 11-30 grid found it best. "Naive" copies the teacher: its labels say
"up" most of the time, so it raises every weight most of the time. ``step`` is how far a sure guess moves the weight;
the labels cannot say how far that should be, so it is picked by following the training songs (run_student.py).
Weights are kept inside the teacher's menu range. step 0 is the fixed set itself, bit for bit.

Labelled choices (all ours):
  - labels from ``fixed_best``; a cue's direction is "up" above the menu's centre level and "down" below it; while the
    cue has no say the teacher's label keeps its last direction, and so does the state; updates where nothing was
    decided, or where the belief on the target is rounding noise, are not counted;
  - 8 joint states (not one chain per cue), so that "everything up" and "only rhythm down" are states of their own;
  - add-one counts everywhere; the first state's chances are the states' overall shares;
  - ``agree`` bins: the quartiles of the cue's values on the training songs, where it has an opinion (bins that
    coincide are merged);
  - the section at fitting time is the true section at the update's time (the frames keep that one); when following,
    it is the chart's form at the follower's own previous place. The two differ at 0.7% of the checks for a fixed
    follower (RESULTS_weight_grid_2026-11-30.md);
  - naive Bayes treats the inputs as independent given the state, which they are not; its chances are surer than
    they should be. ``step`` is tuned with that in place;
  - ``base`` is taken only where the cue has an opinion, because a weight does nothing while its cue is silent
    (12-03 code review: taken over every update, melody's base was 0.48 while its p is 0.82 when it speaks, so every
    "centred" student ran with more melody than the fixed set).

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.student TEACHER_RUN \\
      --out hmm_follower/params/student_hmm_train.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .hmm import KEYS, Follower, HMMConfig, bar_indices
from .scaling import function as scaling_function
from .sections import COARSE_KINDS
from .teacher import CUE_ORDER, LEVELS, REFERENCE

INPUTS = ("opinion", "agree")
NO_BELIEF = -700.          # log share of the belief on the target below this: the label is rounding noise
QUANTILES = (.25, .5, .75)
FOLDS = 5


def named(path):
    """A file by its last two path parts ("lakh_r3b/best_model.pt"): the same on the Mac and in every ICE run folder."""
    return "/".join(Path(path).parts[-2:]) if path else ""


def state_bits(n_cues=len(CUE_ORDER)):
    """(states x cues): 1 where the state says "up" for the cue. State s counts with the last cue fastest."""
    return np.array([[(s >> (n_cues - 1 - c)) & 1 for c in range(n_cues)] for s in range(2 ** n_cues)])


def state_name(s, n_cues=len(CUE_ORDER)):
    return "".join("↑" if b else "↓" for b in state_bits(n_cues)[s])


# ------------------------------------------------------------------------------------------- what the student sees


def observe(section, spoke, agree, edges, inputs):
    """The observation as small integers: [section, one value per cue]. A cue's value is 0 with no opinion; else 1
    (inputs "opinion") or 1 + its agree bin (inputs "agree"). Works on one update or on arrays of updates."""
    spoke = np.asarray(spoke, dtype=bool)
    section = np.asarray(section)
    cues = []
    for c in range(spoke.shape[-1]):
        said = spoke[..., c]
        if inputs == "opinion":
            cues.append(said.astype(int))
        else:
            value = np.asarray(agree, dtype=float)[..., c]
            value = np.where(np.isfinite(value), value, -np.inf)     # not a number: the lowest bin (never in the data)
            cues.append(np.where(said, 1 + np.searchsorted(np.asarray(edges[c], dtype=float), value, side="right"), 0))
    return np.stack([section.astype(int), *cues], axis=-1)


def sizes(edges, inputs):
    """How many values each part of the observation can take."""
    return [len(COARSE_KINDS)] + [2 if inputs == "opinion" else len(e) + 2 for e in edges]


# ------------------------------------------------------------------------------------------------------ the model


class Student:
    """The fitted model for one choice of inputs and memory: filter the state forward, and turn it into weights."""

    def __init__(self, params, inputs="agree", memory=True, step=1., centred=True):
        if inputs not in INPUTS:
            raise ValueError(f"inputs {inputs!r}; known: {INPUTS}")
        model = params["models"][inputs]
        self.inputs, self.memory, self.step, self.centred = inputs, bool(memory), float(step), bool(centred)
        self.edges = [np.asarray(e, dtype=float) for e in params["edges"]]
        self.initial = np.asarray(params["initial"], dtype=float)
        self.transition = np.asarray(params["transition"], dtype=float) if memory else np.tile(
            self.initial, (len(self.initial), 1))
        self.emission = [np.asarray(e, dtype=float) for e in model["emission"]]     # per part: states x values
        self.base = np.asarray(model["base_rate"]["memory" if memory else "no_memory"], dtype=float)
        self.bits = state_bits(len(self.edges))
        self.centre = np.asarray(params["reference"], dtype=float)
        self.low = np.array([min(v) for v in params["levels"]], dtype=float)
        self.high = np.array([max(v) for v in params["levels"]], dtype=float)

    def see(self, section, spoke, agree):
        return observe(section, spoke, agree, self.edges, self.inputs)

    def likelihood(self, observation):
        """P(observation | state) per state (the parts multiplied: naive Bayes)."""
        out = np.ones(len(self.initial))
        for part, value in zip(self.emission, observation):
            out = out * part[:, int(value)]
        return out

    def filter(self, belief, observation):
        """One step forward: the chances of each state after this update's observation."""
        new = (belief @ self.transition) * self.likelihood(observation)
        return new / new.sum()

    def up(self, belief):
        """Per cue: the chance that the label is "up"."""
        return belief @ self.bits

    def weights(self, belief):
        up = self.up(belief)
        doublings = 2 * self.step * (up - self.base) if self.centred else self.step * (2 * up - 1)
        return np.clip(self.centre * 2. ** doublings, self.low, self.high)

    def run(self, observations):
        """Filter a whole take: (updates x states) the state's chances after each update (``filter``, update by
        update, with the likelihoods looked up for all updates at once)."""
        observations = np.asarray(observations)
        likelihood = np.ones((len(observations), len(self.initial)))
        for part, table in enumerate(self.emission):
            likelihood *= table[:, observations[:, part]].T
        belief, out = self.initial, np.empty_like(likelihood)
        for t in range(len(observations)):
            belief = (belief @ self.transition) * likelihood[t]
            belief = belief / belief.sum()
            out[t] = belief
        return out


class StudentFollower(Follower):
    """A Follower whose cue weights are set at each update by a Student, from the section it believes it is in and
    from its cues' opinions (module docstring). ``section_at``: a function from a place (beats) to the section kind
    there (weight_grid.LiveSection). After each step: ``last_weights``, ``last_up`` (per cue, the chance of "up") and
    ``last_state`` (the likeliest state). With step 0 this is hmm.Follower.step with the fixed set, bit for bit; in
    general it is hmm.follow with the applied weights given per update (tests)."""

    def __init__(self, cues, score_end_beats, initial_bpm, *, start_time, student, section_at, start_position=0.,
                 config=HMMConfig()):
        super().__init__(cues, score_end_beats, initial_bpm, start_time=start_time, start_position=start_position,
                         config=config)
        if len(self.cues) != len(student.centre):
            raise ValueError(f"the student is for {len(student.centre)} cues; the follower has {len(self.cues)}")
        self.student, self.section_at = student, section_at
        self.belief = student.initial
        self.place = float(start_position)                  # the follower's last place estimate
        self.last_weights = student.weights(self.belief)
        self.last_up, self.last_state = student.up(self.belief), int(np.argmax(self.belief))

    def step(self, now, weights=None):
        if weights is not None:
            raise ValueError("the student sets the weights itself")
        config = self.config
        if config.feedback and self._elapsed:  # as Follower.step, line for line
            self.hint += min(1., self._elapsed / config.feedback_time_constant) * (self._mean_tempo - self.hint)
        elapsed = now - self.previous
        if elapsed:
            self._predict(elapsed)
            evidence = []
            for plug in self.cues:
                log_l = plug.cue.log_likelihood(now, self.hint, self.positions)
                evidence.append(None if log_l is None else scaling_function(plug.scaling)(log_l) * elapsed)
            m = self.posterior.sum(axis=0)       # the belief over places, moved to now, before this update's evidence
            spoke = np.array([e is not None for e in evidence])
            agree = np.array([np.nan if e is None else (m @ np.where(m > 0, e, 0.)) / m.sum() / elapsed
                              for e in evidence]).astype(np.float32)        # float32, as the teacher's frames keep it
            section = COARSE_KINDS.index(self.section_at(self.place))
            self.belief = self.student.filter(self.belief, self.student.see(section, spoke, agree))
            weights = self.student.weights(self.belief)
            self.last_weights, self.last_up = weights, self.student.up(self.belief)
            self.last_state = int(np.argmax(self.belief))
            log_weight = np.zeros(len(self.positions))
            for c, e in enumerate(evidence):
                if e is not None:
                    log_weight += e * weights[c]      # Follower.step: scaled log-likelihood * elapsed * weight
            self.posterior *= np.exp(log_weight)[None, :]
        total = self.posterior.sum()
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError("follower lost all probability mass")
        self.posterior /= total
        self._elapsed, self.previous = elapsed, now
        estimate = self._estimate()
        self.place = float(estimate["position_beats"])
        return estimate


def follow_student(times, cues, score_end_beats, bar_starts_beats, initial_bpm, *, start_time, student, section_at,
                   config=HMMConfig()):
    """hmm.follow with a StudentFollower; also per update ``weights`` and ``up`` (x cues) and ``state``."""
    follower = StudentFollower(cues, score_end_beats, initial_bpm, start_time=start_time, student=student,
                               section_at=section_at, config=config)
    times = np.asarray(times, dtype=float)
    n, n_cues = len(times), len(follower.cues)
    out = {key: np.empty(n) for key in KEYS}
    out["weights"], out["up"], out["state"] = np.empty((n, n_cues)), np.empty((n, n_cues)), np.zeros(n, np.int8)
    for frame, now in enumerate(times):
        estimate = follower.step(now)
        for key in KEYS:
            out[key][frame] = estimate[key]
        out["weights"][frame], out["up"][frame] = follower.last_weights, follower.last_up
        out["state"][frame] = follower.last_state
    out["bar_index"] = bar_indices(out["position_beats"], bar_starts_beats, score_end_beats)
    return out


# ---------------------------------------------------------------------------------- fitting on the teacher's frames


def take_labels(z, variant, reference=REFERENCE):
    """One take of a teacher run: per update the state (-1: nothing decided), which cues had a say, and what the
    student would have seen (section, spoke, agree)."""
    variants = [str(v) for v in z["variants"]]
    i = variants.index(variant)
    menu = z["menu"]
    values = [np.unique(menu[:, c]) for c in range(menu.shape[1])]
    level = np.stack([np.searchsorted(v, menu[:, c]) for c, v in enumerate(values)], axis=1)
    centre = level[int(np.flatnonzero((menu == np.asarray(reference)).all(axis=1))[0])]
    best, prior = z["best"][i], z["prior"][i]
    decided = (best >= 0) & (prior > NO_BELIEF)
    lab = level[np.maximum(best, 0)]
    bits = np.ones(lab.shape, dtype=int)
    for c in range(lab.shape[1]):
        known = decided & (lab[:, c] != centre[c])       # the label names a direction for this cue
        last = np.maximum.accumulate(np.where(known, np.arange(len(lab)), -1))
        bits[:, c] = np.where(last >= 0, (lab[:, c] > centre[c])[np.maximum(last, 0)], 1)   # before any: up
    weight = 2 ** np.arange(lab.shape[1] - 1, -1, -1)
    slope = z["slope"][i]
    matters = z["spoke"][i] & (np.abs(np.nan_to_num(slope, nan=0.)) > 1e-6) & decided[:, None]
    return {"state": np.where(decided, bits @ weight, -1), "bits": bits, "matters": matters,
            "section": z["section"].astype(int), "spoke": z["spoke"][i], "agree": z["agree"][i].astype(float)}


def count(takes, edges, inputs, n_states):
    """Add-one counts over the given takes: the states' shares, the transitions, and each input's values per state."""
    initial = np.ones(n_states)
    transition = np.ones((n_states, n_states))
    emission = [np.ones((n_states, n)) for n in sizes(edges, inputs)]
    for take in takes:
        state = take["state"]
        seen = observe(take["section"], take["spoke"], take["agree"], edges, inputs)
        ok = state >= 0
        np.add.at(initial, state[ok], 1)
        pair = ok[:-1] & ok[1:]
        np.add.at(transition, (state[:-1][pair], state[1:][pair]), 1)
        for part, table in enumerate(emission):
            np.add.at(table, (state[ok], seen[ok, part]), 1)
    return (initial / initial.sum(), transition / transition.sum(axis=1, keepdims=True),
            [e / e.sum(axis=1, keepdims=True) for e in emission])


def auc(score, label):
    """The chance that a random "up" update has a higher score than a random "down" one (ties half)."""
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=bool)
    if label.all() or not label.any():
        return np.nan
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    edges = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts, stops = np.concatenate([[0], edges]), np.concatenate([edges, [len(score)]])
    for a, b in zip(starts, stops):          # mean rank within ties
        ranks[order[a:b]] = (a + b + 1) / 2
    n_up, n_down = label.sum(), (~label).sum()
    return float((ranks[label].sum() - n_up * (n_up + 1) / 2) / (n_up * n_down))


def params_of(initial, transition, edges, models, levels=LEVELS, reference=REFERENCE, cues=CUE_ORDER):
    return {"cues": list(cues), "reference": list(reference), "levels": [list(levels[c]) for c in cues],
            "sections": list(COARSE_KINDS), "edges": [np.asarray(e).tolist() for e in edges],
            "initial": np.asarray(initial).tolist(), "transition": np.asarray(transition).tolist(), "models": models}


def fit_takes(takes, base_rates=True):
    """The fitted tables from a list of take_labels: one transition table, and per choice of inputs the emission
    tables and (``base_rates``) each cue's mean chance of "up" over these takes where the cue has an opinion, with
    and without memory."""
    n_cues = takes[0]["bits"].shape[1]
    n_states = 2 ** n_cues
    edges = []
    for c in range(n_cues):
        said = np.concatenate([t["agree"][t["spoke"][:, c], c] for t in takes])
        if not np.isfinite(said).all():
            raise ValueError(f"cue {c}: agree is not a number at {int((~np.isfinite(said)).sum())} updates where it spoke")
        edges.append(np.unique(np.quantile(said, QUANTILES)) if len(said) else np.zeros(0))
    models, initial, transition = {}, None, None
    for inputs in INPUTS:
        initial, transition, emission = count(takes, edges, inputs, n_states)
        models[inputs] = {"emission": [e.tolist() for e in emission], "base_rate": {"memory": [.5] * n_cues,
                                                                                   "no_memory": [.5] * n_cues}}
    params = params_of(initial, transition, edges, models)
    for inputs in INPUTS if base_rates else ():
        for memory in (True, False):
            student = Student(params, inputs, memory)
            total, n = np.zeros(n_cues), np.zeros(n_cues)
            for take in takes:               # each cue's mean chance of "up", over the updates where it has an opinion
                up = student.run(student.see(take["section"], take["spoke"], take["agree"])) @ student.bits
                total, n = total + (up * take["spoke"]).sum(axis=0), n + take["spoke"].sum(axis=0)
            params["models"][inputs]["base_rate"]["memory" if memory else "no_memory"] = (
                total / np.maximum(n, 1)).tolist()
    return params


def held_out(takes, songs):
    """How well each model guesses a cue's direction on songs it was not fitted on (5 folds by song): per choice of
    inputs and memory, per cue, the AUC of the chance of "up" against the label, over the updates where the cue had
    a say; and the share of those updates where the likelier direction is the label's."""
    names = sorted(set(songs))
    fold_of = {s: k % FOLDS for k, s in enumerate(names)}
    n_cues = takes[0]["bits"].shape[1]
    scores = {(i, m): [[] for _ in range(n_cues)] for i in INPUTS for m in (True, False)}
    labels = [[] for _ in range(n_cues)]
    for fold in range(FOLDS):
        train = [t for t, s in zip(takes, songs) if fold_of[s] != fold]
        test = [t for t, s in zip(takes, songs) if fold_of[s] == fold]
        if not train or not test:
            continue
        params = fit_takes(train, base_rates=False)
        for take in test:
            for c in range(n_cues):
                labels[c].append(take["bits"][take["matters"][:, c], c])
            for (inputs, memory), rows in scores.items():
                student = Student(params, inputs, memory)
                up = student.run(student.see(take["section"], take["spoke"], take["agree"])) @ student.bits
                for c in range(n_cues):
                    rows[c].append(up[take["matters"][:, c], c])
    out = {}
    if not labels[0]:                        # fewer songs than it takes to hold any out
        return out
    for (inputs, memory), rows in scores.items():
        key = f"{inputs}, {'memory' if memory else 'no memory'}"
        out[key] = []
        for c in range(n_cues):
            label, score = np.concatenate(labels[c]).astype(bool), np.concatenate(rows[c])
            out[key].append({"auc": auc(score, label), "right": float(np.mean((score > .5) == label)),
                             "share_up": float(label.mean()), "updates": int(len(label))})
    return out


def fit(run, variant="fixed_best"):
    """Fit on every take of a teacher run (which holds training takes only: run_teacher.py's guard)."""
    takes, songs, ids = [], [], []
    for f in sorted((Path(run) / "frames").glob("*.npz")):
        if f.stem.endswith(".tmp"):
            continue
        z = np.load(f)
        takes.append(take_labels(z, variant))
        protocol, song, _ = f.stem.split("__")
        songs.append(f"{protocol}/{song}")
        ids.append(f.stem.replace("__", "/"))
    if not takes:
        raise SystemExit(f"no frames in {run}")
    records = [json.loads(r.read_text()) for r in sorted(Path(run).glob("run_s*.json"))]
    if not records or any(r.get("split") != "train" or r.get("takes") for r in records):
        raise SystemExit(f"{run}: every shard record must be a whole training-split run")
    record = records[0]
    same = {json.dumps([r.get("scaling"), named(r["resources"]["checkpoint"]), r["followers"].get(variant)],
                       sort_keys=True) for r in records}
    if len(same) != 1:
        raise SystemExit(f"{run}: the shards were not run with the same follower and teacher")
    from .run import commit
    params = fit_takes(takes)
    states = np.concatenate([t["state"] for t in takes])
    decided = states >= 0
    n_states = len(params["initial"])
    params.update({
        "what": "the weight student (student.py): an HMM over the direction of the teacher's label per cue, fitted by "
                "counting on the teacher's frames",
        "source": {"run": str(run), "variant": variant, "teacher_commit": record.get("commit"),
                   "fitted_with": commit(),
                   # the follower the labels were made with: a student is only for that one (run_student.py checks)
                   "follower": {"scaling": record.get("scaling") or {"rule": "max", "params_sha256": ""},
                                "checkpoint": named(record["resources"]["checkpoint"])},
                   "takes": len(takes),
                   "songs": len(set(songs)), "updates": int(len(states)), "updates_counted": int(decided.sum()),
                   "takes_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()},
        "states": [state_name(s) for s in range(n_states)],
        "state_share": (np.bincount(states[decided], minlength=n_states) / decided.sum()).tolist(),
        "stay": np.diag(np.asarray(params["transition"])).tolist(),
        "held_out": held_out(takes, songs),
    })
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a teacher run on the training songs (run_teacher.py)")
    parser.add_argument("--variant", default="fixed_best", help="the teacher variant whose labels are learned")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    params = fit(args.run, args.variant)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(params, indent=1) + "\n")
    source = params["source"]
    print(f"{source['takes']} takes, {source['songs']} songs, {source['updates_counted']} of {source['updates']} "
          f"updates counted")
    print("states (harmony, rhythm, melody): share, chance to stay for one more update")
    for name, share, stay in zip(params["states"], params["state_share"], params["stay"]):
        print(f"  {name}  {share:.3f}  {stay:.3f}")
    print("agree bin edges per cue:", [np.round(e, 3).tolist() for e in params["edges"]])
    print("held out (5 folds by song): per cue AUC / share right / share of 'up'")
    for key, rows in params["held_out"].items():
        print(f"  {key:22s} " + "   ".join(f"{c}: {r['auc']:.3f} / {r['right']:.3f} / {r['share_up']:.3f}"
                                           for c, r in zip(params["cues"], rows)))
    for inputs in INPUTS:
        print(f"base rate of 'up' ({inputs}):", {k: np.round(v, 3).tolist()
                                                 for k, v in params["models"][inputs]["base_rate"].items()})
    print(args.out)


if __name__ == "__main__":
    main()
