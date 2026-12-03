"""The weight teacher (2026-12-02; James's "teacher, then student" design for adaptive cue weights).

Which cue weights would have been best at each moment? The teacher is not a model. It is a labelling rule that is
allowed to look at the true place: at every update of the follower (50 ms) it tries a menu of weight settings and
scores each one by how much of the follower's belief that setting would put on the true place. The winning setting
is that moment's label. A student (a small HMM, to be built next) will have to guess the label from what a live
system can see, without the true place.

Nothing here changes hmm.py or any other module. TeacherFollower is a hmm.Follower whose step scores the menu before
it adds the evidence (the pattern of confidence.SurenessFollower).

The menu (ours, agreed with James on 12-02): 5 weights per cue in doubling steps, two steps either side of the best
fixed set of the 11-30 grid (harmony 1, rhythm 0.5, melody 0.5):
    harmony    0.25  0.5  1  2  4
    rhythm     0.125 0.25 0.5 1 2
    melody v2  0.125 0.25 0.5 1 2
5 x 5 x 5 = 125 settings. B5+v2 (1, 1, 0.5) is one of them.

The score of setting k at one update:
    the tempo model first moves the belief to now (hmm.Follower._predict). Then this update's evidence is added with
    setting k's weights, and the score is the log of the share of the belief that lies on the target:
        "place"  the places within half a beat of the true place (ours; metrics.py's "off" uses the same half beat)
        "bar"    the places of the true bar
    One update multiplies the belief by a factor that depends on the place only, so the score needs only the belief
    over places m(x) after the tempo model's move:
        S_k = log sum_{x on target} m(x) e_k(x) - log sum_x m(x) e_k(x),    e_k(x) = exp(sum_c w_kc a_c(x)),
    where a_c is cue c's evidence for this update (its scaled log-likelihood times the elapsed seconds, as hmm.py adds
    it; a cue with no opinion adds nothing). follow_blocks works the same score out the long way (tests).

Who drives the follower (``drive``):
    "oracle"  the best setting of each update is applied, and the follower goes on from there. Its accuracy says how
              far weights that change at every update could take this follower: a greedy ceiling, not a proven one
              (the teacher looks one update ahead, never further)
    "trail"   the setting may change only every ``block`` updates. At each change the teacher takes the setting whose
              scores, summed over the block just finished, were best, and holds it for the next block. It uses the
              truth up to now but cannot look ahead: a test of how long the best setting stays the best
    "fixed"   fixed weights drive the follower, as in any ordinary run; every setting is still scored at every update
              from that follower's own belief. These are labels for the moments a real follower meets, including the
              stretches where it is lost

``reach`` (ours): how many level steps from the menu's centre a setting may be, per cue. The default is the whole menu;
reach 1 leaves the 27 settings within one doubling of the best fixed set ("near" variants in run_teacher.py): a teacher
that may only nudge the weights. Every setting is scored either way; only the pick is limited.

Also kept per update, because a student will need it and it cannot be rebuilt without running the follower again:
``agree``, per cue, the mean of the cue's scaled log-likelihood over the places the follower believes in before the
update (0: the believed places are the cue's favourites; more negative: the cue would rather be elsewhere). It uses no
truth: a live system can see it.

What one update can and cannot say (the reason for "trail" and for follow_blocks): the score's slope along cue c's
weight is (cue c's mean evidence on the target) - (its mean evidence over the whole belief). Within one update the
evidence is small, so the score is close to a straight line in each weight, and the best setting sits at the edge of
the menu for every cue that has an opinion: the highest weight when the cue likes the true place better than the
places the follower believes in, the lowest when it does not. So the per-update label mostly says, per cue, "helps
now" or "hurts now". How large a weight should be is not something one update can say: trusting a cue too much costs
later, when it goes wrong and the follower cannot get back (RESULTS_weight_grid_2026-11-30.md).

Labelled choices (all ours):
  - the menu, its centre, and that the lowest level is not zero (a cue is never switched off);
  - the two targets, and the half beat;
  - ties: settings whose scores are within 1e-9 of the best count as tied (a cue with no opinion ties all its
    levels). Among tied settings the teacher keeps its previous pick, else the tied setting the fewest level steps
    away from it, else the first in menu order. The first pick starts from the menu's centre;
  - when the target has no belief at all, or lies off the place grid, nothing is decided and the setting stays;
  - the true place between two data instants (every 0.1 s) is interpolated, as run.py's heads mode does;
  - "trail" sums one-update scores along its own path; it does not re-run the block.
"""
from __future__ import annotations

import copy

import numpy as np

from .hmm import KEYS, Follower, HMMConfig, bar_indices
from .scaling import function as scaling_function

CUE_ORDER = ("harmony", "rhythm", "melody_v2")      # the order the evidence is added (followers.py: B5+v2's order)
LEVELS = {"harmony": (.25, .5, 1., 2., 4.), "rhythm": (.125, .25, .5, 1., 2.), "melody_v2": (.125, .25, .5, 1., 2.)}
REFERENCE = (1., .5, .5)        # the best fixed set of the 11-30 grid: the menu's centre
B5V2 = (1., 1., .5)
TARGETS = ("place", "bar")
OTHER_TARGET = {"place": "bar", "bar": "place"}
HALF_BEAT = .5                  # "place": how far from the true place still counts, in beats
MARGIN = 1e-9                   # scores this close to the best count as tied
DRIVES = ("oracle", "trail", "fixed")
PER_UPDATE = ("applied", "best", "alt_best", "prior", "mass", "gain")
PER_CUE = ("spoke", "slope", "agree")


class Menu:
    """The weight settings the teacher tries: every combination of each cue's values.

    values[c]   cue c's weights, rising
    weights[k]  setting k's weight per cue; k counts with the last cue fastest
    levels[k]   setting k's level per cue (0 = the cue's lowest weight)"""

    def __init__(self, levels=None, cues=CUE_ORDER):
        levels = LEVELS if levels is None else levels
        self.cues = tuple(cues)
        self.values = [np.asarray(levels[c], dtype=float) for c in self.cues]
        for cue, v in zip(self.cues, self.values):
            if v.ndim != 1 or not len(v) or np.any(v <= 0) or np.any(np.diff(v) <= 0):
                raise ValueError(f"{cue}: the menu needs rising, positive weights (a zero weight skips the cue in "
                                 f"hmm.Follower.step), got {v}")
        shape = tuple(len(v) for v in self.values)
        self.levels = np.indices(shape).reshape(len(shape), -1).T
        self.weights = np.stack([v[self.levels[:, c]] for c, v in enumerate(self.values)], axis=1)

    def __len__(self):
        return len(self.weights)

    def find(self, weights):
        """The number of the setting with exactly these weights."""
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(self.cues),):
            raise ValueError(f"one weight per cue {self.cues}, got {weights}")
        hit = np.flatnonzero((self.weights == weights).all(axis=1))
        if len(hit) != 1:
            raise ValueError(f"{tuple(weights)} is not a setting of the menu")
        return int(hit[0])

    def label(self, k):
        return "/".join(f"{w:g}" for w in self.weights[k])

    def record(self):
        return {"cues": list(self.cues), "values": [v.tolist() for v in self.values], "settings": len(self)}


class Truth:
    """The true place at any time, and the places that count as right there.

    times, position_beats   the annotation on the data grid (follower_data: data["times"], truth_position_beats)
    bar_starts_beats        where each bar of the unfolded chart starts
    score_end_beats         the end of the chart, as the run gives it to the follower"""

    def __init__(self, times, position_beats, bar_starts_beats, score_end_beats):
        self.times, self.position = np.asarray(times, dtype=float), np.asarray(position_beats, dtype=float)
        self.bars, self.end = np.asarray(bar_starts_beats, dtype=float), float(score_end_beats)
        if len(self.times) != len(self.position) or len(self.times) < 1 or np.any(np.diff(self.times) <= 0):
            raise ValueError("the truth needs rising times and one place per time")

    def place(self, now):
        return float(np.interp(now, self.times, self.position))

    def window(self, target, now, positions):
        """(lo, hi): positions[lo:hi] are the places that count as right at ``now`` (hi <= lo: none on the grid)."""
        x = self.place(now)
        if target == "place":
            return (int(np.searchsorted(positions, x - HALF_BEAT - 1e-9, side="left")),
                    int(np.searchsorted(positions, x + HALF_BEAT + 1e-9, side="right")))
        if target != "bar":
            raise ValueError(f"unknown target {target!r}; known: {TARGETS}")
        bar = int(np.searchsorted(self.bars, x, side="right")) - 1
        if bar < 0 or x >= self.end:
            return 0, 0
        stop = self.bars[bar + 1] if bar + 1 < len(self.bars) else self.end  # a bar line belongs to the bar after it
        return (int(np.searchsorted(positions, self.bars[bar] - 1e-9, side="left")),
                int(np.searchsorted(positions, min(stop, self.end) - 1e-9, side="left")))


def nearest_tied(values, current, levels, margin=MARGIN, allowed=None):
    """The setting to take: ``current`` if its value is within ``margin`` of the best; else, among the settings that
    are, the one the fewest level steps from ``current`` (the first of those in menu order). ``current`` when no
    value is finite. ``allowed``: a mask over the settings; the others cannot be taken (``current`` must be allowed)."""
    if allowed is not None:
        values = np.where(allowed, values, -np.inf)
    best = np.max(values)
    if not np.isfinite(best):
        return int(current)
    if values[current] >= best - margin:
        return int(current)
    tied = np.flatnonzero(values >= best - margin)
    return int(tied[np.argmin(np.abs(levels[tied] - levels[current]).sum(axis=1))])


def log_target_mass(follower, truth, target, now):
    """Log of the share of ``follower``'s belief on the target at ``now`` (-inf: none; NaN: no target on the grid)."""
    lo, hi = truth.window(target, now, follower.positions)
    if hi <= lo:
        return np.nan
    m = follower.posterior.sum(axis=0)
    with np.errstate(divide="ignore"):
        return float(np.log(m[lo:hi].sum()) - np.log(m.sum()))


class TeacherFollower(Follower):
    """A Follower that scores every setting of the menu at each update and applies one of them (module docstring).

    After each step, ``last`` holds for that update:
      applied   the setting whose weights were used
      best      the label: the best setting by ``target`` from this follower's belief (-1: nothing to decide)
      alt_best  the best setting by the other target, from the same belief (-1: nothing to decide)
      spoke     per cue: did it give an opinion
      slope     per cue: d score / d weight at the reference setting, per second of evidence (NaN: silent cue)
      agree     per cue: its mean scaled log-likelihood over the belief before the update (NaN: silent cue)
      prior     log share of the belief on the target after the tempo model's move, before any evidence
      mass      the same after the applied setting's evidence
      gain      the best setting's score minus the applied setting's (0 when the best is applied)
      scores    every setting's score, or None
    With drive "fixed" the trajectory is hmm.Follower.step's with those weights, bit for bit; with any drive it is
    hmm.follow's with the applied weights given per update (tests)."""

    def __init__(self, cues, score_end_beats, initial_bpm, *, start_time, truth, menu=None, drive="oracle",
                 fixed=REFERENCE, reference=REFERENCE, target="place", block=1, reach=None, margin=MARGIN,
                 start_position=0., config=HMMConfig()):
        super().__init__(cues, score_end_beats, initial_bpm, start_time=start_time, start_position=start_position,
                         config=config)
        self.truth, self.menu = truth, Menu() if menu is None else menu
        if len(self.cues) != len(self.menu.cues):
            raise ValueError(f"the menu is for the cues {self.menu.cues}; the follower has {len(self.cues)}")
        if drive not in DRIVES or target not in TARGETS:
            raise ValueError(f"drive {drive!r} (known: {DRIVES}), target {target!r} (known: {TARGETS})")
        if drive == "trail" and block < 1:
            raise ValueError("trail needs a block of at least one update")
        self.drive, self.target, self.block, self.margin = drive, target, int(block), float(margin)
        self.reference = self.menu.find(reference)
        steps = np.abs(self.menu.levels - self.menu.levels[self.reference]).max(axis=1)
        self.allowed = None if reach is None else steps <= int(reach)   # the settings the teacher may pick
        self.applied = self.menu.find(fixed) if drive == "fixed" else self.reference
        self.label = self.reference                     # the last label; ties stay with it
        self._sum, self._scored, self._in_block = np.zeros(len(self.menu)), 0, 0
        self.last = None

    def step(self, now, weights=None):
        if weights is not None:
            raise ValueError("the teacher sets the weights itself")
        config = self.config
        if config.feedback and self._elapsed:  # as Follower.step, line for line
            self.hint += min(1., self._elapsed / config.feedback_time_constant) * (self._mean_tempo - self.hint)
        elapsed = now - self.previous
        n = len(self.cues)
        last = {"best": -1, "alt_best": -1, "spoke": np.zeros(n, bool), "slope": np.full(n, np.nan),
                "agree": np.full(n, np.nan), "prior": np.nan, "mass": np.nan, "gain": np.nan, "scores": None}
        if elapsed:
            self._predict(elapsed)
            evidence = []
            for plug in self.cues:
                log_l = plug.cue.log_likelihood(now, self.hint, self.positions)
                evidence.append(None if log_l is None else scaling_function(plug.scaling)(log_l) * elapsed)
            self._judge(now, elapsed, evidence, last)
            weights = self.menu.weights[self.applied]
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
        last["applied"] = self.applied
        self.last = last
        return self._estimate()

    # ------------------------------------------------------------------------------------------- the teacher's part

    def _totals(self, m, rows):
        """sum_x m(x) e_k(x) for every setting k: one matrix product instead of a row of exponentials per setting.
        ``rows[c]``: exp(level weight * evidence) per level of cue c, or None for a silent cue."""
        full = [np.ones((len(v), len(m))) if r is None else r for v, r in zip(self.menu.values, rows)]
        if len(full) == 1:
            return full[0] @ m
        rest = full[1]
        for r in full[2:]:
            rest = (rest[:, None, :] * r[None, :, :]).reshape(-1, len(m))
        return ((full[0] * m) @ rest.T).ravel()

    def _on_target(self, m, evidence, lo, hi):
        """sum_{x in [lo, hi)} m(x) e_k(x) for every setting k (the target is a handful of places: done directly)."""
        exponent = np.zeros((len(self.menu), hi - lo))
        for c, e in enumerate(evidence):
            if e is not None:
                exponent += np.outer(self.menu.weights[:, c], e[lo:hi])
        return np.exp(exponent) @ m[lo:hi]

    def _scores(self, target, now, m, evidence, log_total):
        """(every setting's score or None, the log share of ``m`` on the target, the target's (lo, hi))."""
        lo, hi = self.truth.window(target, now, self.positions)
        if hi <= lo:
            return None, np.nan, (lo, hi)
        inside = m[lo:hi].sum()
        if not inside > 0:
            return None, -np.inf, (lo, hi)
        with np.errstate(divide="ignore"):
            scores = np.log(self._on_target(m, evidence, lo, hi)) - log_total
        return (scores if np.isfinite(scores.max()) else None), float(np.log(inside) - np.log(m.sum())), (lo, hi)

    def _slopes(self, m, evidence, lo, hi, elapsed):
        """Per cue: d score / d weight at the reference setting, per second of evidence: the cue's mean evidence on
        the target minus its mean over the whole belief (after the reference setting's evidence)."""
        reference = self.menu.weights[self.reference]
        exponent = np.zeros(len(m))
        for c, e in enumerate(evidence):
            if e is not None:
                exponent += e * reference[c]
        q = m * np.exp(exponent)
        inside = q[lo:hi]
        out = np.full(len(evidence), np.nan)
        if inside.sum() > 0:
            for c, e in enumerate(evidence):
                if e is not None:
                    out[c] = ((inside @ e[lo:hi]) / inside.sum() - (q @ e) / q.sum()) / elapsed
        return out

    def _judge(self, now, elapsed, evidence, last):
        """Score every setting for this update (into ``last``) and set ``applied``, the setting to use."""
        m = self.posterior.sum(axis=0)          # the belief over places, moved to now, before this update's evidence
        last["spoke"] = np.array([e is not None for e in evidence])
        last["agree"] = np.array([np.nan if e is None else (m @ e) / m.sum() / elapsed for e in evidence])
        rows = [None if e is None else np.exp(np.outer(v, e)) for v, e in zip(self.menu.values, evidence)]
        log_total = np.log(self._totals(m, rows))
        scores, last["prior"], (lo, hi) = self._scores(self.target, now, m, evidence, log_total)
        if scores is not None:
            self.label = nearest_tied(scores, self.label, self.menu.levels, self.margin, self.allowed)
            last["best"], last["scores"] = self.label, scores
            last["slope"] = self._slopes(m, evidence, lo, hi, elapsed)
            other, _, _ = self._scores(OTHER_TARGET[self.target], now, m, evidence, log_total)
            if other is not None:
                last["alt_best"] = nearest_tied(other, self.label, self.menu.levels, self.margin, self.allowed)
        if self.drive == "oracle":
            if scores is not None:
                self.applied = self.label
        elif self.drive == "trail":
            if self._in_block == self.block:        # a new block starts: take the best of the block just finished
                if self._scored:
                    self.applied = nearest_tied(self._sum, self.applied, self.menu.levels, self.margin,
                                                self.allowed)
                self._sum[:], self._scored, self._in_block = 0., 0, 0
            self._in_block += 1
            if scores is not None:
                self._sum += scores
                self._scored += 1
        if scores is None:
            last["mass"] = last["prior"]            # -inf (no belief on the target) or NaN (no target on the grid)
        else:
            last["mass"], last["gain"] = scores[self.applied], scores[self.label] - scores[self.applied]


def follow_teacher(times, cues, score_end_beats, bar_starts_beats, initial_bpm, *, start_time, truth,
                   config=HMMConfig(), **teacher):
    """hmm.follow with a TeacherFollower (``teacher``: its menu, drive, fixed, reference, target, block, reach,
    margin). One array per estimate, ``bar_index``, and per update: PER_UPDATE, PER_CUE (updates x cues), ``scores``
    (updates x settings; NaN where nothing was decided) and ``weights`` (the applied weights)."""
    follower = TeacherFollower(cues, score_end_beats, initial_bpm, start_time=start_time, truth=truth,
                               config=config, **teacher)
    times = np.asarray(times, dtype=float)
    n, settings, n_cues = len(times), len(follower.menu), len(follower.cues)
    out = {key: np.empty(n) for key in KEYS}
    for key in ("applied", "best", "alt_best"):
        out[key] = np.full(n, -1, dtype=np.int16)
    for key in ("prior", "mass", "gain"):
        out[key] = np.full(n, np.nan, dtype=np.float32)
    out["spoke"] = np.zeros((n, n_cues), dtype=bool)
    out["slope"] = np.full((n, n_cues), np.nan, dtype=np.float32)
    out["agree"] = np.full((n, n_cues), np.nan, dtype=np.float32)
    out["scores"] = np.full((n, settings), np.nan, dtype=np.float32)
    for frame, now in enumerate(times):
        estimate = follower.step(now)
        for key in KEYS:
            out[key][frame] = estimate[key]
        last = follower.last
        for key in PER_UPDATE:
            out[key][frame] = last[key]
        for key in PER_CUE:
            out[key][frame] = last[key]
        if last["scores"] is not None:
            out["scores"][frame] = last["scores"]
    out["bar_index"] = bar_indices(out["position_beats"], bar_starts_beats, score_end_beats)
    out["weights"] = follower.menu.weights[out["applied"]]
    out["menu"] = follower.menu
    return out


# ---------------------------------------------------------------- the same teacher the long way, with look-ahead


def clone(follower):
    """A copy that can be stepped on its own. The cues are shared: they keep nothing between calls that depends on
    the order of the calls (cues/harmony.py caches the chord of each place for one grid array, by its identity)."""
    twin = copy.copy(follower)
    twin.posterior = follower.posterior.copy()
    return twin


def follow_blocks(times, cues, score_end_beats, bar_starts_beats, initial_bpm, *, start_time, truth,
                  config=HMMConfig(), menu=None, reference=REFERENCE, target="place", block=1, margin=MARGIN):
    """The teacher with look-ahead inside a block, worked out the long way: for each block of ``block`` updates, every
    setting is really followed through the block on a copy of the follower (hmm.Follower.step with that setting's
    weights), its score is the mean log share of the belief on the target over the block's updates, and the best
    setting (nearest_tied) is then followed for real.

    block = 1 is TeacherFollower's drive "oracle" without its shortcut: the two must agree (tests). A larger block
    makes a setting earn its place over the whole block, with the truth of the whole block known in advance, so it is
    an upper bound for weights that change that slowly. Cost: one ordinary run per setting (125x), whatever the
    block; too much for whole takes on the Mac.

    Returns the estimates, ``bar_index``, ``applied`` (the setting used at each update), ``scores`` (blocks x
    settings) and ``block_start`` (the first update of each block)."""
    menu = Menu() if menu is None else menu
    times = np.asarray(times, dtype=float)
    driver = Follower(cues, score_end_beats, initial_bpm, start_time=start_time, config=config)
    current = menu.find(reference)
    out = {key: np.empty(len(times)) for key in KEYS}
    out["applied"] = np.zeros(len(times), dtype=np.int16)
    starts, all_scores = [], []
    for first in range(0, len(times), block):
        frames = range(first, min(first + block, len(times)))
        scores = np.full(len(menu), np.nan)
        for k in range(len(menu)):
            twin = clone(driver)
            logs = []
            for frame in frames:
                twin.step(times[frame], menu.weights[k])
                logs.append(log_target_mass(twin, truth, target, times[frame]))
            logs = np.array(logs)
            if np.isfinite(logs).any() or np.isneginf(logs).any():
                scores[k] = logs[~np.isnan(logs)].mean()
        if not np.isnan(scores).any():
            current = nearest_tied(scores, current, menu.levels, margin)
        starts.append(first)
        all_scores.append(scores)
        for frame in frames:
            estimate = driver.step(times[frame], menu.weights[current])
            for key in KEYS:
                out[key][frame] = estimate[key]
            out["applied"][frame] = current
    out["bar_index"] = bar_indices(out["position_beats"], bar_starts_beats, score_end_beats)
    out["scores"], out["block_start"] = np.array(all_scores), np.array(starts)
    out["weights"] = menu.weights[out["applied"]]
    return out
