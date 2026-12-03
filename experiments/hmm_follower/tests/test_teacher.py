"""The weight teacher (teacher.py): fast, no dataset needed (toy cues on a short made-up chart).

  cd experiments && yamaha_timing/.venv/bin/python -m unittest hmm_follower.tests.test_teacher
"""
from __future__ import annotations

import unittest

import numpy as np

from hmm_follower.hmm import KEYS, Follower, Plugged, follow
from hmm_follower.teacher import (B5V2, HALF_BEAT, REFERENCE, Menu, TeacherFollower, Truth, clone, follow_blocks,
                                  follow_teacher, log_target_mass, nearest_tied)

END, BPM, STEP = 64., 120., .05
BARS = np.arange(0., END, 4.)


class Toy:
    """A cue with made-up log-likelihoods: a bump that follows the true place (or a wrong one), plus noise that
    changes with time; silent now and then. Nothing is kept between calls."""

    def __init__(self, seed, sharpness, offset=0., noise=.5, silent_every=0):
        self.seed, self.sharpness, self.offset, self.noise, self.silent_every = seed, sharpness, offset, noise, silent_every

    def log_likelihood(self, now, bpm, positions):
        k = int(round(now * 20))
        if self.silent_every and k % self.silent_every == 0:
            return None
        rng = np.random.default_rng(self.seed * 100003 + k)
        centre = now * BPM / 60. + self.offset + (4. if (self.seed + k // 40) % 5 == 0 else 0.)  # wrong for 2 s now and then
        return -self.sharpness * np.minimum(np.abs(positions - centre), 6.) + self.noise * rng.normal(size=len(positions))


def toy_cues():
    return [Plugged(Toy(1, 1.5, silent_every=3)), Plugged(Toy(2, .8, offset=.25)), Plugged(Toy(3, .4, silent_every=7))]


def toy_truth(seconds=12.):
    times = np.round(np.arange(0., seconds + 1e-9, .1), 6)
    return Truth(times, times * BPM / 60. * 1.03, BARS, END)   # the band plays 3% faster than the start tempo


def update_times(seconds=12.):
    return np.round(np.arange(STEP, seconds + 1e-9, STEP), 6)


def teach(drive="oracle", times=None, **more):
    times = update_times() if times is None else times
    return follow_teacher(times, toy_cues(), END, BARS, BPM, start_time=0., truth=toy_truth(), drive=drive, **more)


class MenuAndRules(unittest.TestCase):
    def test_menu(self):
        menu = Menu()
        self.assertEqual(len(menu), 125)
        self.assertEqual(menu.find(REFERENCE), 62)           # the centre: level 2 of every cue
        np.testing.assert_array_equal(menu.levels[62], [2, 2, 2])
        np.testing.assert_array_equal(menu.weights[menu.find(B5V2)], B5V2)
        np.testing.assert_array_equal(menu.levels[menu.find(B5V2)], [2, 3, 2])
        np.testing.assert_array_equal(menu.weights[0], [.25, .125, .125])
        np.testing.assert_array_equal(menu.weights[1], [.25, .125, .25])      # the last cue counts fastest
        np.testing.assert_array_equal(menu.weights[124], [4., 2., 2.])
        self.assertEqual(menu.label(62), "1/0.5/0.5")
        with self.assertRaises(ValueError):
            menu.find((1., .5, .3))
        with self.assertRaises(ValueError):
            Menu({"harmony": (0., 1.), "rhythm": (1.,), "melody_v2": (1.,)})

    def test_ties_stay_then_move_the_least(self):
        menu = Menu()
        values = np.zeros(125)
        self.assertEqual(nearest_tied(values, 62, menu.levels), 62)              # all tied: stay
        values[:] = -1.
        values[[menu.find((4., .5, .5)), menu.find((4., 2., 2.))]] = 0.
        self.assertEqual(nearest_tied(values, 62, menu.levels), menu.find((4., .5, .5)))   # the nearer of two
        values[62] = -1e-12
        self.assertEqual(nearest_tied(values, 62, menu.levels), 62)              # within the margin: stay
        self.assertEqual(nearest_tied(np.full(125, -np.inf), 7, menu.levels), 7)

    def test_windows(self):
        truth = toy_truth()
        positions = np.arange(int(END * 8) + 1) / 8.
        x = truth.place(1.)
        lo, hi = truth.window("place", 1., positions)
        inside = np.abs(positions - x) <= HALF_BEAT + 1e-9
        np.testing.assert_array_equal(np.flatnonzero(inside), np.arange(lo, hi))
        lo, hi = truth.window("bar", 1., positions)      # 1 s at 123.6 BPM = beat 2.06: bar 0 = places [0, 4)
        self.assertEqual((positions[lo], positions[hi - 1]), (0., 3.875))
        late = Truth([0., 1.], [70., 71.], BARS, END)    # past the end of the chart: no bar, no place on the grid
        self.assertEqual(late.window("bar", .5, positions), (0, 0))
        lo, hi = late.window("place", .5, positions)
        self.assertTrue(hi <= lo)


class SameAsTheFollower(unittest.TestCase):
    def test_fixed_drive_is_the_plain_follower(self):
        """With fixed weights the teacher only watches: every estimate equals hmm.follow's, bit for bit."""
        times = update_times()
        for weights in (REFERENCE, B5V2):
            taught = teach("fixed", fixed=weights)
            plain = follow(times, [Plugged(p.cue, w) for p, w in zip(toy_cues(), weights)], END, BARS, BPM,
                           start_time=0.)
            for key in (*KEYS, "bar_index"):
                np.testing.assert_array_equal(taught[key], plain[key], err_msg=key)
            self.assertTrue((taught["applied"] == Menu().find(weights)).all())

    def test_any_drive_is_follow_with_the_applied_weights(self):
        """The teacher's trajectory is hmm.follow's with the applied weights given per update, bit for bit."""
        times = update_times()
        for drive, more in (("oracle", {}), ("oracle", {"target": "bar"}), ("trail", {"block": 10})):
            taught = teach(drive, **more)
            plain = follow(times, toy_cues(), END, BARS, BPM, start_time=0., weights=taught["weights"])
            for key in (*KEYS, "bar_index"):
                np.testing.assert_array_equal(taught[key], plain[key], err_msg=f"{drive} {key}")
            self.assertGreater(len(np.unique(taught["applied"])), 2, drive)      # it really did change the weights


class Scores(unittest.TestCase):
    def test_scores_are_the_real_update(self):
        """Each setting's score from the shortcut equals the log share of the belief on the target after really
        stepping a copy of the follower with that setting's weights."""
        truth, menu, times = toy_truth(), Menu(), update_times(6.)
        for target in ("place", "bar"):
            teacher = TeacherFollower(toy_cues(), END, BPM, start_time=0., truth=truth, drive="oracle", target=target)
            for frame, now in enumerate(times):
                before = clone(teacher)
                before.__class__ = Follower                # a plain follower in the teacher's state
                teacher.step(now)
                if frame % 7:
                    continue
                scores = teacher.last["scores"]
                self.assertIsNotNone(scores)
                for k in (0, 31, 62, 67, 93, 124, int(teacher.last["best"])):
                    twin = clone(before)
                    twin.step(now, menu.weights[k])
                    self.assertAlmostEqual(scores[k], log_target_mass(twin, truth, target, now), places=10)
                self.assertAlmostEqual(teacher.last["mass"], log_target_mass(teacher, truth, target, now), places=10)
                self.assertAlmostEqual(teacher.last["prior"], log_target_mass(_moved(before, now), truth, target, now),
                                       places=10)

    def test_totals_shortcut(self):
        """The matrix-product shortcut for sum_x m(x) e_k(x) equals the plain sum, with and without a silent cue."""
        teacher = TeacherFollower(toy_cues(), END, BPM, start_time=0., truth=toy_truth())
        rng = np.random.default_rng(0)
        m = rng.random(513)
        for silent in ((), (0,), (0, 2)):
            evidence = [None if c in silent else -rng.random(513) for c in range(3)]
            rows = [None if e is None else np.exp(np.outer(v, e)) for v, e in zip(teacher.menu.values, evidence)]
            plain = np.array([(m * np.exp(sum(w * e for w, e in zip(setting, evidence) if e is not None))).sum()
                              for setting in teacher.menu.weights])
            np.testing.assert_allclose(teacher._totals(m, rows), plain, rtol=1e-12)

    def test_slope_is_the_scores_slope(self):
        """``slope`` is d score / d weight at the reference setting (per second): checked against a small step."""
        truth, times = toy_truth(), update_times(4.)
        teacher = TeacherFollower(toy_cues(), END, BPM, start_time=0., truth=truth, drive="fixed")
        checked = 0
        for now in times:
            before = clone(teacher)
            before.__class__ = Follower
            teacher.step(now)
            slope, spoke = teacher.last["slope"], teacher.last["spoke"]
            for c in range(3):
                if not spoke[c]:
                    self.assertTrue(np.isnan(slope[c]))
                    continue
                up, down = np.array(REFERENCE), np.array(REFERENCE)
                up[c] += 1e-4
                down[c] -= 1e-4
                a, b = clone(before), clone(before)
                a.step(now, up)
                b.step(now, down)
                numeric = (log_target_mass(a, truth, "place", now) - log_target_mass(b, truth, "place", now)) / 2e-4
                self.assertAlmostEqual(slope[c] * STEP, numeric, places=6)
                checked += 1
        self.assertGreater(checked, 100)

    def test_the_best_is_the_best_and_silent_cues_tie(self):
        taught = teach("oracle")
        menu = taught["menu"]
        decided = taught["best"] >= 0
        self.assertGreater(decided.mean(), .95)
        scores = taught["scores"][decided].astype(float)
        best = scores[np.arange(len(scores)), taught["best"][decided]]
        self.assertTrue((best >= scores.max(axis=1) - 1e-6).all())           # float32 storage
        np.testing.assert_array_equal(taught["applied"][decided], taught["best"][decided])
        self.assertTrue((taught["gain"][decided] == 0).all())
        # a silent cue's level does not change while it is silent (its levels tie, and ties stay)
        levels = menu.levels[taught["applied"]]
        for c in range(3):
            silent = ~taught["spoke"][1:, c] & decided[1:]
            self.assertTrue((levels[1:, c][silent] == levels[:-1, c][silent]).all())

    def test_fixed_drive_still_labels(self):
        fixed, oracle = teach("fixed"), teach("oracle")
        self.assertTrue((fixed["applied"] == 62).all())
        self.assertTrue((fixed["gain"][fixed["best"] >= 0] >= 0).all())
        self.assertGreater((fixed["best"] != 62).mean(), .5)                 # the labels are not the fixed setting
        np.testing.assert_array_equal(fixed["best"][:1], oracle["best"][:1])  # same belief at the first update


class NearAndAgree(unittest.TestCase):
    def test_reach_limits_the_pick_not_the_scores(self):
        near, full = teach("oracle", reach=1), teach("oracle")
        menu = near["menu"]
        steps = np.abs(menu.levels - menu.levels[62]).max(axis=1)
        self.assertEqual(int((steps <= 1).sum()), 27)
        self.assertTrue((steps[near["applied"]] <= 1).all())
        self.assertTrue((steps[near["best"][near["best"] >= 0]] <= 1).all())
        self.assertGreater((steps[full["applied"]] == 2).mean(), .5)          # the full teacher goes to the edge
        np.testing.assert_array_equal(near["scores"][:1], full["scores"][:1])  # every setting is still scored
        decided = near["best"] >= 0
        scores = np.where(steps <= 1, near["scores"][decided].astype(float), -np.inf)
        best = scores[np.arange(decided.sum()), near["best"][decided]]
        self.assertTrue((best >= scores.max(axis=1) - 1e-6).all())
        plain = follow(update_times(), toy_cues(), END, BARS, BPM, start_time=0., weights=near["weights"])
        np.testing.assert_array_equal(near["position_beats"], plain["position_beats"])

    def test_agree_is_the_cues_mean_evidence_over_the_belief(self):
        truth, times = toy_truth(), update_times(3.)
        teacher = TeacherFollower(toy_cues(), END, BPM, start_time=0., truth=truth, drive="fixed")
        for now in times:
            before = _moved(_plain(teacher), now)                     # the belief moved to now, no evidence
            m = before.posterior.sum(axis=0)
            teacher.step(now)
            for c, plug in enumerate(teacher.cues):
                log_l = plug.cue.log_likelihood(now, before.hint, before.positions)
                if log_l is None:
                    self.assertTrue(np.isnan(teacher.last["agree"][c]))
                else:
                    self.assertAlmostEqual(teacher.last["agree"][c], float(m @ (log_l - log_l.max()) / m.sum()),
                                           places=9)
                    self.assertLessEqual(teacher.last["agree"][c], 1e-12)


class Trail(unittest.TestCase):
    def test_changes_only_at_block_starts_from_the_last_blocks_sums(self):
        taught = teach("trail", block=10)
        applied, scores, menu = taught["applied"], taught["scores"].astype(float), taught["menu"]
        self.assertTrue((applied[:10] == 62).all())                           # the first block: the reference
        for first in range(10, len(applied), 10):
            self.assertEqual(len(np.unique(applied[first:first + 10])), 1)
            rows = scores[first - 10:first]
            total = rows[~np.isnan(rows).any(axis=1)].sum(axis=0)
            self.assertGreaterEqual(total[applied[first]], total.max() - 1e-4)  # float32 storage
        self.assertGreater(len(np.unique(applied)), 2)
        del menu


class LongWay(unittest.TestCase):
    def test_block_of_one_is_the_oracle(self):
        """follow_blocks with block 1 (every setting really followed) picks what the shortcut picks, and so follows
        the same trajectory bit for bit."""
        times = update_times(3.)
        menu = Menu({"harmony": (.25, 1., 4.), "rhythm": (.125, .5, 2.), "melody_v2": (.125, .5, 2.)})
        for target in ("place", "bar"):
            fast = teach("oracle", times=times, menu=menu, target=target)
            slow = follow_blocks(times, toy_cues(), END, BARS, BPM, start_time=0., truth=toy_truth(), menu=menu,
                                 target=target, block=1)
            np.testing.assert_array_equal(fast["applied"], slow["applied"])
            for key in (*KEYS, "bar_index"):
                np.testing.assert_array_equal(fast[key], slow[key], err_msg=key)
            np.testing.assert_allclose(fast["scores"].astype(float), slow["scores"], rtol=0, atol=2e-5)  # float32

    def test_longer_blocks_follow_their_pick(self):
        times = update_times(2.)
        menu = Menu({"harmony": (.25, 4.), "rhythm": (.125, 2.), "melody_v2": (.5,)})
        slow = follow_blocks(times, toy_cues(), END, BARS, BPM, start_time=0., truth=toy_truth(), menu=menu,
                             reference=(.25, .125, .5), block=8)
        plain = follow(times, toy_cues(), END, BARS, BPM, start_time=0., weights=slow["weights"])
        np.testing.assert_array_equal(slow["position_beats"], plain["position_beats"])
        for b, first in enumerate(slow["block_start"]):
            self.assertEqual(len(np.unique(slow["applied"][first:first + 8])), 1)
            self.assertGreaterEqual(slow["scores"][b][slow["applied"][first]], slow["scores"][b].max() - 1e-9)


def _plain(follower):
    """A plain hmm.Follower in ``follower``'s state."""
    twin = clone(follower)
    twin.__class__ = Follower
    return twin


def _moved(follower, now):
    """``follower`` after the tempo model's move to ``now``, with no evidence added."""
    twin = clone(follower)
    twin.cues = []
    twin.step(now)
    return twin


if __name__ == "__main__":
    unittest.main()
