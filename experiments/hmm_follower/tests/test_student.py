"""The weight student (student.py): fast, no dataset needed (made-up labels and toy cues).

  cd experiments && yamaha_timing/.venv/bin/python -m unittest hmm_follower.tests.test_student
"""
from __future__ import annotations

import unittest

import numpy as np

from hmm_follower.hmm import KEYS, Plugged, follow
from hmm_follower.sections import COARSE_KINDS
from hmm_follower.student import (INPUTS, Student, auc, count, fit_takes, follow_student, held_out, observe, sizes,
                                  state_bits, state_name, take_labels)
from hmm_follower.teacher import REFERENCE, Menu
from hmm_follower.tests.test_teacher import BARS, BPM, END, toy_cues, update_times

EDGES = [np.array([-2., -1., -.5]), np.array([-1.]), np.array([-3., -.2])]


def made_up_takes(n_takes=12, n=4000, seed=0):
    """Takes drawn from a known 8-state chain whose state shows in the inputs: a cue that is "down" has a say less
    often and a lower agree."""
    rng = np.random.default_rng(seed)
    bits = state_bits()
    stay = .9
    transition = np.full((8, 8), (1 - stay) / 7)
    np.fill_diagonal(transition, stay)
    takes = []
    for _ in range(n_takes):
        state = np.empty(n, dtype=int)
        state[0] = rng.integers(8)
        for t in range(1, n):
            state[t] = state[t - 1] if rng.random() < stay else rng.choice(np.delete(np.arange(8), state[t - 1]))
        up = bits[state]                                             # (n, 3)
        spoke = rng.random((n, 3)) < np.where(up == 1, .9, .6)
        agree = np.where(up == 1, -rng.exponential(.4, (n, 3)), -rng.exponential(2., (n, 3)))
        section = (state % 4 + (rng.random(n) < .3) * rng.integers(0, 4, n)) % 4
        decided = rng.random(n) < .97
        takes.append({"state": np.where(decided, state, -1), "bits": up, "matters": spoke & decided[:, None],
                      "section": section, "spoke": spoke, "agree": np.where(spoke, agree, np.nan)})
    return takes, transition


class Pieces(unittest.TestCase):
    def test_states(self):
        bits = state_bits()
        self.assertEqual(bits.shape, (8, 3))
        np.testing.assert_array_equal(bits[0], [0, 0, 0])
        np.testing.assert_array_equal(bits[1], [0, 0, 1])           # the last cue counts fastest
        np.testing.assert_array_equal(bits[5], [1, 0, 1])
        np.testing.assert_array_equal(bits[7], [1, 1, 1])
        self.assertEqual(state_name(5), "↑↓↑")

    def test_observe(self):
        spoke = np.array([[True, True, False], [False, True, True]])
        agree = np.array([[-1.5, -1., np.nan], [np.nan, -.3, 0.]])
        seen = observe(np.array([2, 0]), spoke, agree, EDGES, "agree")
        np.testing.assert_array_equal(seen, [[2, 2, 2, 0], [0, 0, 2, 3]])   # bins: below the first edge = 1
        np.testing.assert_array_equal(observe(np.array([2, 0]), spoke, agree, EDGES, "opinion"),
                                      [[2, 1, 1, 0], [0, 0, 1, 1]])
        np.testing.assert_array_equal(observe(2, spoke[0], agree[0], EDGES, "agree"), [2, 2, 2, 0])   # one update
        odd = observe(np.array([0]), np.array([[True, True, True]]), np.array([[np.nan, -np.inf, 0.]]), EDGES,
                      "agree")
        np.testing.assert_array_equal(odd, [[0, 1, 1, 3]])     # not a number or -inf on a speaking cue: lowest bin
        self.assertEqual(sizes(EDGES, "agree"), [4, 5, 3, 4])
        self.assertEqual(sizes(EDGES, "opinion"), [4, 2, 2, 2])

    def test_auc(self):
        self.assertEqual(auc([.1, .2, .8, .9], [0, 0, 1, 1]), 1.)
        self.assertEqual(auc([.9, .8, .2, .1], [0, 0, 1, 1]), 0.)
        self.assertEqual(auc([.5, .5, .5, .5], [0, 1, 0, 1]), .5)
        self.assertAlmostEqual(auc([.1, .4, .35, .8], [0, 0, 1, 1]), .75)
        self.assertTrue(np.isnan(auc([.1, .2], [1, 1])))

    def test_take_labels(self):
        """Directions from the label's level; a cue keeps its last direction while the label does not name one;
        undecided updates are -1."""
        menu = Menu()
        centre = menu.find(REFERENCE)
        best = np.array([-1, centre, menu.find((4., .5, .125)), menu.find((4., .5, .125)), menu.find((.25, 2., .5)),
                         -1, menu.find((1., .5, 2.))], dtype=np.int16)
        n = len(best)
        z = {"variants": np.array(["fixed_best"]), "menu": menu.weights, "best": best[None],
             "prior": np.full((1, n), -1., np.float32), "slope": np.ones((1, n, 3), np.float32),
             "spoke": np.ones((1, n, 3), bool), "agree": np.zeros((1, n, 3), np.float32),
             "section": np.zeros(n, np.uint8)}
        z["prior"][0, 3] = -800.                                     # rounding noise: not counted
        got = take_labels(z, "fixed_best")
        np.testing.assert_array_equal(got["state"], [-1, 7, 6, -1, 2, -1, 3])
        #  update 1: the centre names no direction: every cue starts "up" (7)
        #  update 2: harmony up, rhythm unchanged (up), melody down = 110 = 6
        #  update 4: harmony down, rhythm up, melody keeps "down" = 010 = 2
        #  update 6: harmony keeps "down", rhythm keeps "up", melody up = 011 = 3
        np.testing.assert_array_equal(got["matters"][:, 0], [False, True, True, False, True, False, True])


class Shards(unittest.TestCase):
    def test_shards_of_one_folder_must_be_one_run(self):
        """Two shard records are the same run when only their folders differ (each ICE shard has its own copy of the
        code); other settings, another fit or another checkpoint are refused."""
        from hmm_follower.run_student import other_run

        def record(code, **change):
            base = {"mode": "whole", "followers": {"hmm_s1": {"student": {"step": 1.}, "student_params": {"sha256": "a"}}},
                    "horns": f"{code}/data/horn_sets/crepe_all", "split": "train", "protocols": ["async", "sync"],
                    "takes": [], "shards": 20,
                    "resources": {"checkpoint": "/scratch/runs/lakh_r3b/best_model.pt",
                                  "melody_params": f"{code}/experiments/melody_evidence/params/crepe_split",
                                  "lead_sheets": "/scratch/data/JazzSAMBA-MIDI", "scaling_params": ""}}
            return {**base, **change}
        self.assertEqual(other_run(record("/runs/st_s0/code"), record("/runs/st_s7/code")), [])
        self.assertEqual(other_run(record("/a"), record("/a", shards=10)), ["shards"])
        self.assertEqual(other_run(record("/a"), record("/a", split="test")), ["split"])
        other_fit = {"hmm_s1": {"student": {"step": 1.}, "student_params": {"sha256": "b"}}}
        self.assertEqual(other_run(record("/a"), record("/a", followers=other_fit)), ["followers"])
        other = record("/a")
        other["resources"] = {**other["resources"], "melody_params": "/a/experiments/melody_evidence/params/crepe_cv5"}
        self.assertEqual(other_run(record("/a"), other), ["resources"])
        self.assertEqual(other_run(record("/a"), record("/a", horns="raw")), ["horns"])


class Fitting(unittest.TestCase):
    def test_counts_recover_a_known_chain(self):
        takes, transition = made_up_takes()
        initial, counted, emission = count(takes, EDGES, "agree", 8)
        np.testing.assert_allclose(counted, transition, atol=.01)
        np.testing.assert_allclose(initial, 1 / 8, atol=.02)
        self.assertEqual([e.shape for e in emission], [(8, 4), (8, 5), (8, 3), (8, 4)])
        for e in emission:
            np.testing.assert_allclose(e.sum(axis=1), 1.)
        bits = state_bits()
        silent = emission[1][:, 0]                                   # harmony silent: 0.4 when down, 0.1 when up
        np.testing.assert_allclose(silent[bits[:, 0] == 1], .1, atol=.02)
        np.testing.assert_allclose(silent[bits[:, 0] == 0], .4, atol=.02)

    def test_fit_and_filter(self):
        takes, _ = made_up_takes()
        params = fit_takes(takes)
        self.assertEqual(set(params["models"]), set(INPUTS))
        for inputs in INPUTS:
            for memory in (True, False):
                student = Student(params, inputs, memory)
                take = takes[0]
                seen = student.see(take["section"], take["spoke"], take["agree"])
                run = student.run(seen)
                belief = student.initial
                for t in range(50):                                  # run = filter, update by update
                    belief = student.filter(belief, seen[t])
                    np.testing.assert_allclose(run[t], belief, rtol=1e-12)
                np.testing.assert_allclose(run.sum(axis=1), 1.)
                base = params["models"][inputs]["base_rate"]["memory" if memory else "no_memory"]
                ups = [student.run(student.see(t["section"], t["spoke"], t["agree"])) @ student.bits for t in takes]
                for c in range(3):      # the cue's mean chance of "up" where it has an opinion, not over every update
                    said = np.concatenate([u[t["spoke"][:, c], c] for u, t in zip(ups, takes)])
                    self.assertAlmostEqual(base[c], said.mean(), places=9)
                    self.assertGreater(abs(base[c] - np.concatenate([u[:, c] for u in ups]).mean()), .003)
        # the inputs carry the state, and memory helps: the filtered guess beats the memoryless one
        scores = held_out(takes, [f"song{k // 2}" for k in range(len(takes))])
        for c in range(3):
            self.assertGreater(scores["agree, no memory"][c]["auc"], .7)
            self.assertGreater(scores["agree, memory"][c]["auc"], scores["agree, no memory"][c]["auc"] + .02)
            self.assertGreater(scores["agree, memory"][c]["auc"], scores["opinion, memory"][c]["auc"])

    def test_no_memory_ignores_the_past(self):
        takes, _ = made_up_takes(4, 500)
        student = Student(fit_takes(takes), "agree", memory=False)
        seen = student.see(takes[0]["section"], takes[0]["spoke"], takes[0]["agree"])
        a = student.filter(student.initial, seen[3])
        b = student.filter(np.eye(8)[2], seen[3])                    # whatever came before
        np.testing.assert_allclose(a, b, rtol=1e-12)


class Weights(unittest.TestCase):
    def setUp(self):
        self.params = fit_takes(made_up_takes(4, 500)[0])

    def test_step_zero_is_the_fixed_set(self):
        for centred in (True, False):
            student = Student(self.params, step=0., centred=centred)
            for belief in (student.initial, np.eye(8)[0], np.eye(8)[7]):
                np.testing.assert_array_equal(student.weights(belief), REFERENCE)

    def test_centred_and_naive(self):
        student = Student(self.params, step=1., centred=True)
        bits = student.bits
        belief = np.full(8, 1 / 8)
        up = belief @ bits
        np.testing.assert_allclose(student.weights(belief), np.array(REFERENCE) * 2. ** (2 * (up - student.base)))
        naive = Student(self.params, step=1., centred=False)
        np.testing.assert_allclose(naive.weights(np.eye(8)[7]), np.array(REFERENCE) * 2.)      # all surely up
        np.testing.assert_allclose(naive.weights(np.eye(8)[0]), np.array(REFERENCE) / 2.)      # all surely down
        # at its usual guess a centred student changes nothing
        usual = np.linalg.lstsq(bits.T, student.base, rcond=None)[0]
        np.testing.assert_allclose(student.weights(usual), REFERENCE)
        far = Student(self.params, step=20., centred=False)                                    # kept in the menu
        np.testing.assert_array_equal(far.weights(np.eye(8)[7]), [4., 2., 2.])
        np.testing.assert_array_equal(far.weights(np.eye(8)[0]), [.25, .125, .125])


class Following(unittest.TestCase):
    def setUp(self):
        self.params = fit_takes(made_up_takes(4, 500)[0])
        self.times = update_times()
        self.section_at = lambda place: COARSE_KINDS[int(place // 8) % 4]

    def student_run(self, **how):
        return follow_student(self.times, toy_cues(), END, BARS, BPM, start_time=0., section_at=self.section_at,
                              student=Student(self.params, **how))

    def test_step_zero_is_the_plain_follower(self):
        taught = self.student_run(step=0.)
        plain = follow(self.times, [Plugged(p.cue, w) for p, w in zip(toy_cues(), REFERENCE)], END, BARS, BPM,
                       start_time=0.)
        for key in (*KEYS, "bar_index"):
            np.testing.assert_array_equal(taught[key], plain[key], err_msg=key)

    def test_any_student_is_follow_with_its_weights(self):
        for how in ({"step": 1.}, {"step": 2., "inputs": "opinion"}, {"step": 1., "memory": False},
                    {"step": 1., "centred": False}):
            taught = self.student_run(**how)
            plain = follow(self.times, toy_cues(), END, BARS, BPM, start_time=0., weights=taught["weights"])
            for key in (*KEYS, "bar_index"):
                np.testing.assert_array_equal(taught[key], plain[key], err_msg=f"{how} {key}")
            self.assertGreater(np.ptp(taught["weights"], axis=0).min(), .01, how)     # every weight really moves
            self.assertTrue(((taught["up"] >= 0) & (taught["up"] <= 1)).all())
            self.assertTrue((taught["weights"] >= [.25, .125, .125]).all() and (taught["weights"] <= [4., 2., 2.]).all())

    def test_the_section_comes_from_the_followers_own_last_place(self):
        seen = []

        def section_at(place):
            seen.append(place)
            return "head"
        out = follow_student(self.times, toy_cues(), END, BARS, BPM, start_time=0., section_at=section_at,
                             student=Student(self.params, step=1.))
        self.assertEqual(seen[0], 0.)                                               # the start place
        np.testing.assert_array_equal(seen[1:], out["position_beats"][:-1])         # then each previous estimate


if __name__ == "__main__":
    unittest.main()
