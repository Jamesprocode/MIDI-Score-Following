# Hand-tuned cue weights (2026-11-30)

**Verdict in one line:** halving the rhythm weight (harmony 1, rhythm 0.5, melody 0.5) is the best fixed setting on the
training songs, and it works by stopping the follower from getting lost; the test set has no lost takes for B5+v2, so
there it gives only +0.003 (0.822 vs 0.819, not significant). Per-section weights add nothing worth a rule (at most
≈ +0.001 on train).

## Why this run

On 11-18 Alex advised: "adjust the weights yourself, see what works best, then find a rule", before any automatic
weighting. This is that: a grid of fixed weights on the training songs, read by section, then the winner (and the rule,
if any) once on the test set.

## How the follower uses the weights (plain words)

Every 50 ms the follower moves its belief forward with the tempo model (where the music should be now), then multiplies
in each cue's opinion. A weight says how strongly one cue's opinion counts: weight 2 = that cue's log score counted
twice, 0.5 = half. Two things can change:

- **the balance** between cues (harmony vs rhythm vs melody), and
- **the overall size** of all the evidence together, against the tempo model. Halving every weight keeps the balance
  but makes the follower lean more on its own tempo prediction and less on each 50 ms of cue evidence.

## What was run

- **Data:** train = 60 official training songs, 120 takes (`samba_split.py`). Test = official val + test, 16 songs,
  32 takes. Whole takes, from the start, as every B5+v2 run. Bar accuracy (`metrics.py`); sections from `sections.py`
  (head, horn solo, other solo = piano/bass/drum solos, other).
- **Grid (ours):** rhythm 1 as the reference; harmony ∈ {0.5, 1, 2}; melody v2 ∈ {0.25, 0.5, 1, 2}: 12 followers,
  `h{harmony}_m{melody}`. B5+v2 (1 / 1 / 0.5) is one of them. Plus two scale checks: everything halved
  (`s0.5` = 0.5 / 0.5 / 0.25) and doubled (`s2` = 2 / 2 / 1).
- **Extension (ours, added after seeing the grid, train only):** the best point was at the grid's edge (`s0.5`), so 5
  more: `s0.25`, `s0.125` (smaller scales), `s0.5_h2_m1` = 1 / 0.5 / 0.5 and `s0.5_h2_m0.5` = 1 / 0.5 / 0.25 (harmony 2
  at half scale), `s0.5_m1` = 0.5 / 0.5 / 0.5. All picking was done on train; the test set was untouched until the
  final run.
- **Checks:** B5+v2 written out as weights is bit-identical to the saved B5+v2 frames (test take
  async/20-impressions/alternate); the grid's B5+v2 on train is bit-identical to the sureness session's fixed follower
  on all 120 train takes; on test, bit-identical to the 11-13 frames on all 32.
- **Runs:** ICE `wgt_s0..9` (grid), `wgx_s0..9` (extension), `wft2_s0..3` (test), commit 754309c / 3f7ddaa (`run.py`
  unchanged). Frames: `melody_evidence/runs/hmmf_wgrid_train`, `hmmf_wgrid_ext_train`, `hmmf_wgrid_test`.
  Tables: `python -m hmm_follower.weight_grid_report RUN ...`.

## Train grid: overall

Bar accuracy, mean over 120 takes; Δ and the paired test against B5+v2 (per song, both takes averaged, Wilcoxon).
"Lost" = takes whose median error is more than 4 beats.

| weights h / r / m | follower | bar | live | click | lost | Δ | p | songs +/− |
|---|---|---|---|---|---|---|---|---|
| 0.5 / 1 / 0.25 | h0.5_m0.25 | 0.717 | 0.772 | 0.690 | 22 | −0.054 | 3e-06 | 11/49 |
| 0.5 / 1 / 0.5 | h0.5_m0.5 | 0.727 | 0.778 | 0.702 | 22 | −0.044 | 9e-06 | 12/48 |
| 0.5 / 1 / 1 | h0.5_m1 | 0.715 | 0.774 | 0.685 | 23 | −0.057 | 6e-07 | 13/47 |
| 0.5 / 1 / 2 | h0.5_m2 | 0.663 | 0.742 | 0.624 | 29 | −0.108 | 9e-10 | 6/54 |
| 1 / 1 / 0.25 | h1_m0.25 | 0.763 | 0.797 | 0.747 | 14 | −0.008 | 2e-06 | 10/47 |
| **1 / 1 / 0.5** | **B5+v2** | **0.771** | 0.800 | 0.757 | **14** | — | — | — |
| 1 / 1 / 1 | h1_m1 | 0.772 | 0.800 | 0.758 | 13 | +0.000 | 0.02 | 22/38 |
| 1 / 1 / 2 | h1_m2 | 0.732 | 0.783 | 0.707 | 15 | −0.039 | 4e-08 | 10/49 |
| 2 / 1 / 0.25 | h2_m0.25 | 0.783 | 0.794 | 0.777 | 4 | +0.011 | 0.32 | 23/36 |
| 2 / 1 / 0.5 | h2_m0.5 | 0.789 | 0.799 | 0.784 | 4 | +0.017 | 0.71 | 26/33 |
| 2 / 1 / 1 | h2_m1 | 0.794 | 0.810 | 0.786 | 4 | +0.023 | 0.92 | 25/34 |
| 2 / 1 / 2 | h2_m2 | 0.779 | 0.801 | 0.767 | 4 | +0.007 | 0.11 | 18/42 |
| 2 / 2 / 1 | s2 | 0.690 | 0.748 | 0.660 | 26 | −0.082 | 6e-11 | 3/57 |
| 0.5 / 0.5 / 0.25 | s0.5 | 0.801 | 0.824 | 0.790 | 5 | +0.030 | 2e-05 | 47/13 |
| 0.25 / 0.25 / 0.125 | s0.25 | 0.766 | 0.787 | 0.756 | 9 | −0.005 | 0.8 | 33/27 |
| 0.125 / 0.125 / 0.0625 | s0.125 | 0.617 | 0.656 | 0.598 | 39 | −0.154 | 1e-08 | 8/52 |
| 0.5 / 0.5 / 0.5 | s0.5_m1 | 0.801 | 0.824 | 0.790 | 5 | +0.030 | 0.004 | 39/21 |
| 1 / 0.5 / 0.25 | s0.5_h2_m0.5 | 0.805 | 0.808 | 0.804 | 2 | +0.034 | 0.02 | 37/22 |
| **1 / 0.5 / 0.5** | **s0.5_h2_m1** | **0.812** | 0.820 | 0.808 | **1** | **+0.041** | 0.005 | 40/19 |

What it says:

1. **The overall size matters most, and it has a sweet spot at about half.** Same balance as B5+v2, different size:
   ×2 0.690, ×1 0.771, ×½ 0.801, ×¼ 0.766, ×⅛ 0.617. Too much evidence: the follower becomes sure too fast, and
   when it locks onto a wrong place the tempo model cannot pull it back (lost takes 26 at ×2). Too little: it drifts
   (39 lost at ×⅛). Our reading of why ×1 is already too much: a cue's score barely changes from one 50 ms update to
   the next (a chord lasts many updates; the melody window spans several beats), so the follower counts the same
   evidence over and over.
2. **Harmony against rhythm: harmony should count more.** Harmony 2 (with rhythm 1) cuts lost takes from 14 to 4 at
   every melody weight. At half scale, the same balance is harmony 1, rhythm 0.5, i.e. B5+v2 with rhythm halved. That
   is the best point: 0.812, 1 lost take.
3. **Melody: 0.5 to 1 is fine, 2 is too much** (horn solos drop by 0.10 to 0.17), as the v12 runs found earlier. Below
   0.5 costs heads.
4. **Where the gain comes from.** Of the best point's +0.041, **+0.032 comes from the 14 takes B5+v2 gets lost on** (13
   of them rescued). On the other 106 takes the gain is +0.011 (35 songs better, 20 worse, p 0.12). So the change is
   mainly a safety net against getting lost, plus a small, not yet certain, gain elsewhere.

## Train grid: by section

Δ against the best fixed point (1 / 0.5 / 0.5), so each cell answers "does this section want something else?".
Share = the section's share of all checks.

| follower | head (29%) | horn solo (27%) | other solo (43%) | other (2%) |
|---|---|---|---|---|
| **1 / 0.5 / 0.5** | **0.912** | **0.869** | **0.707** | **0.914** |
| B5+v2 1 / 1 / 0.5 | −0.045 (p 8e-08, 9/50) | −0.027 (p 0.15) | −0.047 (p 0.04) | −0.029 |
| 1 / 0.5 / 0.25 | −0.019 (p 3e-07, 9/50) | **+0.003 (p 0.009, 40/18)** | −0.005 (p 0.94) | −0.003 |
| 0.5 / 0.5 / 0.5 | −0.008 (p 0.36) | −0.015 (p 0.0007) | −0.013 (p 0.67) | +0.010 |
| 0.5 / 0.5 / 0.25 | −0.017 (p 0.0004) | −0.004 (p 0.25) | −0.012 (p 0.87) | −0.001 |
| 2 / 1 / 1 | −0.014 (p 0.0003) | −0.012 (p 1e-05) | −0.024 (p 5e-05) | −0.014 |

The best fixed point wins in every section against B5+v2 (+0.045 heads, +0.027 horn solos, +0.047 other solos). The
only section that prefers something else is horn solos, which like melody 0.25 better than 0.5: +0.003 in that
section, consistent (40 songs vs 18) but tiny. Stitching each section's best follower together (an optimistic guide,
not a run) gives 0.814 vs the single best fixed set's 0.812.

## The rule

In plain words: **count rhythm half as much as today (harmony 1, rhythm 0.5, melody 0.5), in every section.** If a
per-section switch is wanted at all, the only one the data support is *melody 0.25 in horn solos* (the horns improvise,
so the tune is a weaker guide there), worth about +0.001 whole-take on train.

The melody-off-in-solos gate (`gate.py`) is not supported: the grid shows horn solos still want some melody (0.25, not
0), and the gate's own test run (`RESULTS_melody_solo_gate_2026-11-18.md`) loses 0.013 in horn solos even with the
true section.

## Test set (32 takes, 16 songs), run once

| follower | bar | live | click | lost | Δ vs B5+v2 | p | songs +/− |
|---|---|---|---|---|---|---|---|
| B5+v2 (fixed, 1 / 1 / 0.5) | 0.819 | 0.862 | 0.793 | 0 | — | — | — |
| **best fixed (1 / 0.5 / 0.5)** | **0.822** | 0.866 | 0.796 | 0 | +0.003 | 1.0 | 9/7 |
| melody gate, live (gate session) | 0.815 | 0.864 | 0.786 | 0 | −0.004 | 0.25 | 5/11 |
| melody gate, true section | 0.817 | 0.864 | 0.788 | 0 | −0.002 | 0.36 | 5/10 |
| sureness, linear a 0.25 (sureness session) | 0.806 | 0.848 | 0.781 | 0 | −0.013 | 0.32 | 5/11 |
| sureness, sigmoid a 1 b 0.5 | 0.791 | 0.833 | 0.766 | 0 | −0.028 | 0.21 | 5/10 |
| sureness, ReLU t −1 | 0.727 | 0.747 | 0.715 | 2 | −0.092 | 0.0003 | 2/14 |
| section rule, live (best fixed + melody 0.25 in horn solos) | 0.818 | 0.864 | 0.791 | 0 | −0.001 | 0.82 | 8/8 |
| section rule, true section | 0.818 | 0.864 | 0.791 | 0 | −0.001 | 0.78 | 8/8 |

Section rule (run 11-30, `run_weight_grid.py` at 86cf449, frames `melody_evidence/runs/hmmf_wrule_test`): 0.004 below
best fixed; by section head 0.932, horn solos 0.859 (best fixed 0.863), other solos 0.716. So lowering melody in horn
solos hurts horn solos on test, the opposite of train. The live section (from the follower's own place) differs from
the true section at only 0.7 % of checks, so live and true give the same score. Check: best fixed run through the rule
runner is bit-identical to the grid run's best fixed on 32/32 takes.

By section (best fixed vs B5+v2): heads 0.938 vs 0.925 (+0.013, p 0.05, 12 songs better / 4 worse), horn solos
0.863 vs 0.864, other solos 0.720 vs 0.722, other 0.919 vs 0.910.

**Why test shows so much less than train:** B5+v2 loses no test take, and most of the train gain was rescuing lost
takes. On train takes B5+v2 did not lose, the gain was +0.011; test's +0.003 is in that range. The 32 test takes are
too few to tell +0.003 from zero.

## Verdict for the 12-04 report

- Hand-tuning finds one real effect: **B5+v2 trusts its cues too much, rhythm most of all.** Halving the rhythm weight
  (harmony 1, rhythm 0.5, melody 0.5) cuts lost training takes from 14 to 1 and raises training bar accuracy from
  0.771 to 0.812. The overall size of the evidence has a clear sweet spot (about half of B5+v2's). Our reading (not
  yet tested directly): each cue judges a window much longer than one 50 ms update, so the follower counts the same
  notes many times, becomes too sure, and cannot recover once it is sure of a wrong bar.
- On the test set it is +0.003 (0.822 vs 0.819), not significant: there were no lost takes there to rescue. It loses
  nothing anywhere, so it is a safe new default.
- **Per-section weights are not worth a rule:** one fixed setting wins in every section, and the only section-specific
  preference (melody 0.25 in horn solos) is worth ≈ +0.001 on train and −0.004 against best fixed on test.
- The automatic schemes tried this month (global z-score, sureness weighting, melody off in solos) all score at or
  below fixed B5+v2 on test. Everything points to the same thing: **the gains are in not getting lost** (tempo model
  vs evidence size, recovery), not in re-balancing cues moment to moment.

**Labelled choices (all ours):** the grid values, rhythm as the reference, the extension points (chosen after seeing
the grid, on train), "lost" = median error > 4 beats, the 4 coarse sections, and that the section rule reads the
section from the follower's own previous position.
