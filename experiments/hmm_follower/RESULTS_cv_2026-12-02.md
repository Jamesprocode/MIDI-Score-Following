# Cross-validation of the cue weights over all 76 songs (2026-12-02)

**Status:** the setup and the reproduction checks are done. The ICE runs are not back yet, so the results and
verdict sections are still empty. The primary comparison below was fixed before any result was seen.

## Why this run

On the official split, no weighting scheme beat B5+v2 on the 16 test songs (32 takes). The best candidate, the
fixed weights harmony 1 / rhythm 0.5 / melody 0.5, scored 0.822 against 0.819, which is not significant. On the
60 training songs, the same change had raised bar accuracy from 0.771 to 0.812. Most of that came from 14 takes
where B5+v2 got lost (13 of them rescued; `RESULTS_weight_grid_2026-11-30.md`). B5+v2 loses none of the 32 test
takes, so the test set could not show that kind of gain.

Cross-validation fixes this by making every take a test take exactly once. If weighting mainly helps by not
getting lost, the held-out lost takes will now show it.

## How the cross-validation works (plain words)

1. Put the 76 songs into 5 groups ("folds") of about 15 songs. Both takes of a song always go in the same fold.
2. Do 5 rounds. In round F, fold F is the test set and the other 4 folds are the training set:
   - **Fit** everything that is fitted, using the 4 training folds only (the list is below).
   - **Score** fold F's takes with what was just fitted. Fold F's songs were never seen by any fitted part, so
     these are held-out scores.
3. After 5 rounds, every one of the 152 takes has exactly one held-out score. All tables pool those 152 scores.

What is fitted in each round, on the training folds only:

| what | how | used by |
|---|---|---|
| melody v2's tables (the note HMM's counted probabilities) | `note_hmm.fit` on the heads of every training take, exactly as the 11-04 `crepe_split` fit (6 Viterbi passes, add-one counts, CREPE horns, lead sheets) | every follower that hears melody |
| the global z-score (one mean and one std per cue) | `fit_scaling.py`'s pool (every chart place at every check where the cue spoke) over the training takes | B5+v2z |
| the best fixed weights | the grid point with the highest mean bar accuracy over the training takes | "best fixed" |

What is not fitted on SAMBA at all, and so is the same in every round:

- **Rhythm:** the timing network was trained on Lakh MIDI, not on SAMBA.
- **Harmony:** fixed triad templates and a 2% floor.

So the melody tables are the only part of a fixed-weight follower that changes from round to round.

## Setup

**Folds** (`hmm_follower/cv_split.py` → `hmm_follower/params/cv5_split.json`, seed 20261202):

| fold | songs | live (sync) | click (async) | takes | which songs |
|---|---|---|---|---|---|
| 0 | 16 | 6 | 10 | 32 | the official val + test songs (`samba_split.TEST`), unchanged |
| 1 | 15 | 5 | 10 | 30 | 15 of the 60 official train songs, drawn at random |
| 2 | 15 | 5 | 10 | 30 | " |
| 3 | 15 | 5 | 10 | 30 | " |
| 4 | 15 | 5 | 10 | 30 | " |

Folds 1–4 come from shuffling the 60 official train songs within each protocol (seeded) and dealing them out in
turn: 5 live and 10 click songs per fold. This is as balanced as 26 live and 50 click songs allow. No tune appears
in both protocols, so a held-out song is held out in both.

**Methods compared**, all scored held out and pooled over the 152 takes:

| method | weights h / r / m | what |
|---|---|---|
| B5+v2 | 1 / 1 / 0.5 | the baseline |
| best fixed | picked per fold | the grid point with the best training-fold bar accuracy, picked again in each round, from all 19 points |
| best fixed 14 | picked per fold | the same, but only from the 14 points that existed before any grid result (see choices) |
| 1/0.5/0.5 | 1 / 0.5 / 0.5 | the 11-30 best fixed set, used unchanged in every fold (it was picked on the official train songs, which are folds 1–4, so for folds 1–4 it is not a clean held-out choice; see choices) |
| B5+v2z | 1 / 1 / 1, z-scored | the global per-cue z-score, mean and std fitted per fold |
| scale curve | B5+v2 × 2, × 1, × ½, × ¼, × ⅛ | B5+v2's balance with every weight multiplied by the factor |

**The grid** (the same 19 points as on 11-30, same labels and weights):

- harmony {0.5, 1, 2} × melody {0.25, 0.5, 1, 2}, with rhythm 1;
- the scale points ×2, ×½, ×¼ and ×⅛ of B5+v2;
- 1 / 0.5 / 0.5 and 1 / 0.5 / 0.25;
- 0.5 / 0.5 / 0.5, which the 11-30 extension also ran. It was kept so that the grid is exactly the 11-30 one.

**Metrics** (`metrics.py`):

- **bar:** the share of checks (every 0.2 s) where the follower is in the right bar.
- **beat:** the same for the right beat.
- **off:** the share of notes where the follower is more than half a beat away.
- **ms:** the mean timing error in milliseconds, counted only where the bar is right.
- **lost:** the number of takes whose median error is more than 4 beats.

These are reported for all takes, live and click, and by section (head, horn solo, other solo, other). Paired
tests are per song: the two takes of a song are averaged, then method − B5+v2 goes into a Wilcoxon signed-rank
test over 76 songs (26 live, 50 click).

**Primary comparison, fixed before the runs:** best fixed (picked per fold) against B5+v2, on whole-take bar
accuracy, held out, all 152 takes, per-song Wilcoxon over 76 songs. It always goes with best fixed 14 (same
test). Best fixed 14 is the only pick whose candidate list was set without seeing folds 1–4, so if the two
disagree, it is the one to trust. Everything else is secondary (1/0.5/0.5, B5+v2z, lost-take counts) or
exploratory (sections, live vs click, the scale curve, every grid point held out).

**Runs** (PACE ICE, `ice-cpu`, 12 CPUs each; `hmm_follower/run_cv.py`; the code commit is recorded in each
`run.json`):

- **Folds 1–4, the grid:** the 19 followers on all 152 takes with that fold's melody tables, 10 shards per fold
  (`cvg{F}_s{K}`). This single run per fold gives both views of the fold's tables:
  - on the other folds' takes, the scores the pick is made from (in-sample for these tables);
  - on the fold's own takes, its held-out scores.
- **Fold 0, the grid:** the 19 followers on fold 0's 32 takes (`cvg0_s0/1`). Fold 0's training side needs no new
  run. Its training folds are the 60 official train songs, so its tables are `crepe_split` (byte-identical, see
  checks), and the 11-30 train runs (`hmmf_wgrid_train`, `hmmf_wgrid_ext_train`) are exactly its training-side
  runs.
- **Folds 1–4, z-score** (`cvz{F}`), in three steps:
  1. `check_cue` melody v2 with fold F's tables on the training takes;
  2. the z fit (harmony and rhythm from the 11-10 `check_cue` runs on all takes, which fit nothing);
  3. B5+v2z and B5+v2 on fold F's takes.
- **Fold 0, z-score:** the 11-13 test run (`hmmf_zscore_whole_test`). Its z file is the fold-0 fit (identical,
  see checks).
- **Local frames:** `melody_evidence/runs/hmmf_cv5_grid_f{F}`, `hmmf_cv5_z_f{F}`. Tables:
  `python -m hmm_follower.cv_report`.

**Melody tables per fold** (`melody_evidence/params/crepe_cv5/fold{F}/`, `cv_fit.py`):

| fold | heads | notes | noise share | main note right pitch | jump |
|---|---|---|---|---|---|
| 0 (= crepe_split) | 443 | 41,215 | 0.288 | 0.954 | 0.055 |
| 1 | 444 | 40,542 | 0.285 | 0.956 | 0.050 |
| 2 | 447 | 39,825 | 0.305 | 0.953 | 0.057 |
| 3 | 439 | 41,759 | 0.285 | 0.947 | 0.050 |
| 4 | 447 | 41,439 | 0.268 | 0.949 | 0.048 |

The five fits are close to each other, so the melody cue should behave much the same in every fold.

## Checks done before the ICE runs

1. **Melody refit on the official split:** fold 0's fit (`cv_fit.py melody`) is byte-identical to
   `melody_evidence/params/crepe_split/fit_train.json`. So the refit procedure is exactly the 11-04 one.
2. **Z-score refit on the official split:** fold 0's fit (`cv_fit.py zscore`, from the 11-10 `check_cue` runs) equals
   `hmm_follower/params/zscore_train.json` exactly, for every cue and base.
3. **Follower with the refit tables:** B5+v2 and 1/0.5/0.5 run with fold 0's refit tables on the Mac (one take,
   async/20-impressions/alternate) are bit-identical to the saved 11-30 test frames. On ICE, the fold-0 run repeats
   this check on all 32 fold-0 takes (`cv_report.py` checks it).
4. **The z-score pipeline:** it ran end to end on the Mac (fold 1, two short takes).
5. **The report code:** tried on four folds made from the 60 train songs, using the existing 11-30 train runs.
   It reproduces the 11-30 train table exactly: B5+v2 0.771 with 14 lost takes, 1/0.5/0.5 0.812 with 1 lost,
   h2_m1 +0.023 at p 0.92. This only tests the code; those were not held-out numbers.

## Labelled choices (ours)

1. **Fold 0 is the official test set**, not a random draw. It keeps fold 0 identical to the 11-04 split:
   - the earlier results are then one fold of the CV;
   - its training side reuses runs already made with the same code and tables;
   - this saves a fifth of the compute before the 12-04 report.

   The other 60 songs are drawn at random.
2. **The pick is made on in-sample melody tables.** The training-fold scores come from a run with the fold's
   tables, which were fitted on those same training takes (as in the official train grid). The pick is still
   held out from fold F. A fully nested scheme (tables refitted inside the training folds) was not run.
3. **The z-score's melody numbers are in-sample for the fold's tables**, as on 11-13.
4. **"Best fixed" is picked from the 19 grid points by mean bar accuracy over the training takes**, and ties go
   to the first point in grid order.
5. **"1/0.5/0.5" is reported as a fixed setting in every fold**, although it was chosen on 11-30 from the
   official train songs, which are folds 1–4. Its score on folds 1–4 is therefore not held out; only fold 0 is
   (the per-fold table shows it).
6. **Two candidate sets for the pick** (added after the code review on 12-02, before any result).
   - On 11-30, 5 of the 19 grid points were added after looking at the train-grid results, on the songs that
     are now folds 1–4: ×¼, ×⅛, 1/0.5/0.5, 1/0.5/0.25 and 0.5/0.5/0.5.
   - So "best fixed" chooses, in folds 1–4, from a list partly shaped by those folds' own takes.
   - "Best fixed 14" chooses only from the 14 points set before any result: the 12 grid points plus ×½ and ×2.
   - Both come from the same runs; no extra compute.
7. **Two fold-0 runs come from earlier commits:** its training-side frames (11-30, commits 754309c and 3f7ddaa)
   and its z run (11-13, 7e37737). `run.py` and the followers are unchanged since then, and every rerun so far
   has been bit-identical.
8. **The melody refits ran on the Mac**, not ICE. Each fit takes about 35 s (42 s for all five in parallel),
   which is within the light-check rule.
9. **"Lost"** means a median error of more than 4 beats. **Sections** are the 4 coarse kinds of `sections.py`.

## Results

*Pending (ICE).*

## Verdict

*Pending.*
