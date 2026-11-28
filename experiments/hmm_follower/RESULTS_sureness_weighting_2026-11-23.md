# Sureness weighting of the cues (2026-11-23), the closing test

**Status: DRAFT.** The method, fitted numbers and calibration below are final. The follower runs (train grid, then test)
have NOT been run yet: they wait for James's OK to commit + push the new files so PACE ICE can run them. Sections
marked *(pending)* fill in after the runs.

## Why this run

On 11-18 Alex rejected weighting a cue by how peaked its output is. A flat output means the system does not know where it
is, and that is not a reason to trust one cue more or less. He advised hand-tuning the weights first, then writing
rules. James asked for this experiment anyway, as a final test "before we leave this idea", so the 12-04 report can
show the result.

## What was tried

At every follower update (every 50 ms), for each cue (harmony, rhythm, melody v2):

1. **Sureness.** Take the cue's log scores over every place of the chart (the follower's 1/8-beat grid, from the first
   bar line to the end of the unfolded chart). Turn them into probabilities with a softmax, and keep the probability
   of the single best place. In plain words: how much of the cue's belief sits on its favourite place.
   - Melody: places with no tune already get the average score inside the cue. When melody is silent (too few notes)
     it gives no scores, has no sureness and adds nothing, as today.
2. **z.** `z = (sureness − mean) / std`, with one mean and one std per cue, fitted on the 60 official training songs
   (120 takes; `samba_split.py`). z = 0 means "as sure as this cue usually is"; z = +2 means much surer than usual.
3. **Weight.** `w = base × f(z)`, base = today's B5+v2 weights (harmony 1, rhythm 1, melody 0.5). The evidence itself is
   unchanged (scaling "max", as B5+v2); only the weight moves, update by update.

Three shapes for f (one shape and parameter shared by all three cues):

| Curve | f(z) | Grid (ours, fixed before any run) |
|---|---|---|
| linear | max(0, 1 + a·z) | a ∈ {0.25, 0.5, 1} |
| ReLU | max(0, z − t) / m(t), m(t) = the cue's training mean of max(0, z − t), so f averages 1 on train | t ∈ {−1, −0.5, 0} |
| sigmoid | 2·σ(a·(z − b)); f = 1 at z = b | a ∈ {1, 3}, b ∈ {−0.5, 0, 0.5} |

Each curve's best grid point is picked by **training** bar accuracy (mean over the 120 train takes, `metrics.py`). Then
the three winners run **once** on the test set (official val + test: 16 songs, 32 takes), whole takes, against:
- B5+v2 with fixed weights (0.819 bar; `melody_evidence/runs/hmmf_zscore_whole_test`), and
- the earlier global z-score B5+v2z (0.806; `RESULTS_zscore_2026-11-13.md`).

**Code** (new files only; no existing module changed):
- `confidence.py`: the sureness signal, the curves, `SurenessFollower` (a `hmm.Follower` whose `step` sets each cue's
  weight from its own output), and the fit;
- `run_confidence.py`: the runner (run.py's frame layout, plus each cue's z and weight at every check);
- `sureness_report.py`: the train pick, and weights by section;
- `params/sureness_z_train.json`: the fitted numbers.

**Checked on the Mac (11-24):**
- With f = 1 ("fixed"), the follower is bit-identical to the saved B5+v2 frames (test take
  async/20-impressions/alternate: every predicted place and bar).
- The sureness inside the follower equals the sureness computed from the check_cue run on the same take (mean z −0.74,
  −0.63, 0.03 for harmony, rhythm and melody in both). So fitting from check_cue, where the cue got the true tempo,
  does not shift z inside the follower, at least on this take.

**Labelled choices (all ours):**
- Mean and std come from the saved check_cue runs (`melody_evidence/runs/hmmf_check_*`, commit 3b89580): checks every
  0.2 s, each counting the same; only checks where the cue spoke and the true place was on the chart. Same source as
  the 11-13 z-score.
- Melody's tables (crepe_split) were fitted on the training takes, so melody's training sureness is in-sample.
- One curve shape and parameter for all three cues (a separate grid per cue would be 3× the runs and more room to
  overfit 60 songs).
- The grids above.

## Fitted numbers (`params/sureness_z_train.json`)

| Cue | Mean sureness | Std | Median | 5%–95% | Share of variance between takes | ReLU m(−1), m(−0.5), m(0) |
|---|---|---|---|---|---|---|
| Harmony | 0.00040 | 0.00026 | 0.00033 | 0.00015–0.00084 | 11% | 1.003, 0.583, 0.331 |
| Rhythm | 0.00097 | 0.00079 | 0.00073 | 0.00016–0.00262 | 37% | 1.003, 0.610, 0.372 |
| Melody v2 | 0.00096 | 0.00095 | 0.00056 | 0.00023–0.00304 | 18% | 1.000, 0.567, 0.358 |

**Why the numbers are so small:** a chart has thousands of places (8 per beat, every chorus), so even a "sure" cue puts
well under 1% on its single favourite place. What matters is the relative size, which z takes care of.

**Two things that shape the signal:**
- Repeats split the belief. A cue that cannot tell choruses apart shares its belief among the same spot in every chorus.
  So a long take with many choruses looks less sure, even if the cue is just as clear about the place in the bar.
  For rhythm this is extreme: the same phase ties in every bar.
- Part of sureness belongs to the take, not the moment. For rhythm, 37% of the variance is between takes. So z partly
  says "this take is a sure kind of take" (tempo, groove, chart length), not "this moment is clear".

## Calibration on train: does "sure" mean "right"?

Per cue, all training checks, binned by z. Columns:
- **Right:** one of the cue's best places (ties count) is in the true measure of the form (any chorus), within half a
  beat of the true place (ours).
- **Measure AUC:** tie-free; how often the true place scores above a place in another measure (0.5 = chance).
- **Truth − best:** median of the true place's score minus the best place's score. This is what the follower adds at
  the true place, per second of weight (0 = the truth is a best place).

| z bin | Harmony right | AUC | truth − best | Rhythm right | AUC | truth − best | Melody right | AUC | truth − best |
|---|---|---|---|---|---|---|---|---|---|
| below −0.5 | 0.76 | 0.64 | 0.00 | 0.43 | 0.60 | −0.89 | 0.11 | 0.65 | −0.85 |
| −0.5 to 0 | 0.63 | 0.70 | 0.00 | 0.54 | 0.68 | −1.70 | 0.44 | 0.82 | −0.49 |
| 0 to 0.5 | 0.54 | 0.74 | 0.00 | 0.61 | 0.72 | −2.05 | 0.69 | 0.93 | −0.19 |
| 0.5 to 1 | 0.46 | 0.75 | −0.97 | 0.68 | 0.76 | −2.18 | 0.76 | 0.95 | −0.16 |
| 1 to 2 | 0.41 | 0.75 | −1.24 | 0.78 | 0.81 | −2.04 | 0.78 | 0.96 | −0.17 |
| above 2 | 0.41 | 0.75 | −1.56 | 0.90 | 0.88 | −1.91 | 0.86 | 0.98 | −0.09 |
| checks | 146,901 | | | 233,893 | | | 127,701 | | |

Correlation of z with "right": harmony −0.22, rhythm +0.28, melody +0.48.

**In plain words:**
- **Melody: sure means right.** When melody is surer than usual, its favourite place is usually right (86% at the top),
  and the true place sits almost at the peak (−0.09). By section: in heads, sure melody is right 77–88% of the time.
  In horn solos melody is rarely sure (most checks below −0.5, right 4%), so a sureness rule would mostly turn it
  down there, which is what the 11-13 z-score result says is needed.
- **Rhythm: sure means right, by the "near the true place" test.** It goes from 43% to 90%. But the truth's gap below
  the peak stays about −2: when rhythm is sure, the peak is sharper, so being a little off costs more.
- **Harmony: sure does NOT mean right.** When harmony is unsure, the current chord fills many places equally and the
  truth is among them (gap 0). When harmony is sure, it has picked a narrow peak that is often a nearby wrong place:
  right only 41% of the time, with the truth 1.56 below the peak. It does rank the right bar a little better
  (AUC 0.64 → 0.75), but the follower adds the gap, and the gap gets worse. This holds in every section (heads, horn
  solos, other solos). So a sureness rule turns harmony up exactly when it pushes hardest against the truth.
- **This is Alex's point, in data.** How peaked a cue is says how the cue's output is shaped (a long chord is flat, a
  quick change is peaked). It does not say on its own whether the cue is right. For one of the three cues it points the
  wrong way.

**Prediction before the runs (ours):** the curves should help melody-heavy stretches (heads) and lose some of that by
turning harmony up at the wrong moments. A shared curve cannot treat harmony differently.

## Train grid *(pending)*

PACE ICE, `run_confidence.py --split train --followers grid` (13 followers × 120 takes, about 220 CPU-h, 10 shards).
Table: bar accuracy for every grid point (live, click, all), and the pick per curve.

## Test results *(pending)*

- Overall: bar, beat, off, ms and lost takes for fixed (= B5+v2, 0.819), B5+v2z (0.806), and the three picked curves;
  paired per-song Wilcoxon against B5+v2.
- By section (head, horn solo, other solo, other), `metrics.py --section`.
- The weights each follower actually used, by section (`sureness_report.py weights`).

## Verdict *(pending)*
