"""Melody solo gate (11-18): the first confidence rule. Melody's weight is 0 during solo choruses and normal in the
heads, using the form (which choruses are heads and which are solos), known from the chart before the performance.

Why: in horn solos the horns improvise, so the lead-sheet tune is the wrong reference and melody is near-useless and
misleading (RESULTS_zscore_2026-11-13.md: raising melody's share of the push costs horn-solo accuracy).

Three gates, each giving melody's weight at every follower update:
  oracle   0 where the TRUE section (sections.csv, at the update's time) is a solo. Not causal: an upper bound
  live     0 when the follower's OWN place estimate from the previous update lies in a solo chorus of the form
  live+m   as live, but melody comes back on m bars before the estimated start of a head (the last m bars of a solo
           chorus that a head follows), to help the follower re-lock when the tune returns

The form, per take (ours): each bar of the unfolded chart gets the coarse section kind (sections.py) at the moment
the annotated place is in the middle of that bar. SAMBA's sections are bar-aligned on every test take (checked
11-17: every section start falls on a bar line, to 0.01 beat), so this is the chart's form as the band played it.
It uses the annotation the same way the unfolded chart itself already does (the chart is unfolded per take from the
annotated form). Bars the annotated place never reaches (after the take's end) are "other".

Labelled choices (ours):
  - "solo" = horn_solo and other_solo (piano, bass and drum solos): the task's "solo choruses". Heads, intros,
    outros and anything else keep melody's normal weight
  - the live gate reads the place estimate (the argmax of the place marginal, the follower's output) of the previous
    update; the first update uses the start place
  - gating is all-or-nothing (weight 0 or the follower's normal weight), no ramp
"""
from __future__ import annotations

import numpy as np

from .sections import labels

SOLO = ("horn_solo", "other_solo")
GATES = ("none", "oracle", "live")


def bar_form(samba, data):
    """Coarse section kind per bar of the unfolded chart (see the module docstring), and the bar starts in beats."""
    bars = np.asarray(data["bar_starts_beats"], dtype=float)
    ends = np.append(bars[1:], data["chord_ends_beats"][-1])
    middle = (bars + ends) / 2
    truth, times = np.asarray(data["truth_position_beats"], float), np.asarray(data["times"], float)
    order = np.maximum.accumulate(truth)  # np.interp needs non-decreasing x; the truth never goes back
    reached = (middle >= order[0]) & (middle <= order[-1])
    when = np.interp(middle, order, times)
    kinds = np.full(len(bars), "other", dtype=object)
    if reached.any():
        kinds[reached] = labels(samba, data["performance_id"], when[reached])["coarse"]
    return kinds.astype(str), bars


def bar_gate(kinds, margin_bars=0):
    """Per bar: True where melody is on. Off in solo bars, except the last ``margin_bars`` bars before a head."""
    on = ~np.isin(kinds, SOLO)
    if margin_bars:
        head = kinds == "head"
        for k in np.flatnonzero(~on):
            if head[k + 1:k + 1 + margin_bars].any():
                on[k] = True
    return on


def oracle_gate(samba, data, times):
    """Per update time: True where melody is on under the oracle gate (the true section is not a solo)."""
    return ~np.isin(labels(samba, data["performance_id"], times)["coarse"], SOLO)


class LiveGate:
    """Melody on or off from a place estimate (beats), using the per-bar gate."""

    def __init__(self, on_per_bar, bar_starts):
        self.on, self.bars = np.asarray(on_per_bar, bool), np.asarray(bar_starts, float)

    def __call__(self, position_beats):
        k = int(np.searchsorted(self.bars, position_beats, side="right")) - 1
        if k < 0 or k >= len(self.on):
            return True  # before the chart or past its end: "other", melody on (ours)
        return bool(self.on[k])
