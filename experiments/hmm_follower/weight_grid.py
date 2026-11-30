"""Hand-tuned cue weights (11-29, Alex's 11-18 advice: "adjust the weights yourself, see what works best, then find a
rule"). Two pieces:

1. The fixed-weight grid. Every grid point is an ordinary follower with fixed weights, run by run.py as written-out
   followers (``GRID``, ``grid_followers``). Nothing new in the follower itself.
2. A section rule: one weight per cue for each coarse kind of section (sections.py: head, horn_solo, other_solo,
   other). At every update (50 ms) the follower looks up the section it is in and uses that section's weights.
   The section comes from:
     live    the follower's OWN place estimate from the previous update, looked up in the form of the chart
             (which bars are heads and which are solos). Causal: what a live system could do
     oracle  the TRUE section at the update's time (sections.csv). Not causal: an upper bound for the rule

The form of the chart per take is ``gate.bar_form`` (the melody solo gate, 11-18): each bar of the unfolded chart gets the coarse section at
the moment the annotated place is in the middle of that bar.

Labelled choices (ours):
  - grid: rhythm fixed at 1 as the reference; harmony in {0.5, 1, 2}; melody v2 in {0.25, 0.5, 1, 2}: 12 points,
    B5+v2 (harmony 1, rhythm 1, melody 0.5) among them; plus two scale checks (0.5, 0.5, 0.25) and (2, 2, 1),
    B5+v2 halved and doubled, which test whether the overall size of the evidence matters against the tempo prior
  - the rule uses the 4 coarse kinds; "other" (intros, outros, unlabelled) keeps B5+v2's weights unless the rule
    says otherwise
  - live: the previous update's place (argmax of the place marginal, the follower's output); the first update uses
    the start place. Before the chart or past its end: "other"
  - weights switch at once at a section change (no ramp)
"""
from __future__ import annotations

import numpy as np

from .gate import bar_form  # noqa: F401  (the chart's form per bar; gate.py, 11-18)
from .sections import COARSE_KINDS, labels

CUE_ORDER = ("harmony", "rhythm", "melody_v2")  # the order the evidence is added (followers.py: B5+v2's order)
B5V2 = (1., 1., .5)

HARMONY = (.5, 1., 2.)
MELODY = (.25, .5, 1., 2.)
SCALE_CHECKS = {"s0.5": (.5, .5, .25), "s2": (2., 2., 1.)}


def grid_label(h, m):
    """'B5+v2' for B5+v2's point (named so it is the same follower as everywhere else), else 'h{h}_m{m}'."""
    return "B5+v2" if (h, 1., m) == B5V2 else f"h{h:g}_m{m:g}"


def grid_points():
    """{label: (harmony, rhythm, melody)}: the 12 grid points, then the 2 scale checks."""
    out = {grid_label(h, m): (h, 1., m) for h in HARMONY for m in MELODY}
    out.update(SCALE_CHECKS)
    return out


def written(label, weights):
    """run.py's written-out follower for fixed weights ('B5+v2' stays the named follower)."""
    if label == "B5+v2":
        return label
    return f"{label}=" + ",".join(f"{c}:{w:g}" for c, w in zip(CUE_ORDER, weights))


def grid_followers():
    return [written(k, w) for k, w in grid_points().items()]


# --- the section rule ------------------------------------------------------------------------------------------------

def parse_rule(text):
    """'head=1,1,1;horn_solo=2,1,0;other_solo=2,1,0' -> {kind: (harmony, rhythm, melody)}. Kinds left out keep B5+v2's
    weights. A kind may be '*' (every kind not named)."""
    rule, default = {}, B5V2
    for part in filter(None, (p.strip() for p in text.split(";"))):
        kind, eq, values = part.partition("=")
        kind = kind.strip()
        w = tuple(float(v) for v in values.split(","))
        if not eq or len(w) != 3:
            raise ValueError(f"bad rule part {part!r}: kind=harmony,rhythm,melody")
        if kind == "*":
            default = w
        elif kind in COARSE_KINDS:
            rule[kind] = w
        else:
            raise ValueError(f"unknown section kind {kind!r}; known: {COARSE_KINDS} or *")
    return {k: rule.get(k, default) for k in COARSE_KINDS}


def rule_text(rule):
    return ";".join(f"{k}={','.join(f'{x:g}' for x in rule[k])}" for k in COARSE_KINDS)


class LiveSection:
    """The coarse section kind at a place estimate (beats), from the chart's form."""

    def __init__(self, kinds_per_bar, bar_starts):
        self.kinds, self.bars = np.asarray(kinds_per_bar, str), np.asarray(bar_starts, float)

    def __call__(self, position_beats):
        k = int(np.searchsorted(self.bars, position_beats, side="right")) - 1
        if k < 0 or k >= len(self.kinds):
            return "other"
        return str(self.kinds[k])


def oracle_sections(samba, data, times):
    """The true coarse section kind at each update time."""
    return labels(samba, data["performance_id"], times)["coarse"]
