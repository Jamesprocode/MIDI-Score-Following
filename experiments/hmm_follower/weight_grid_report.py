"""Read the weight grid (weight_grid.py) and the section-rule runs: bar accuracy overall and per section, each
follower against a base (B5+v2), with per-song paired tests.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.weight_grid_report RUN [RUN ...] \\
      [--base B5+v2] [--md OUT.md] [--json OUT.json]

Several runs are merged take by take (a follower named in two runs: the later one is called RUNNAME:label).

What is reported (metrics.take_metrics, bar; means over takes, each take counting the same):
  overall     every check of the take; groups all / live (sync) / click (async); lost takes (median error > 4 beats)
  by section  only the checks in one coarse section (sections.py: head, horn_solo, other_solo, other), over the takes
              that have that section; share = that section's share of all checks
  paired      per song (the two takes of a song averaged first), follower - base, Wilcoxon signed-rank: mean, p, songs
              better / worse
  stitched    (grid only) the bar accuracy a take would get if each section's checks came from that section's best
              follower: an optimistic guide to what a section rule could gain, ignoring that a follower's state carries
              over a section change. Each section's best = highest mean over takes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import GROUPS, song_test, take_metrics
from .sections import COARSE_KINDS


def load_runs(runs):
    """{take id: {follower: {"overall": metrics, kind: metrics, ...}}}, plus each take's checks per kind, and the
    stitched per-kind correct counts {take: {kind: {follower: (correct, n)}}}."""
    values, counts, correct = {}, {}, {}
    seen = {}
    for run in runs:
        name = Path(run).name
        for f in sorted((Path(run) / "frames").glob("*.npz")):
            if f.stem.endswith(".tmp"):
                continue
            z = np.load(f)
            take = f.stem.replace("__", "/")
            kind = np.array([k if k in COARSE_KINDS else "other" for k in z["kind"].astype(str)])
            labels = [str(v) for v in z["variants"]]
            rename = {}
            for v in labels:
                owner = seen.setdefault(v, name)
                rename[v] = v if owner == name else f"{name}:{v}"
            row = values.setdefault(take, {})
            per = {"overall": take_metrics(z)}
            for k in COARSE_KINDS:
                if (kind == k).any():
                    per[k] = take_metrics(z, None, kind == k)
            for v in labels:
                row[rename[v]] = {part: m[v] for part, m in per.items()}
            counts[take] = {k: int((kind == k).sum()) for k in COARSE_KINDS}
            right = z["predicted_bar"] == z["truth_bar"][None, :]
            c = correct.setdefault(take, {})
            for k in COARSE_KINDS:
                for j, v in enumerate(labels):
                    c.setdefault(k, {})[rename[v]] = (int(right[j][kind == k].sum()), int((kind == k).sum()))
    return values, counts, correct


def by_group(values, follower, part, metric="bar", protocols=("sync", "async")):
    """{(protocol/song, take): value} as metrics.group, for one part (overall or a kind)."""
    out = {}
    for take, row in values.items():
        p, s, t = take.split("/")
        if p in protocols and follower in row and part in row[follower]:
            out[(f"{p}/{s}", t)] = row[follower][part][metric]
    return out


def mean(d):
    x = [v for v in d.values() if np.isfinite(v)]
    return float(np.mean(x)) if x else np.nan


def followers_of(values):
    return list(dict.fromkeys(v for row in values.values() for v in row))


def overall_table(values, base):
    fol = followers_of(values)
    lines = ["| follower | all bar | live bar | click bar | lost | Δ all vs " + base + " | per-song p | songs +/− |",
             "|---|---|---|---|---|---|---|---|"]
    rows = {}
    for v in fol:
        means = {g: mean(by_group(values, v, "overall", "bar", ps)) for g, ps in GROUPS.items()}
        lost = int(sum(bool(x) for x in by_group(values, v, "overall", "lost").values()))
        d, p, up, down, n = song_test(by_group(values, v, "overall"), by_group(values, base, "overall"))
        rows[v] = {**means, "lost": lost, "delta": d, "p": p, "up": up, "down": down, "songs": n}
        mark = "" if v != base else " (base)"
        lines.append(f"| {v}{mark} | {means['all']:.3f} | {means['live']:.3f} | {means['click']:.3f} | {lost} | "
                     + ("—" if v == base else f"{d:+.3f}") + " | " + ("—" if v == base else f"{p:.2g}")
                     + " | " + ("—" if v == base else f"{up}/{down}") + " |")
    return "\n".join(lines), rows


def section_table(values, counts, base):
    fol = followers_of(values)
    total = sum(sum(c.values()) for c in counts.values())
    share = {k: sum(c[k] for c in counts.values()) / total for k in COARSE_KINDS}
    head = "| follower | " + " | ".join(f"{k} ({share[k]:.0%})" for k in COARSE_KINDS) + " |"
    lines = [head, "|---|" + "---|" * len(COARSE_KINDS)]
    rows = {}
    for v in fol:
        cells = []
        for k in COARSE_KINDS:
            m = mean(by_group(values, v, k))
            if v == base:
                cells.append(f"**{m:.3f}**")
                rows.setdefault(v, {})[k] = {"bar": m}
                continue
            d, p, up, down, n = song_test(by_group(values, v, k), by_group(values, base, k))
            rows.setdefault(v, {})[k] = {"bar": m, "delta": d, "p": p, "up": up, "down": down, "songs": n}
            cells.append(f"{m:.3f} ({d:+.3f}, p {p:.2g}, {up}/{down})")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines), rows, share


def stitched(values, correct, rows):
    """Per kind the best follower (mean over takes); then each take's accuracy with each kind's checks taken from
    that kind's best: mean over takes."""
    fol = followers_of(values)
    best = {k: max(fol, key=lambda v: np.nan_to_num(rows[v][k]["bar"], nan=-1)) for k in COARSE_KINDS}
    per_take = {}
    for take, c in correct.items():
        right = sum(c[k][best[k]][0] for k in COARSE_KINDS if best[k] in c[k])
        n = sum(c[k][best[k]][1] for k in COARSE_KINDS if best[k] in c[k])
        p, s, t = take.split("/")
        per_take[(f"{p}/{s}", t)] = right / n if n else np.nan
    return best, per_take


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--base", default="B5+v2")
    parser.add_argument("--stitch", action="store_true", help="also the stitched per-section best (grid runs)")
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    values, counts, correct = load_runs(args.runs)
    if not values:
        raise SystemExit("no frames")
    out = [f"{len(values)} takes, {len({t.rsplit('/', 1)[0] for t in values})} songs; base {args.base}", "",
           "### Overall (bar accuracy)", ""]
    text, overall = overall_table(values, args.base)
    out += [text, "", "### By section (bar accuracy; in brackets: Δ vs base, per-song p, songs better/worse)", ""]
    text, sections, share = section_table(values, counts, args.base)
    out += [text]
    dump = {"overall": overall, "sections": sections, "share": share}
    if args.stitch:
        best, per_take = stitched(values, correct, sections)
        base = by_group(values, args.base, "overall")
        d, p, up, down, n = song_test(per_take, base)
        out += ["", "### Stitched per-section best (optimistic guide, not a run)", "",
                "best per section: " + ", ".join(f"{k} → {best[k]}" for k in COARSE_KINDS),
                f"stitched all bar {mean(per_take):.3f} vs base {mean(base):.3f}: {d:+.3f} (p {p:.2g}, {up}/{down})"]
        dump["stitched"] = {"best": best, "bar": mean(per_take), "delta": d, "p": p}
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")
    if args.json:
        args.json.write_text(json.dumps(dump, indent=1, default=float))


if __name__ == "__main__":
    main()
