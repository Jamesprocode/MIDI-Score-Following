"""One take of a teacher run (run_teacher.py) as a timeline: where the follower is, and, per cue, whether turning the
cue up would help. It reads one frame file only (no dataset, no follower run).

Rows, top to bottom, all on the take's time axis:
  sections   the true section at each moment (head, horn solo, other solo, other)
  error      how far the follower's place is from the true place, in beats (log scale; the median of the surrounding
             second, so the 1/8-beat steps of the place grid do not show as a sawtooth; the lines at half a
             beat and 4 beats are teacher_report.py's "on track / off / lost")
  one row per cue: the share of the last ``--window`` seconds in which turning the cue up would have raised the
             belief on the true place (the teacher's slope > 0). Above one half the cue mostly helps (blue wash),
             below it mostly hurts (red wash). Gaps: the cue had no opinion, or its weight made no difference

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.plot_teacher RUN --take sync/66-nardis/preferred \\
      [--variant fixed_best] [--window 2] --out hmm_follower/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .teacher_report import NO_BELIEF, NO_DIFFERENCE  # noqa: E402

TRUE = "#2a78d6"                       # the palette of this folder's other figures (plot_cue_scores.py)
INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"

HURTS = "#e34948"                      # the diverging pair's other pole (blue <-> red, validated with the palette script)
BAND = ("#eceae4", "#dedcd4")          # two neutral tints for the section band: names are printed, not colour-coded
SECTION_NAMES = {"head": "head", "horn_solo": "horn solo", "other_solo": "other solo", "other": "other"}
CUE_NAMES = {"harmony": "Harmony", "rhythm": "Rhythm", "melody_v2": "Melody"}
VARIANT_NAMES = {"fixed_best": "fixed weights 1 / 0.5 / 0.5", "fixed_B5+v2": "B5+v2, fixed weights 1 / 1 / 0.5",
                 "oracle": "the per-moment teacher"}


def rolling_share(helps, counts, width):
    """Centred rolling share of ``helps`` among the updates that count; NaN where fewer than a quarter count."""
    kernel = np.ones(width)
    n = np.convolve(counts.astype(float), kernel, mode="same")
    k = np.convolve((helps & counts).astype(float), kernel, mode="same")
    return np.where(n >= width / 4, k / np.maximum(n, 1), np.nan)


def rolling_median(values, width):
    """Centred rolling median over ``width`` updates (shorter at the two ends)."""
    half = width // 2
    return np.array([np.median(values[max(0, k - half):k + half + 1]) for k in range(len(values))])


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=2)
    ax.set_facecolor(SURFACE)


def plot(frame, variant, window, path):
    z = np.load(frame)
    variants = [str(v) for v in z["variants"]]
    if variant not in variants:
        raise SystemExit(f"{frame} has no variant {variant!r} (it has {variants})")
    i = variants.index(variant)
    cues = [str(c) for c in z["cues"]]
    times = z["update_times"] - z["update_times"][0]
    step = float(np.median(np.diff(times)))
    width = max(1, int(round(window / step)))
    slope, spoke, error = z["slope"][i], z["spoke"][i], np.abs(z["error"][i].astype(float))
    decided = (z["best"][i] >= 0) & (z["prior"][i] > NO_BELIEF)
    matters = spoke & (np.abs(np.nan_to_num(slope, nan=0.)) > NO_DIFFERENCE) & decided[:, None]
    kinds = [str(k) for k in z["sections"]]
    section = z["section"]
    edges = np.flatnonzero(np.diff(section)) + 1
    starts, stops = np.concatenate([[0], edges]), np.concatenate([edges, [len(section)]])
    bar = float((z["predicted_bar"][i] == z["truth_bar"]).mean())

    rows = 2 + len(cues)
    fig, axes = plt.subplots(rows, 1, figsize=(12, 1.1 + 1.45 * (rows - 1)), sharex=True,
                             gridspec_kw={"height_ratios": [.32, 1.] + [1.] * len(cues), "hspace": .32})
    fig.patch.set_facecolor(SURFACE)
    for ax in axes:
        style(ax)
        for edge in edges:      # section changes, as hairlines through every row
            ax.axvline(times[edge], color=GRID, linewidth=.8, zorder=0)

    band = axes[0]
    for n, (a, b) in enumerate(zip(starts, stops)):
        left, right = times[a], times[min(b, len(times) - 1)]
        band.axvspan(left, right, color=BAND[n % 2], linewidth=0)
        label = SECTION_NAMES.get(kinds[section[a]], kinds[section[a]])
        if right - left > .012 * times[-1] * len(label):          # only where the name fits
            band.text((left + right) / 2, .5, label, ha="center", va="center", fontsize=8, color=INK2)
    band.set_ylim(0, 1)
    band.set_yticks([])
    band.spines["bottom"].set_visible(False)
    band.set_title("Section", fontsize=9.5, color=INK, loc="left", pad=3)

    ax = axes[1]
    smooth = rolling_median(error, max(1, int(round(1. / step))))
    ax.plot(times, np.maximum(smooth, .06), color=INK2, linewidth=1.4, solid_joinstyle="round")
    for level, name in ((.5, "half a beat"), (4., "4 beats")):
        ax.axhline(level, color=AXIS, linewidth=.8, zorder=0)
        ax.text(times[-1], level, f" {name}", ha="left", va="center", fontsize=7.5, color=INK2, clip_on=False)
    ax.set_yscale("log")
    ax.set_ylim(.05, max(8., float(np.nanmax(error)) * 1.3))
    ax.set_yticks([.125, 1, 8] + ([64] if np.nanmax(error) > 40 else []))
    ax.set_yticklabels(["1/8", "1", "8"] + (["64"] if np.nanmax(error) > 40 else []))
    ax.minorticks_off()
    ax.set_title("How far the follower is from the true place (beats)", fontsize=9.5, color=INK, loc="left", pad=3)

    for c, cue in enumerate(cues):
        ax = axes[2 + c]
        share = rolling_share(slope[:, c] > 0, matters[:, c], width)
        ax.axhline(.5, color=AXIS, linewidth=.8, zorder=0)
        ax.fill_between(times, share, .5, where=share >= .5, color=TRUE, alpha=.14, linewidth=0, interpolate=True)
        ax.fill_between(times, share, .5, where=share < .5, color=HURTS, alpha=.20, linewidth=0, interpolate=True)
        ax.plot(times, share, color=TRUE, linewidth=1.6, solid_joinstyle="round", solid_capstyle="round")
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks([0, .5, 1])
        ax.set_yticklabels(["never", "half", "always"])
        said = float(matters[:, c].mean())
        helped = float((slope[:, c] > 0)[matters[:, c]].mean()) if matters[:, c].any() else np.nan
        ax.set_title(f"{CUE_NAMES.get(cue, cue)}: does turning it up help?   It has a say in {said:.0%} of the "
                     f"take, and helps in {helped:.0%} of that", fontsize=9.5, color=INK, loc="left", pad=3)
    axes[-1].set_xlabel("time in the take (seconds)", fontsize=8.5, color=INK2)
    axes[-1].set_xlim(0, times[-1])
    take = Path(frame).stem.replace("__", " / ")
    fig.suptitle(f"{take}:  {VARIANT_NAMES.get(variant, variant)}  (right bar at {bar:.0%} of the checks)", x=.01,
                 ha="left", fontsize=12, color=INK, y=.995)
    fig.text(.01, .012, f"Each cue row: the share of the surrounding {window:g} s in which more of the cue would have "
             f"put more belief on the true place.\nBlue wash: mostly helps. Red wash: mostly hurts. Gaps: the cue had "
             f"no say (no opinion, or its weight made no difference).", ha="left", va="bottom", fontsize=8,
             color=INK2, linespacing=1.5)
    fig.subplots_adjust(left=.055, right=.93, top=.90, bottom=.125)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--take", nargs="+", required=True, help="performance ids, e.g. sync/66-nardis/preferred")
    parser.add_argument("--variant", default="fixed_best")
    parser.add_argument("--window", type=float, default=2., help="seconds of the rolling share")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for take in args.take:
        stem = take.replace("/", "__")
        frame = Path(args.run) / "frames" / f"{stem}.npz"
        if not frame.exists():
            raise SystemExit(f"no frame file {frame}")
        print(plot(frame, args.variant, args.window, args.out / f"teacher_timeline_{stem}_{args.variant}.png"))


if __name__ == "__main__":
    main()
