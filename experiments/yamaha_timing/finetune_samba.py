"""Fine-tune the Lakh-trained timing network (lakh_r3b) on JazzSAMBA's training songs, then score beat tracking on
the test songs only. Beyond the strict Maezawa replication: our own experiment (2026-12-03).

Data (real_data.samba_takes: recorded piano MIDI only, the follower's rhythm input; sync takes with the timing
repair; the official split, as samba_split.py):
  train   official train songs (40 click + 20 live = 60 songs, 120 takes), minus the inner validation songs
  inner   --val-songs train songs (both takes), chosen with --seed, to pick the epoch (early stopping). The test
          songs are never used to choose anything
  test    official val + test songs (10 click + 6 live = 16 songs, 32 takes), scored once at the end
Labels: beat and bar phase per frame (32 bins each) from the annotated bars, beats splitting each bar evenly by the
numerator (exact on click takes; on live takes the bar lines are hand-placed every 2-8 bars). Frames outside the
annotated span are masked.

Choices (ours):
  - start from lakh_r3b's weights and train every layer (--init scratch: a randomly initialised network instead, as
    the no-pretraining control; the test still compares with --base, i.e. lakh_r3b, under the name "base", and the
    trained network keeps the name "finetuned"); Adam, linear warm-up then cosine decay, gradients clipped
    at 0.5 by value (as lakh_r3b)
  - --instruments: the parts merged into the input roll (one 88-key roll, as lakh_r3b reads it); drums are never
    transposed. The test compares base and trained network on the same parts
  - optional augmentation (--transpose, --edit; off by default, so samba_ft1 is unchanged): a random key shift per
    excerpt (the labels do not depend on pitch) and Lakh's note deletion / insertion (lakh._choose_notes)
  - training items: a random --crop-seconds excerpt of a take with the 6.4 s before it as unlabelled context (as
    lakh_r3b), time-stretched by a random factor in [1 - stretch, 1 + stretch] (the notes, labels and BPM condition
    move together); BPM condition given with probability 0.5 (as Lakh training), at the local annotated tempo
  - the epoch is chosen by the inner validation loss (beat + bar cross-entropy, BPM condition given), as lakh_r3b
    is chosen by its validation loss
  - final test: the base (lakh_r3b) and the fine-tuned best checkpoint, each with the BPM condition at the played
    tempo (median annotated beat, as analyze_samba.py / samba_breakdown) and withheld

Resumable (PACE ICE contract): ckpt_latest.pt in --out; SIGUSR1/SIGTERM save and exit 0; DONE when finished.
Curves and the test table go to W&B (project midi-score-following).

  python finetune_samba.py --samba DIR --init runs/lakh_r3b/best_model.pt --out $RUN_DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import wandb

from eval_real import phase_labels, run_take
from train_lakh import pad_batch, save_state, scheduled_lr
from yamaha_timing.lakh import IGNORE_INDEX, SynthesisConfig, crop_example, rasterize
from yamaha_timing.real_data import samba_takes
from yamaha_timing.config import TimingConfig
from yamaha_timing.model import YamahaTimingTCN
from yamaha_timing.training import load_checkpoint, masked_phase_loss, save_checkpoint

STOP = {"signal": None}
SETTINGS = ("epochs", "lr", "warmup_steps", "min_lr", "batch_size", "crop_seconds", "stretch", "transpose", "edit",
            "channels", "head_hidden", "instruments",
            "val_songs", "clip", "seed")
DEFAULTS = {"channels": 512, "head_hidden": 128, "instruments": ["piano"]}  # settings older checkpoints lack
HEADLINE = ("beat_f_measure", "beat_cmlt", "beat_amlt", "downbeat_f_measure", "downbeat_cmlt", "bar_acc",
            "bar_acc_within1", "beat_acc", "bar_loss", "beat_loss")


def played_bpm(take):
    """Median annotated beat as beats per minute (analyze_samba.py's BPM condition)."""
    return float(60 / np.median(np.diff(take.beats)))


def edit_notes(onsets, offsets, pitches, rng, transpose, edit, low=21, high=108, fixed=None):
    """Optional augmentation (off when both are 0, drawing nothing from ``rng``): shift every note by one random
    number of semitones in [-transpose, transpose - 1] (12 keys for transpose 6; notes pushed off the 88 keys are
    dropped), and, as Lakh training (lakh._choose_notes), delete each note with probability U(0, edit) and add
    Binomial(n, U(0, edit)) notes at random times, with a random existing note's length and a random pitch in range.
    ``fixed``: notes never shifted (drums: a General MIDI drum note names a kit piece, not a pitch)."""
    if transpose:
        shift = int(rng.integers(-transpose, transpose))
        pitches = pitches + (shift if fixed is None else np.where(fixed, 0, shift))
        keep = (pitches >= low) & (pitches <= high)
        onsets, offsets, pitches = onsets[keep], offsets[keep], pitches[keep]
    if edit and len(onsets):
        keep = rng.random(len(onsets)) >= rng.uniform(0, edit)
        if not keep.any():
            keep[rng.integers(len(keep))] = True
        onsets, offsets, pitches = onsets[keep], offsets[keep], pitches[keep]
        added = rng.binomial(len(onsets), rng.uniform(0, edit))
        if added:
            donor = rng.integers(len(onsets), size=added)
            start = rng.uniform(onsets.min(), onsets.max(), size=added)
            onsets = np.concatenate((onsets, start))
            offsets = np.concatenate((offsets, start + (offsets[donor] - onsets[donor])))
            pitches = np.concatenate((pitches, rng.integers(pitches.min(), pitches.max() + 1, size=added)))
        order = np.argsort(onsets, kind="stable")
        onsets, offsets, pitches = onsets[order], offsets[order], pitches[order]
    return onsets, offsets, pitches


def render(take, rng, timing, stretch, max_note, transpose=0, edit=0):
    """One training example of a real take, in the format of lakh.render_example (with the silent lead-in)."""
    s = rng.uniform(1 - stretch, 1 + stretch)
    onsets, offsets, pitches = edit_notes(take.onsets, np.minimum(take.offsets, take.onsets + max_note),
                                          take.pitches, rng, transpose, edit, fixed=getattr(take, "drums", None))
    onsets, offsets = onsets * s, offsets * s
    beats, downbeats, span_end = take.beats * s, take.downbeats * s, take.span[1] * s
    rate = timing.frame_rate
    frames = int(math.ceil(max(span_end, offsets.max()) * rate)) + 1
    roll = rasterize(onsets, offsets, pitches, frames, rate, timing.midi_low, timing.input_pitches)
    times = np.arange(frames) / rate
    beat = phase_labels(times, beats, timing.beat_bins, end=span_end)
    bar = phase_labels(times, downbeats, timing.bar_bins, end=span_end)
    mask = (beat >= 0) & (bar >= 0)
    beat[~mask], bar[~mask] = IGNORE_INDEX, IGNORE_INDEX
    edges = np.append(beats, span_end)
    i = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(edges) - 2)
    bpm = (60 / np.diff(edges))[i].astype(np.float32)
    given = rng.random() < 0.5
    lead = timing.context_frames - 1
    pad = lambda values, fill: np.concatenate((np.full(lead, fill, dtype=values.dtype), values))
    return {"roll": np.concatenate((np.zeros((lead, roll.shape[1]), np.uint8), roll)),
            "beat": pad(beat.astype(np.int64), IGNORE_INDEX), "bar": pad(bar.astype(np.int64), IGNORE_INDEX),
            "mask": pad(mask, False), "bpm": pad(bpm, np.float32(120.0)),
            "hint_valid": pad(np.full(frames, given), False), "beats": pad(times.astype(np.float32), np.float32(0))}


class TakeExamples(Dataset):
    """Item (epoch, index) -> one cropped, stretched excerpt; the key fixes the randomness (resumable)."""

    def __init__(self, takes, timing, args):
        self.takes, self.timing, self.args = takes, timing, args
        self.crop = round(args.crop_seconds * timing.frame_rate)
        self.max_note = SynthesisConfig().max_note_seconds

    def __len__(self):
        return len(self.takes)

    def __getitem__(self, key):
        epoch, index = key
        rng = np.random.default_rng([self.args.seed, epoch, index])
        example = render(self.takes[index], rng, self.timing, self.args.stretch, self.max_note,
                         self.args.transpose, self.args.edit)
        example = crop_example(example, rng, self.crop, self.timing.context_frames - 1)
        if not example["mask"].any():  # an excerpt before the annotations start: take the take's start instead
            example = render(self.takes[index], rng, self.timing, self.args.stretch, self.max_note,
                             self.args.transpose, self.args.edit)
            example = {k: v[:self.timing.context_frames - 1 + self.crop] for k, v in example.items()}
        example["roll"] = example["roll"].astype(np.float32)
        return {name: torch.from_numpy(np.ascontiguousarray(example[name]))
                for name in ("roll", "beat", "bar", "mask", "bpm", "hint_valid")}

    def epoch_keys(self, epoch):
        rng = np.random.default_rng([self.args.seed, epoch])
        return [(epoch, int(i)) for i in rng.permutation(len(self.takes))]


def score(model, takes, device, conditions):
    """Per take and condition: eval_real.run_take's beat/downbeat metrics and frame phase scores."""
    model.eval()
    max_note = SynthesisConfig().max_note_seconds
    rows = []
    for take in takes:
        for condition in conditions:
            bpm = played_bpm(take) if condition == "played" else None
            result, _ = run_take(model, take, bpm, device, max_note)
            rows.append({"take": f"{take.info['protocol']}/{take.name}", "protocol": take.info["protocol"],
                         "split": take.info["split"], "meter": take.info["meter"], "hint": condition,
                         "played_bpm": round(played_bpm(take), 2), **{k: float(v) for k, v in result.items()}})
    model.train()
    return rows


def mean_rows(rows, keys=HEADLINE):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


def load_takes(root, instruments):
    """samba_takes with the parts in ``instruments`` merged into one note list (real_data: piano recorded; bass and
    horns transcribed, CREPE parts when SAMBA_CLEANED_MIDI is set; drums recorded on click takes, transcribed on live
    takes; all on the annotation clock). Drums are loaded on their own so each take keeps a boolean ``drums`` mask
    over its notes (not transposed)."""
    pitched = tuple(i for i in instruments if i != "drums") or ("piano",)
    takes = [t for t in samba_takes(root, instruments=pitched) if "excluded" not in t.info]
    if "drums" in instruments:
        drums = {(t.info["protocol"], t.name): t for t in samba_takes(root, instruments=("drums",))}
        for t in takes:
            d = drums[(t.info["protocol"], t.name)]
            notes = np.concatenate([np.column_stack([t.onsets, t.offsets, t.pitches, np.zeros(len(t.onsets))]),
                                    np.column_stack([d.onsets, d.offsets, d.pitches, np.ones(len(d.onsets))])])
            notes = notes[np.argsort(notes[:, 0], kind="stable")]
            t.onsets, t.offsets, t.pitches = notes[:, 0], notes[:, 1], notes[:, 2].astype(np.int64)
            t.drums = notes[:, 3] > 0
            t.info["instruments"] += "+" + d.info["instruments"]
    return takes


def split_takes(args):
    takes = load_takes(args.samba, getattr(args, "instruments", ("piano",)))
    train = [t for t in takes if t.info["split"] == "train"]
    test = [t for t in takes if t.info["split"] in ("val", "test")]
    songs = sorted({(t.info["protocol"], t.info["song"]) for t in train})
    rng = np.random.default_rng(args.seed)
    inner = {songs[i] for i in rng.choice(len(songs), size=args.val_songs, replace=False)}
    val = [t for t in train if (t.info["protocol"], t.info["song"]) in inner]
    train = [t for t in train if (t.info["protocol"], t.info["song"]) not in inner]
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samba", type=Path, required=True)
    parser.add_argument("--init", required=True,
                        help='lakh_r3b best_model.pt to fine-tune, or "scratch" for a randomly initialised network '
                             "(same architecture unless --channels / --head-hidden say otherwise)")
    parser.add_argument("--base", type=Path, default=None,
                        help="the network the test compares against (default: --init; needed with --init scratch)")
    parser.add_argument("--channels", type=int, default=512, help="--init scratch only (lakh_r3b: 512)")
    parser.add_argument("--head-hidden", type=int, default=128, help="--init scratch only (lakh_r3b: 128)")
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("RUN_DIR", "runs/samba_ft")))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-seconds", type=float, default=120)
    parser.add_argument("--stretch", type=float, default=0.1)
    parser.add_argument("--transpose", type=int, default=0,
                        help="random shift in [-N, N-1] semitones per excerpt (6 = all 12 keys); 0 = off")
    parser.add_argument("--edit", type=float, default=0,
                        help="Lakh-style note deletion and insertion, each up to this share (0.1 as Lakh); 0 = off")
    parser.add_argument("--instruments", nargs="+", default=["piano"], choices=("piano", "bass", "horns", "drums"),
                        help="parts merged into the network's input roll (training and test; default piano, the "
                             "follower's rhythm input so far). Set SAMBA_CLEANED_MIDI for the CREPE bass and horns")
    parser.add_argument("--val-songs", type=int, default=6)
    parser.add_argument("--stop-patience", type=int, default=30)
    parser.add_argument("--clip", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="smoke tests: this many takes per set")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()
    for name in ("SIGUSR1", "SIGTERM"):
        signal.signal(getattr(signal, name), lambda signum, _: STOP.update(signal=signal.Signals(signum).name))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    train, val, test = split_takes(args)
    if args.limit:
        train, val, test = train[:args.limit], val[:args.limit], test[:args.limit]
    if args.init == "scratch":
        if args.base is None:
            raise SystemExit("--init scratch needs --base (the network the test compares against)")
        torch.manual_seed(args.seed)
        model, provenance = YamahaTimingTCN(TimingConfig(channels=args.channels, head_hidden=args.head_hidden)), {}
    else:
        model, provenance = load_checkpoint(Path(args.init), "cpu")
        args.base = args.base or Path(args.init)
    model = model.to(device).train()
    timing = model.config
    data = TakeExamples(train, timing, args)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    state = {"epoch": 0, "steps": 0, "best_val": math.inf, "bad_epochs": 0, "history": []}

    latest = args.out / "ckpt_latest.pt"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        changed = {k: (saved["args"].get(k, DEFAULTS.get(k, 0)), getattr(args, k)) for k in SETTINGS
                   if saved["args"].get(k, DEFAULTS.get(k, 0)) != getattr(args, k)}
        if changed:
            raise SystemExit(f"{latest} was trained with other settings (saved, now): {changed}; use a new --out")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        state = {k: saved[k] for k in state}
        print(json.dumps({"resumed": str(latest), "epoch": state["epoch"]}), flush=True)
    from yamaha_timing import real_data
    parts = {}
    for t in train + val + test:
        parts[t.info["instruments"]] = parts.get(t.info["instruments"], 0) + 1
    sets = {"instruments": args.instruments, "cleaned_midi": real_data.CLEANED_MIDI or "", "parts_found": parts,
            "train_takes": len(train), "inner_val_takes": len(val), "test_takes": len(test),
            "inner_val": sorted({t.info["protocol"] + "/" + t.info["song"] for t in val}),
            "test_songs": sorted({t.info["protocol"] + "/" + t.info["song"] for t in test})}
    print(json.dumps({"device": str(device), **sets, "init_epoch": provenance.get("epoch")}), flush=True)
    (args.out / "sets.json").write_text(json.dumps(sets, indent=1))
    wandb.init(project="midi-score-following", job_type="finetune_samba",
               config={**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                       **{k: v for k, v in sets.items() if k.endswith("takes")}, "model": timing.to_dict()})

    def checkpoint(reason):
        save_state(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                            "args": {k: getattr(args, k) for k in SETTINGS}, "reason": reason, **state})

    if state["epoch"] == 0 and not state["history"]:  # the base model on the inner validation songs, for reference
        base = mean_rows(score(model, val, device, ("played",)))
        state["history"].append({"epoch": -1, **base})
        print(json.dumps({"base_inner_val": base}), flush=True)
        wandb.log({f"val/{k}": v for k, v in base.items()}, step=0)

    while state["epoch"] < args.epochs and state["bad_epochs"] < args.stop_patience:
        epoch, window, start = state["epoch"], [], time.time()
        for batch in DataLoader(data, batch_size=args.batch_size, sampler=data.epoch_keys(epoch),
                                collate_fn=pad_batch, num_workers=args.workers,
                                generator=torch.Generator().manual_seed(0)):
            to = lambda name: batch[name].to(device, non_blocking=True)
            outputs = model(to("roll"), bpm_hint=to("bpm"), hint_valid=to("hint_valid"))
            loss = masked_phase_loss(outputs, to("beat"), to("bar"), to("mask"), to("mask"))["total"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), args.clip)
            lr = scheduled_lr(state["steps"], args.lr, args.warmup_steps, "cosine",
                              args.epochs * steps_per_epoch, args.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            state["steps"] += 1
            window.append(loss.item())
        # an epoch is short (about 14 steps), so a stop signal is handled at the epoch's end
        metrics = mean_rows(score(model, val, device, ("played",)))
        improved = metrics["bar_loss"] + metrics["beat_loss"] < state["best_val"]
        if improved:
            state["best_val"], state["bad_epochs"] = metrics["bar_loss"] + metrics["beat_loss"], 0
            save_checkpoint(args.out / "best_model.pt", model, {
                "training_data": (f"trained from scratch on JazzSAMBA train songs ({len(train)} takes)"
                                  if args.init == "scratch" else
                                  f"{args.init} fine-tuned on JazzSAMBA train songs ({len(train)} takes)"),
                "init": str(args.init), "epoch": epoch, "validation": metrics, "music_benchmark": False})
        else:
            state["bad_epochs"] += 1
        record = {"epoch": epoch, "train_loss": float(np.mean(window)), "lr": lr, "improved": improved,
                  "seconds": round(time.time() - start, 1), **metrics}
        state["history"].append(record)
        state["epoch"] = epoch + 1
        print(json.dumps(record), flush=True)
        wandb.log({"train/loss": record["train_loss"], "lr": lr, "epoch": epoch + 1,
                   **{f"val/{k}": v for k, v in metrics.items()}, "val/best_loss": state["best_val"]},
                  step=state["steps"])
        checkpoint("epoch_end")
        if STOP["signal"]:
            print(json.dumps({"stopped_by": STOP["signal"], "epoch": state["epoch"]}), flush=True)
            wandb.finish()
            return

    # test: base vs fine-tuned, once
    rows = []
    for name, path in (("base", args.base), ("finetuned", args.out / "best_model.pt")):
        net = load_checkpoint(path, "cpu")[0].to(device)
        rows += [{"model": name, **r} for r in score(net, test, device, ("played", "withheld"))]
    with open(args.out / "test_rows.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| model | hint | subset | takes | " + " | ".join(HEADLINE) + " |", "|" + "---|" * (len(HEADLINE) + 4)]
    summary = {}
    for name in ("base", "finetuned"):
        for hint in ("played", "withheld"):
            for subset, protocols in (("all", ("async", "sync")), ("click", ("async",)), ("live", ("sync",))):
                sel = [r for r in rows if r["model"] == name and r["hint"] == hint and r["protocol"] in protocols]
                m = mean_rows(sel)
                summary[f"{name}/{hint}/{subset}"] = m
                lines.append(f"| {name} | {hint} | {subset} | {len(sel)} | "
                             + " | ".join(f"{m[k]:.3f}" for k in HEADLINE) + " |")
    (args.out / "test_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    wandb.log({**{f"test/{k}/{m}": v for k, d in summary.items() for m, v in d.items()},
               "test/rows": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
    wandb.summary.update({f"test/{k}/{m}": v for k, d in summary.items() for m, v in d.items()})
    checkpoint("finished")
    wandb.finish()
    (args.out / "DONE").touch()
    print(json.dumps({"finished": True, "epochs": state["epoch"], "best_val": state["best_val"]}), flush=True)


if __name__ == "__main__":
    main()
