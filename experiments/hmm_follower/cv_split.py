"""The 5-fold, song-level cross-validation split over all 76 SAMBA songs (152 takes), 2026-12-02.

Why: the official split (samba_split.py: 60 train songs, 16 test songs) tests on 32 takes, none of which B5+v2 loses,
so a change that mainly stops the follower getting lost (the 11-30 weight grid) cannot show there. Cross-validation
scores every take once, on tables and weights fitted without its song.

How the folds are made (ours, labelled):
  fold 0     the 16 official val + test songs (samba_split.TEST: 6 live, 10 click), unchanged. Fold 0 is therefore
             the 11-04 train/test split itself: its melody tables (crepe_split), its z-score (zscore_train.json) and
             its training-side grid runs (hmmf_wgrid_train, hmmf_wgrid_ext_train) already exist, and refitting them
             is the reproduction check
  folds 1-4  the 60 official train songs, shuffled within each protocol with numpy's default_rng(SEED), then dealt
             in turn to folds 1, 2, 3, 4: 5 live + 10 click songs each
Both takes of a song are always in the same fold (a fold is a set of songs). Balance: 16/15/15/15/15 songs, live
6/5/5/5/5, click 10 each, the closest possible for 26 live and 50 click songs. No tune is in both protocols (checked
11-05), so a held-out song is held out in both protocols.

The split is saved once (params/cv5_split.json) and read from there afterwards; writing it again checks that the
same seed gives the same folds.

  cd experiments && yamaha_timing/.venv/bin/python -m hmm_follower.cv_split --samba "../Dataset/SAMBA dataset" --write
  yamaha_timing/.venv/bin/python -m hmm_follower.cv_split --fold 2 --heldout     # take ids of fold 2
  yamaha_timing/.venv/bin/python -m hmm_follower.cv_split --fold 2 --training    # take ids of folds 0, 1, 3, 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FOLDS = 5
SEED = 20261202                 # ours: the date
TAKES = ("alternate", "preferred")
SPLIT_FILE = Path(__file__).resolve().parent / "params" / "cv5_split.json"


def _samba_split():
    from . import legacy  # noqa: F401  (melody_evidence on sys.path)
    import samba_split
    return samba_split


def songs_on_disk(samba):
    """{"sync/50-almost_like_being_in_love", ...}: every song folder of both protocols, each with both takes."""
    out = []
    for protocol in ("sync", "async"):
        for folder in sorted((Path(samba) / f"{protocol}_audio" / "songs").iterdir()):
            if not folder.is_dir():
                continue
            missing = [t for t in TAKES if not (folder / t / "annotations").is_dir()]
            if missing:
                raise SystemExit(f"{folder} lacks the take(s) {missing}")
            out.append(f"{protocol}/{folder.name}")
    return out


def make(samba, seed=SEED):
    """The split as a dict (see the module docstring)."""
    split = _samba_split()
    songs = songs_on_disk(samba)
    side = {}
    for song in songs:
        protocol, number = split.song_of(song + "/x")
        if number in split.TEST[protocol]:
            side[song] = "test"
        elif number in split.TRAIN[protocol]:
            side[song] = "train"
        else:
            raise SystemExit(f"{song} is in neither side of samba_split.py")
    if len(songs) != 76 or sum(s == "test" for s in side.values()) != 16:
        raise SystemExit(f"expected 76 songs (16 official test), found {len(songs)}")
    rng = np.random.default_rng(seed)
    fold_of = {s: 0 for s in songs if side[s] == "test"}
    for protocol in ("sync", "async"):  # one shuffle per protocol, sync first (fixed order)
        pool = sorted(s for s in songs if side[s] == "train" and s.startswith(protocol + "/"))
        order = rng.permutation(len(pool))
        for i, k in enumerate(order):
            fold_of[pool[k]] = 1 + i % (FOLDS - 1)
    folds = []
    for f in range(FOLDS):
        members = sorted(s for s in songs if fold_of[s] == f)
        folds.append({"fold": f, "songs": members, "takes": [f"{s}/{t}" for s in members for t in TAKES],
                      "live_songs": sum(s.startswith("sync/") for s in members),
                      "click_songs": sum(s.startswith("async/") for s in members)})
    return {"what": "5-fold song-level cross-validation over all 76 SAMBA songs (both takes of a song in one fold)",
            "made": "2026-12-02", "seed": seed, "folds_count": FOLDS,
            "method": "fold 0 = the official val + test songs (samba_split.TEST); folds 1-4 = the 60 official train "
                      "songs, shuffled per protocol (sync first) with numpy default_rng(seed).permutation over the "
                      "sorted song ids, dealt in turn to folds 1, 2, 3, 4",
            "folds": folds, "fold_of_song": dict(sorted(fold_of.items()))}


def load(path=SPLIT_FILE):
    return json.loads(Path(path).read_text())


def song_of(performance_id):
    """'sync/66-nardis/alternate' -> 'sync/66-nardis'."""
    return "/".join(performance_id.split("/")[:2])


def fold_of(performance_id, split=None):
    split = split or load()
    return split["fold_of_song"][song_of(performance_id)]


def heldout_takes(fold, split=None):
    """The take ids of ``fold`` (scored with tables and weights fitted on the other folds)."""
    split = split or load()
    return list(split["folds"][fold]["takes"])


def training_takes(fold, split=None):
    """The take ids of every other fold (what fold ``fold``'s tables, z-score and weights are fitted on)."""
    split = split or load()
    return sorted(t for g in split["folds"] if g["fold"] != fold for t in g["takes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samba", type=Path, help="the SAMBA dataset folder (for --write)")
    parser.add_argument("--write", action="store_true", help=f"write the split to {SPLIT_FILE.name} (or check it)")
    parser.add_argument("--split-file", type=Path, default=SPLIT_FILE)
    parser.add_argument("--fold", type=int)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--heldout", action="store_true", help="print the fold's take ids")
    which.add_argument("--training", action="store_true", help="print the other folds' take ids")
    args = parser.parse_args()
    if args.write:
        if not args.samba:
            raise SystemExit("--write needs --samba")
        split = make(args.samba)
        if args.split_file.exists():
            if load(args.split_file)["folds"] != split["folds"]:
                raise SystemExit(f"{args.split_file} exists and differs from what seed {SEED} gives; not overwritten")
            print(f"{args.split_file} unchanged")
        else:
            args.split_file.parent.mkdir(parents=True, exist_ok=True)
            args.split_file.write_text(json.dumps(split, indent=1) + "\n")
            print(f"wrote {args.split_file}")
        for g in split["folds"]:
            print(f"fold {g['fold']}: {len(g['songs'])} songs ({g['live_songs']} live, {g['click_songs']} click), "
                  f"{len(g['takes'])} takes")
        return
    split = load(args.split_file)
    if args.fold is None or not (args.heldout or args.training):
        raise SystemExit("give --write, or --fold F with --heldout or --training")
    print(" ".join(heldout_takes(args.fold, split) if args.heldout else training_takes(args.fold, split)))


if __name__ == "__main__":
    main()
