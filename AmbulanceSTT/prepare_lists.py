"""Split clean-speech and noise folders into train/valid/test file lists.

Usage:
    python prepare_lists.py \
        --speech clean_speech/ \
        --noise ambulance=noise/ambulance firetruck=noise/firetruck traffic=noise/traffic \
        --weights ambulance=3 firetruck=1 traffic=1 \
        --out lists/

Writes (absolute paths, one per line):
    lists/speech_train.txt  speech_valid.txt  speech_test.txt
    lists/noise_train.txt   noise_valid.txt   noise_test.txt

Splitting is by FILE so no clip leaks between train and test.
--weights repeats a category's training files so it is sampled more often.
"""
import argparse
import random
from pathlib import Path

import soundfile as sf

EXTS = {".wav", ".flac", ".ogg"}


def list_audio(folder: Path):
    return sorted(p.resolve() for p in folder.rglob("*") if p.suffix.lower() in EXTS)


def hours(files):
    total = 0.0
    for p in files:
        try:
            total += sf.info(str(p)).duration
        except RuntimeError:
            pass
    return total / 3600


def split(files, rng, valid=0.1, test=0.1, contiguous=False):
    files = files[:]
    if not contiguous:
        rng.shuffle(files)
    n = len(files)
    n_test = max(1, int(n * test)) if n >= 10 else 0
    n_valid = max(1, int(n * valid)) if n >= 10 else 0
    if contiguous:
        # sorted-name order: last block = test, block before it = valid
        # (keeps neighboring slices of one recording in the same split)
        a, b = n - n_test - n_valid, n - n_test
        return files[:a], files[a:b], files[b:]
    return files[n_test + n_valid:], files[n_test:n_test + n_valid], files[:n_test]


def write(path: Path, files, repeat=1):
    with open(path, "w") as f:
        for p in files:
            for _ in range(repeat):
                f.write(f"{p}\n")


def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", type=Path, required=True)
    ap.add_argument("--noise", nargs="+", required=True, help="name=folder ...")
    ap.add_argument("--weights", nargs="*", help="name=int ...")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--contiguous", action="store_true",
                    help="split noise by sorted-name blocks instead of randomly "
                         "(use when clips are slices of longer recordings)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    noise_dirs = parse_kv(args.noise)
    weights = {k: int(v) for k, v in parse_kv(args.weights).items()}

    # Speech
    sp = list_audio(args.speech)
    if not sp:
        raise SystemExit("No speech files found. Clean speech is required for training.")
    tr, va, te = split(sp, rng)
    for name, fl in (("train", tr), ("valid", va), ("test", te)):
        write(args.out / f"speech_{name}.txt", fl)
    print(f"speech: {len(tr)} train / {len(va)} valid / {len(te)} test "
          f"({hours(sp):.1f} h total)")

    # Noise, split per category so every category appears in every split
    n_tr, n_va, n_te = [], [], []
    for cat, folder in noise_dirs.items():
        files = list_audio(Path(folder))
        if not files:
            print(f"WARNING: no audio in {folder}")
            continue
        tr, va, te = split(files, rng, contiguous=args.contiguous)
        w = weights.get(cat, 1)
        n_tr += tr * w
        n_va += va
        n_te += te
        print(f"noise[{cat}]: {len(tr)} train (x{w}) / {len(va)} valid / "
              f"{len(te)} test ({hours(files):.2f} h total)")
        if len(files) < 10:
            print(f"  note: only {len(files)} files, so no valid/test split was made "
                  f"for {cat}")

    rng.shuffle(n_tr)
    write(args.out / "noise_train.txt", n_tr)
    write(args.out / "noise_valid.txt", n_va)
    write(args.out / "noise_test.txt", n_te)
    print("Lists written to", args.out)


if __name__ == "__main__":
    main()