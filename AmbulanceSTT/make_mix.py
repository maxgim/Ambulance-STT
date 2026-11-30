"""Create (noisy, clean) pairs by mixing clean speech with siren recordings.

Usage:
    python make_mix.py --speech clean_speech/ --noise sirens/ --out mixed/ \
        --n 1000 --snr-min -5 --snr-max 15

Output:
    mixed/noisy/0000.wav   speech + siren
    mixed/clean/0000.wav   clean speech target
    mixed/manifest.csv     which files and SNR were used
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

SR = 16000
EXTS = {".wav", ".flac", ".ogg"}


def load(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        audio = AF.resample(torch.from_numpy(audio).unsqueeze(0), sr, SR)
        audio = audio.squeeze(0).numpy()
    return audio


def fit_noise(noise: np.ndarray, length: int) -> np.ndarray:
    """Loop if too short, random crop if too long."""
    if len(noise) < length:
        noise = np.tile(noise, length // len(noise) + 1)
    start = random.randint(0, len(noise) - length)
    return noise[start:start + length]


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    sp_pow = np.mean(speech ** 2) + 1e-10
    n_pow = np.mean(noise ** 2) + 1e-10
    scale = np.sqrt(sp_pow / (n_pow * 10 ** (snr_db / 10)))
    return speech + scale * noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", type=Path, required=True)
    ap.add_argument("--noise", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--snr-min", type=float, default=-5)
    ap.add_argument("--snr-max", type=float, default=15)
    ap.add_argument("--max-seconds", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    speech_files = [p for p in args.speech.rglob("*") if p.suffix.lower() in EXTS]
    noise_files = [p for p in args.noise.rglob("*") if p.suffix.lower() in EXTS]
    if not speech_files or not noise_files:
        raise SystemExit("No audio files found in --speech or --noise.")

    (args.out / "noisy").mkdir(parents=True, exist_ok=True)
    (args.out / "clean").mkdir(parents=True, exist_ok=True)
    max_len = int(args.max_seconds * SR)

    with open(args.out / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "speech", "noise", "snr_db"])

        for i in range(args.n):
            sp_path = random.choice(speech_files)
            n_path = random.choice(noise_files)
            snr = random.uniform(args.snr_min, args.snr_max)

            speech = load(sp_path)[:max_len]
            if len(speech) < SR:  # skip clips under 1 s
                continue
            noise = fit_noise(load(n_path), len(speech))
            noisy = mix(speech, noise, snr)

            # avoid clipping; apply same gain to both so the pair stays consistent
            peak = max(np.abs(noisy).max(), np.abs(speech).max())
            if peak > 0.99:
                g = 0.99 / peak
                noisy, speech = noisy * g, speech * g

            name = f"{i:05d}.wav"
            sf.write(str(args.out / "noisy" / name), noisy, SR, subtype="PCM_16")
            sf.write(str(args.out / "clean" / name), speech, SR, subtype="PCM_16")
            writer.writerow([name, sp_path.name, n_path.name, f"{snr:.1f}"])

    print("Done. Pairs written to", args.out)


if __name__ == "__main__":
    main()