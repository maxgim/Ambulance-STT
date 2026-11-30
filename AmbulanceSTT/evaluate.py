"""Compare faster-whisper on raw vs denoised audio.

Folder layout:
    clips/
        nurse01.wav
        nurse01.txt     <- optional reference transcript (enables WER)
        nurse02.wav
        ...

Usage:
    pip install jiwer
    python evaluate.py clips/ [--save-clean clean_out/]
"""
import argparse
import re
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel

from denoise import denoise_16k, load_16k_mono, WHISPER_SR

try:
    import jiwer
except ImportError:
    jiwer = None


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def transcribe(model, audio) -> str:
    segments, _ = model.transcribe(
        audio, language="en", beam_size=5, vad_filter=True
    )
    return " ".join(s.text.strip() for s in segments).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", type=Path)
    ap.add_argument("--save-clean", type=Path, default=None)
    ap.add_argument("--model", default="small.en")
    args = ap.parse_args()

    whisper = WhisperModel(args.model, device="cpu", compute_type="int8")
    if args.save_clean:
        args.save_clean.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.clips.iterdir()
                   if p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"})
    raw_wers, clean_wers = [], []

    for p in files:
        audio = load_16k_mono(p)
        clean = denoise_16k(audio)
        if args.save_clean:
            sf.write(str(args.save_clean / (p.stem + ".wav")), clean,
                     WHISPER_SR, subtype="PCM_16")

        raw_text = transcribe(whisper, audio)
        clean_text = transcribe(whisper, clean)

        print(f"\n=== {p.name} ===")
        print("RAW  :", raw_text)
        print("CLEAN:", clean_text)

        ref_path = p.with_suffix(".txt")
        if jiwer and ref_path.exists():
            ref = normalize(ref_path.read_text(encoding="utf-8"))
            if ref:
                w_raw = jiwer.wer(ref, normalize(raw_text))
                w_clean = jiwer.wer(ref, normalize(clean_text))
                raw_wers.append(w_raw)
                clean_wers.append(w_clean)
                print(f"WER raw={w_raw:.2%}  clean={w_clean:.2%}")

    if raw_wers:
        n = len(raw_wers)
        print("\n================ SUMMARY ================")
        print(f"Clips with references: {n}")
        print(f"Mean WER raw  : {sum(raw_wers) / n:.2%}")
        print(f"Mean WER clean: {sum(clean_wers) / n:.2%}")
    elif not jiwer:
        print("\nInstall jiwer (pip install jiwer) and add .txt references to get WER.")
    else:
        print("\nNo .txt reference transcripts found, so no WER computed.")


if __name__ == "__main__":
    main()