"""DeepFilterNet helper: denoise 16 kHz mono audio (numpy in, numpy out).

Usage as a script:
    python denoise.py input_folder output_folder
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from df.enhance import enhance, init_df

WHISPER_SR = 16000
_state = None


def _load():
    global _state
    if _state is None:
        _state = init_df()  # (model, df_state, suffix); downloads weights on first run
    return _state


def denoise_16k(audio: np.ndarray) -> np.ndarray:
    """audio: float32 mono at 16 kHz. Returns denoised float32 mono at 16 kHz."""
    model, df_state, _ = _load()
    df_sr = df_state.sr()  # 48000
    wav = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
    wav = AF.resample(wav, WHISPER_SR, df_sr)
    clean = enhance(model, df_state, wav)
    clean = AF.resample(clean, df_sr, WHISPER_SR)
    return clean.squeeze(0).cpu().numpy().astype(np.float32)


def load_16k_mono(path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != WHISPER_SR:
        audio = AF.resample(torch.from_numpy(audio).unsqueeze(0), sr, WHISPER_SR)
        audio = audio.squeeze(0).numpy()
    return audio


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    files = [p for p in src.iterdir() if p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}]
    for p in sorted(files):
        out = denoise_16k(load_16k_mono(p))
        sf.write(str(dst / (p.stem + ".wav")), out, WHISPER_SR, subtype="PCM_16")
        print("done:", p.name)