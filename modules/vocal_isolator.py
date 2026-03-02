"""
modules/vocal_isolator.py — Isolate vocals from a mixed audio file using Demucs v4.

Demucs is called as a subprocess so it runs in its own process with full GPU access.
Results are cached in OUTPUTS_DIR so a song only needs to be separated once.
"""

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DEMUCS_MODEL, DEMUCS_STEMS, OUTPUTS_DIR, SAMPLE_RATE


# ── Helpers ───────────────────────────────────────────────────────────────────

def _file_hash(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-1 of the first MB of a file — fast enough for cache keying."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(chunk))
    return h.hexdigest()[:12]


def _demucs_vocal_path(source_path: Path) -> Path:
    """
    Demucs writes separated stems to:
      <out_dir>/<model>/<track_name>/vocals.wav
    Return the expected path.
    """
    stem_dir = OUTPUTS_DIR / DEMUCS_MODEL / source_path.stem
    return stem_dir / "vocals.wav"


# ── Main API ──────────────────────────────────────────────────────────────────

def isolate_vocals(source_path: Path, progress_callback=None) -> Path:
    """
    Run Demucs on *source_path* and return the path to the isolated vocals WAV.

    The result is cached — if the vocals file already exists for this source,
    Demucs is not re-run.

    Parameters
    ----------
    source_path      : Path to input audio file (wav, mp3, flac, …)
    progress_callback: optional callable(msg: str) for Streamlit status updates

    Returns
    -------
    Path to isolated vocals WAV at SAMPLE_RATE Hz, mono.
    """
    vocal_path = _demucs_vocal_path(source_path)

    if vocal_path.exists():
        if progress_callback:
            progress_callback(f"♻️  Using cached vocals: {vocal_path.name}")
        return _ensure_mono_resampled(vocal_path)

    if progress_callback:
        progress_callback("🎸 Isolating vocals with Demucs (this may take 1–3 minutes)…")

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems", DEMUCS_STEMS,
        "--name", DEMUCS_MODEL,
        "--out", str(OUTPUTS_DIR),
        str(source_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"Demucs failed (exit {result.returncode}):\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )

    if not vocal_path.exists():
        # Demucs may append extra path segments depending on version — search
        matches = list(OUTPUTS_DIR.rglob("vocals.wav"))
        if not matches:
            raise FileNotFoundError(
                f"Demucs ran successfully but vocals.wav not found under {OUTPUTS_DIR}.\n"
                f"Demucs stdout: {result.stdout}"
            )
        vocal_path = matches[-1]  # take the most recently created

    if progress_callback:
        progress_callback("✅ Vocal isolation complete.")

    return _ensure_mono_resampled(vocal_path)


def _ensure_mono_resampled(path: Path) -> Path:
    """
    Demucs can output stereo / 44100 Hz. Convert to mono SAMPLE_RATE if needed.
    Writes a *_mono.wav next to the original if conversion was necessary.
    """
    import librosa

    audio, sr = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    mono_path = path.with_stem(path.stem + "_mono")
    sf.write(str(mono_path), audio, SAMPLE_RATE, subtype="PCM_16")
    return mono_path


def load_vocals(vocal_path: Path) -> tuple[np.ndarray, int]:
    """Load an already-separated vocals WAV into a numpy array."""
    import librosa
    audio, sr = librosa.load(str(vocal_path), sr=SAMPLE_RATE, mono=True)
    return audio, sr
