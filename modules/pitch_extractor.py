"""
modules/pitch_extractor.py — F0 (fundamental frequency) extraction.

Uses librosa pYIN — fast, no GPU, no model download required.
Returns a unified PitchData dataclass for downstream use.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PYIN_FMAX, PYIN_FMIN, SAMPLE_RATE,
)


# ── Data container ────────────────────────────────────────────────────────────

@dataclass
class PitchData:
    """
    Stores per-frame pitch information.

    times      : float32 array — time in seconds for each frame
    frequencies: float32 array — estimated F0 in Hz  (0.0 = unvoiced)
    confidence : float32 array — voicing confidence  [0, 1]
    cents      : float32 array — pitch in cents relative to median voiced pitch
                                 (key-invariant; useful for melody comparison)
    voiced_mask: bool    array — True where frequency is valid (above threshold)
    """
    times      : np.ndarray
    frequencies: np.ndarray
    confidence : np.ndarray
    cents      : np.ndarray
    voiced_mask: np.ndarray

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0


# ── Internal helpers ──────────────────────────────────────────────────────────

def _hz_to_cents_normalised(frequencies: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Convert Hz to cents relative to the median voiced pitch.
    Unvoiced frames are set to 0.
    Result is key-invariant — good for comparing shape of melody contour.
    """
    cents = np.zeros_like(frequencies)
    voiced_f = frequencies[mask]
    if len(voiced_f) == 0:
        return cents
    f_ref = float(np.median(voiced_f))
    # avoid log(0)
    safe_f = np.where(mask & (frequencies > 0), frequencies, f_ref)
    cents_raw = 1200.0 * np.log2(safe_f / f_ref)
    cents[mask] = cents_raw[mask]
    return cents.astype(np.float32)


# ── pYIN extractor ───────────────────────────────────────────────────────────

def extract_pitch_pyin(audio: np.ndarray, sr: int = SAMPLE_RATE) -> PitchData:
    """
    Extract F0 using librosa's probabilistic YIN (pYIN).
    No model download, no GPU — fast and accurate for singing analysis.
    """
    import librosa

    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=PYIN_FMIN,
        fmax=PYIN_FMAX,
        sr=sr,
    )

    # librosa pYIN returns NaN for unvoiced frames
    frequencies = np.where(np.isnan(f0), 0.0, f0).astype(np.float32)
    confidence  = voiced_probs.astype(np.float32)
    times       = librosa.times_like(f0, sr=sr).astype(np.float32)
    voiced_mask = voiced_flag.astype(bool)

    cents = _hz_to_cents_normalised(frequencies, voiced_mask)

    return PitchData(
        times=times,
        frequencies=frequencies,
        confidence=confidence,
        cents=cents,
        voiced_mask=voiced_mask,
    )


# ── Unified entry point ───────────────────────────────────────────────────────

def extract_pitch(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    use_crepe: bool = False,  # kept for API compatibility; pYIN is always used
) -> PitchData:
    """
    Extract pitch using librosa pYIN.

    Parameters
    ----------
    audio     : mono float32 audio array
    sr        : sample rate
    use_crepe : ignored (TensorFlow/CREPE removed); pYIN is always used
    """
    return extract_pitch_pyin(audio, sr)
