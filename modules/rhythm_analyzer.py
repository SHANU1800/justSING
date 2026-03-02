"""
modules/rhythm_analyzer.py — Beat tracking and onset detection for timing comparison.

Uses librosa's Predominant Local Pulse (PLP) for rubato-tolerant tempo estimation
and onset detection for syllable-level timing.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import HOP_LENGTH, SAMPLE_RATE


# ── Data container ────────────────────────────────────────────────────────────

@dataclass
class RhythmData:
    """
    timing_onsets : times (s) of individual note / syllable onsets
    beat_times    : times (s) of inferred beats (may be unreliable on a-cappella)
    tempo_bpm     : estimated mean tempo in BPM
    onset_strength: onset strength envelope (parallel to beat grid)
    """
    timing_onsets : np.ndarray          # shape (M,)
    beat_times    : np.ndarray          # shape (K,)
    tempo_bpm     : float
    onset_strength: np.ndarray          # shape (T,)  — for plotting


# ── Core analysis ─────────────────────────────────────────────────────────────

def analyze_rhythm(audio: np.ndarray, sr: int = SAMPLE_RATE) -> RhythmData:
    """
    Analyse rhythm from an isolated vocal track.

    Strategy
    --------
    1. Compute onset strength envelope (spectral flux on vocal audio).
    2. Track beats using PLP — more robust for expressive / rubato singing than
       standard beat_track because it uses a predominant local pulse estimate.
    3. Detect fine-grained onsets for syllable-level timing comparison.
    """
    import librosa

    # 1. Onset strength
    onset_strength = librosa.onset.onset_strength(
        y=audio,
        sr=sr,
        hop_length=HOP_LENGTH,
    )

    # 2. Tempo + beats — use PLP for robustness on expressive singing
    pulse = librosa.beat.plp(
        y=audio,
        sr=sr,
        hop_length=HOP_LENGTH,
        onset_envelope=onset_strength,
    )
    # Derive beat frames from PLP (peaks in the pulse signal)
    beat_frames = np.flatnonzero(
        librosa.util.localmax(pulse) & (pulse > 0.5 * pulse.max())
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP_LENGTH)

    # Fallback: if PLP gave too few beats use standard beat_track
    if len(beat_times) < 2:
        tempo_arr, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_strength, sr=sr, hop_length=HOP_LENGTH
        )
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP_LENGTH)
        tempo_bpm = float(np.atleast_1d(tempo_arr)[0])
    else:
        # Estimate tempo from mean inter-beat interval
        if len(beat_times) >= 2:
            ibi_s = float(np.median(np.diff(beat_times)))    # inter-beat interval
            tempo_bpm = 60.0 / ibi_s if ibi_s > 0 else 0.0
        else:
            tempo_bpm = 0.0

    # 3. Fine-grained note onsets (syllable-level)
    onset_frames = librosa.onset.onset_detect(
        y=audio,
        sr=sr,
        hop_length=HOP_LENGTH,
        onset_envelope=onset_strength,
        units="frames",
        backtrack=True,      # snap onset to nearest energy dip (cleaner timing)
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP_LENGTH)

    return RhythmData(
        timing_onsets=onset_times.astype(np.float32),
        beat_times=beat_times.astype(np.float32),
        tempo_bpm=tempo_bpm,
        onset_strength=onset_strength.astype(np.float32),
    )


# ── Timing comparison helper ──────────────────────────────────────────────────

def compute_onset_offsets(
    ref_onsets: np.ndarray,
    user_onsets: np.ndarray,
    tolerance_s: float = 0.15,
) -> np.ndarray:
    """
    Match each reference onset to the nearest user onset within *tolerance_s*.
    Returns an array of signed timing offsets (seconds); positive = user is late.
    Unmatched reference onsets get offset = NaN.
    """
    offsets = np.full(len(ref_onsets), np.nan, dtype=np.float32)
    used = np.zeros(len(user_onsets), dtype=bool)

    for i, rt in enumerate(ref_onsets):
        diffs = np.abs(user_onsets - rt)
        diffs[used] = np.inf                  # don't reuse a user onset
        j = int(np.argmin(diffs))
        if diffs[j] <= tolerance_s:
            offsets[i] = float(user_onsets[j] - rt)
            used[j] = True

    return offsets
