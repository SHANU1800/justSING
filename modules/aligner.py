"""
modules/aligner.py — Align user recording to the reference using FastDTW.

Chroma CQT features are used as alignment features because they are:
  - Pitch-class invariant (tolerant of slight key differences)
  - Robust to timbre differences (voice vs. original track vocals)
  - Commonly used in Music Information Retrieval for song alignment

Problem addressed (v2)
----------------------
A user's recording is almost always a *subsequence* of the original:
  - The original has an intro, outro, and instrumental breaks
  - The user only sings the portions they know (e.g. 3:40 of a 5:00 song)
Simple DTW over the full lengths produces terrible alignment in this case.

Solution — Subsequence alignment pipeline:
  1. Trim leading/trailing silence from the user recording
  2. Slide the user's chroma fingerprint over the reference using FFT cross-
     correlation to find the best matching start time in the original
  3. Crop the reference to [best_start : best_start + user_duration + margin]
  4. Run FastDTW only on the matched segment pair
The resulting warping path is used to:
  1. Map reference time → user time (frame-level time offset in ms)
  2. Resample pitch/onset arrays to a common length for direct comparison
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DTW_RADIUS, HOP_LENGTH, N_FFT, SAMPLE_RATE


# ── Data container ────────────────────────────────────────────────────────────

@dataclass
class AlignmentResult:
    """
    warping_path      : array of shape (P, 2) — each row = (ref_frame, user_frame)
    ref_times         : reference frame times in seconds  shape (P,)  relative to crop
    user_times        : corresponding user frame times    shape (P,)
    time_offsets      : user_time − ref_time in ms        shape (P,)  positive = user late
    distance          : total DTW cost (lower = more similar)
    ref_crop_start_sec: where the matched region starts in the *original* reference (seconds)
    ref_crop_end_sec  : where the matched region ends   in the *original* reference (seconds)
    """
    warping_path       : np.ndarray    # (P, 2)  int
    ref_times          : np.ndarray    # (P,)    float32  seconds
    user_times         : np.ndarray    # (P,)    float32  seconds
    time_offsets       : np.ndarray    # (P,)    float32  milliseconds
    distance           : float
    ref_crop_start_sec : float = 0.0   # offset into original reference audio
    ref_crop_end_sec   : float = 0.0   # end of matched region in original reference


# ── Feature extraction ────────────────────────────────────────────────────────

def _extract_chroma(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Extract chroma CQT features.
    Returns array of shape (12, T) — 12 pitch classes × T frames.
    """
    import librosa
    chroma = librosa.feature.chroma_cqt(
        y=audio,
        sr=sr,
        hop_length=HOP_LENGTH,
        bins_per_octave=36,     # higher resolution than default 12
        norm=2,                 # L2-normalise each column
    )
    return chroma.astype(np.float32)


def _frames_to_time(frames: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    return librosa.frames_to_time(frames, sr=sr, hop_length=HOP_LENGTH).astype(np.float32)


# ── Alignment ─────────────────────────────────────────────────────────────────

# ── Silence trimming ──────────────────────────────────────────────────────────

def trim_silence(
    audio       : np.ndarray,
    sr          : int   = SAMPLE_RATE,
    top_db      : float = 28.0,
    frame_length: int   = 2048,
    hop_length  : int   = 512,
) -> Tuple[np.ndarray, float, float]:
    """
    Remove leading and trailing silence.

    Returns
    -------
    trimmed    : audio with silence stripped
    start_sec  : position of first non-silent sample in original audio (seconds)
    end_sec    : position of last  non-silent sample in original audio (seconds)
    """
    import librosa
    _, (start_s, end_s) = librosa.effects.trim(
        audio, top_db=top_db, frame_length=frame_length, hop_length=hop_length
    )
    trimmed = audio[start_s:end_s]
    # Safety: if the result is suspiciously short (<0.5 s) keep original
    if len(trimmed) < int(sr * 0.5):
        return audio, 0.0, len(audio) / sr
    return trimmed, start_s / sr, end_s / sr


# ── Subsequence offset search ─────────────────────────────────────────────────

def find_subsequence_offset(
    ref_audio  : np.ndarray,
    user_audio : np.ndarray,
    sr         : int = SAMPLE_RATE,
    coarse_hop : int = 4096,
) -> Tuple[float, float, np.ndarray]:
    """
    Find where in *ref_audio* the user's singing best matches, using FFT-based
    cross-correlation of coarse chroma features.

    Algorithm
    ---------
    For each pitch class c, cross-correlate ref_chroma[c] with user_chroma[c]
    (reversed) using scipy fftconvolve with mode='valid'.  Summing over all
    12 channels gives a fast O(T log T) unnormalised dot-product score at
    every possible starting offset.  The argmax gives the best offset.

    Returns
    -------
    start_sec  : best match start time in ref_audio (seconds)
    end_sec    : estimated end of the matched region (seconds)
    sim_curve  : similarity score at every candidate offset (for UI display)
    """
    import librosa
    from scipy.signal import fftconvolve

    ref_chroma  = librosa.feature.chroma_cqt(
        y=ref_audio,  sr=sr, hop_length=coarse_hop, norm=2
    ).astype(np.float32)   # (12, T_ref)
    user_chroma = librosa.feature.chroma_cqt(
        y=user_audio, sr=sr, hop_length=coarse_hop, norm=2
    ).astype(np.float32)   # (12, T_user)

    T_ref  = ref_chroma.shape[1]
    T_user = user_chroma.shape[1]

    if T_user >= T_ref:
        # User is as long as (or longer than) the reference — no offset
        return 0.0, len(ref_audio) / sr, np.array([1.0])

    # FFT cross-correlation: sum across all 12 pitch classes
    n_offsets = T_ref - T_user + 1
    sim       = np.zeros(n_offsets, dtype=np.float32)
    for c in range(12):
        corr = fftconvolve(
            ref_chroma[c],
            user_chroma[c, ::-1],   # reverse user = cross-correlation
            mode="valid",
        )
        # corr has length n_offsets
        sim += corr[:n_offsets]

    sim /= float(T_user) + 1e-9    # normalise by window length

    best_i     = int(np.argmax(sim))
    hop_sec    = coarse_hop / sr
    start_sec  = best_i * hop_sec
    end_sec    = min((best_i + T_user) * hop_sec, len(ref_audio) / sr)

    return start_sec, end_sec, sim


# ── New primary entry point ───────────────────────────────────────────────────

def align_subsequence(
    ref_audio  : np.ndarray,
    user_audio : np.ndarray,
    sr         : int   = SAMPLE_RATE,
    trim_user  : bool  = True,
    margin_sec : float = 2.0,
    coarse_hop : int   = 4096,
) -> Tuple[AlignmentResult, np.ndarray, np.ndarray]:
    """
    Full subsequence alignment pipeline.

    Steps
    -----
    1. Trim leading / trailing silence from the user recording.
    2. Cross-correlate coarse chroma features to find the best start offset
       in the reference.
    3. Crop the reference to [start − margin : end + margin].
    4. Run FastDTW on the cropped pair.

    Parameters
    ----------
    ref_audio   : full reference (isolated vocals), mono float32
    user_audio  : user's recording (isolated vocals), mono float32
    sr          : sample rate
    trim_user   : if True, remove leading/trailing silence from user audio
    margin_sec  : extra seconds to keep on each side of the detected region
    coarse_hop  : hop length for the coarse chroma search (larger = faster)

    Returns
    -------
    alignment         : AlignmentResult with ref_crop_start_sec / ref_crop_end_sec set
    user_trimmed      : user audio after silence trim
    ref_cropped       : reference cropped to the matched window
    """
    from fastdtw import fastdtw
    from scipy.spatial.distance import cosine as cosine_dist

    # Step 1 — trim user silence
    if trim_user:
        user_trimmed, _, _ = trim_silence(user_audio, sr)
    else:
        user_trimmed = user_audio

    # Step 2 — find best matching offset in reference
    start_sec, end_sec, _sim = find_subsequence_offset(
        ref_audio, user_trimmed, sr, coarse_hop
    )

    # Step 3 — crop reference with margin
    start_sample = max(0, int((start_sec - margin_sec) * sr))
    end_sample   = min(len(ref_audio), int((end_sec + margin_sec) * sr))
    ref_cropped  = ref_audio[start_sample:end_sample]

    actual_start_sec = start_sample / sr
    actual_end_sec   = end_sample   / sr

    # Fallback: if cropped ref is shorter than user (shouldn't happen but safety)
    if len(ref_cropped) < int(sr * 1.0):
        ref_cropped      = ref_audio
        actual_start_sec = 0.0
        actual_end_sec   = len(ref_audio) / sr

    # Step 4 — DTW on the cropped pair
    ref_chroma  = _extract_chroma(ref_cropped,  sr)
    user_chroma = _extract_chroma(user_trimmed, sr)

    distance, path = fastdtw(
        ref_chroma.T, user_chroma.T, radius=DTW_RADIUS, dist=cosine_dist
    )
    path        = np.array(path, dtype=np.int32)
    ref_frames  = path[:, 0]
    user_frames = path[:, 1]

    ref_times    = _frames_to_time(ref_frames,  sr)
    user_times   = _frames_to_time(user_frames, sr)
    time_offsets = (user_times - ref_times) * 1000.0

    alignment = AlignmentResult(
        warping_path       = path,
        ref_times          = ref_times,
        user_times         = user_times,
        time_offsets       = time_offsets.astype(np.float32),
        distance           = float(distance),
        ref_crop_start_sec = actual_start_sec,
        ref_crop_end_sec   = actual_end_sec,
    )
    return alignment, user_trimmed, ref_cropped


# ── Legacy wrapper (kept for backward compatibility) ──────────────────────────

def align(
    ref_audio : np.ndarray,
    user_audio: np.ndarray,
    sr        : int = SAMPLE_RATE,
) -> AlignmentResult:
    """Legacy: align without subsequence detection. Prefer align_subsequence()."""
    alignment, _, _ = align_subsequence(
        ref_audio, user_audio, sr,
        trim_user=True, margin_sec=0.0,
    )
    return alignment


# ── Resampling helpers using the warping path ─────────────────────────────────

def resample_to_ref(
    user_array: np.ndarray,
    user_times: np.ndarray,
    ref_times: np.ndarray,
    alignment: AlignmentResult,
) -> np.ndarray:
    """
    Resample *user_array* (indexed by user time) onto the reference time grid
    using the DTW warping path.

    Both input arrays must have the same length as the original pitch / feature
    arrays from which *user_times* / *ref_times* were derived.

    Returns an array with the same length as ref_times
    (i.e., aligned to the reference frame grid).
    """
    # Build lookup: for each ref_time point find the nearest warping-path ref_time
    # then return the corresponding user value

    # Use linear interpolation on the warping path mapping
    # ref_frame_in_path → user_frame_in_path
    path_ref_frames  = alignment.warping_path[:, 0]
    path_user_frames = alignment.warping_path[:, 1]

    # Map ref_times (query) to user_frame indices via the warping path
    # 1. Convert ref_times to frame indices
    hop_t = float(ref_times[1] - ref_times[0]) if len(ref_times) > 1 else 1.0
    ref_frame_indices = np.round(ref_times / hop_t).astype(int)

    # 2.  For each ref frame, interpolate the corresponding user frame
    user_frame_for_ref = np.interp(
        ref_frame_indices,
        path_ref_frames,
        path_user_frames,
    ).astype(int)
    user_frame_for_ref = np.clip(user_frame_for_ref, 0, len(user_array) - 1)

    # 3. Map user frames → user_times → user_array values
    hop_t_u = float(user_times[1] - user_times[0]) if len(user_times) > 1 else 1.0
    user_frame_indices = np.round(user_times / hop_t_u).astype(int)
    user_frame_indices = np.clip(user_frame_indices, 0, len(user_array) - 1)

    # Build a lookup user_frame → user_array value
    # (user_array is already indexed by frame)
    aligned = user_array[user_frame_for_ref]
    return aligned.astype(np.float32)
