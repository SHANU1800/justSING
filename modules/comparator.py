"""
modules/comparator.py — Scoring engine.

Takes the outputs of all analysis modules and produces per-segment and overall scores
for: Pitch, Rhythm, Melody, Vibrato, and Lyrics.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PITCH_TOLERANCE_CENTS, RHYTHM_TOLERANCE_MS, SAMPLE_RATE, SEGMENT_SEC,
)
from modules.aligner       import AlignmentResult
from modules.pitch_extractor import PitchData
from modules.rhythm_analyzer import RhythmData, compute_onset_offsets
from modules.vibrato_detector import VibratoResult
from modules.lyrics_recognizer import LyricsResult, compare_lyrics


# ── Score containers ──────────────────────────────────────────────────────────

@dataclass
class SegmentScore:
    start_sec  : float
    end_sec    : float
    pitch      : Optional[float] = None   # 0–100
    rhythm     : Optional[float] = None   # 0–100
    melody     : Optional[float] = None   # 0–100


@dataclass
class OverallScore:
    pitch    : float = 0.0
    rhythm   : float = 0.0
    melody   : float = 0.0
    vibrato  : float = 0.0
    lyrics   : float = 0.0
    weighted : float = 0.0

    # detailed artefacts for display
    pitch_mae_cents      : float = 0.0   # mean absolute error in cents
    rhythm_rms_ms        : float = 0.0   # RMS timing offset in ms
    melody_cosine_sim    : float = 0.0   # 0–1
    vibrato_events_ref   : int   = 0
    vibrato_events_user  : int   = 0
    lyrics_accuracy      : float = 0.0
    segments             : List[SegmentScore] = field(default_factory=list)
    lyrics_alignment     : list  = field(default_factory=list)

    # richer analysis fields added for coaching
    error_cents          : np.ndarray = field(default_factory=lambda: np.array([]))  # absolute per-frame
    signed_error_cents   : np.ndarray = field(default_factory=lambda: np.array([]))  # signed: neg=flat
    onset_offsets_ms     : np.ndarray = field(default_factory=lambda: np.array([]))  # signed timing (ms)
    median_offset_cents  : float = 0.0   # overall flat/sharp bias
    pitch_stability      : float = 0.0   # std-dev of pitch error on voiced frames
    pitch_drift_slope    : float = 0.0   # cents per second (pos=sharp drift)


# ── Score helpers ─────────────────────────────────────────────────────────────

def _score_from_mae(mae: float, tolerance: float) -> float:
    """Map a mean-absolute-error to [0, 100]. tolerance → score of 0."""
    return float(np.clip(100.0 - (mae / tolerance * 100.0), 0.0, 100.0))


def _score_from_rms(rms: float, tolerance: float) -> float:
    """Map RMS error to [0, 100]."""
    return float(np.clip(100.0 - (rms / tolerance * 100.0), 0.0, 100.0))


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [0, 1] — tolerant of magnitude differences."""
    from scipy.spatial.distance import cosine
    # mask zeros (unvoiced) from both
    mask = (a != 0) & (b != 0)
    if mask.sum() < 4:
        return 0.0
    dist = cosine(a[mask], b[mask])
    return float(np.clip(1.0 - dist, 0.0, 1.0))


# ── Pitch scoring ─────────────────────────────────────────────────────────────

def score_pitch(
    ref_pitch : PitchData,
    user_pitch: PitchData,
    alignment : AlignmentResult,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Returns (score_0_to_100, mae_cents, abs_error_cents, signed_error_cents)

    We align the user cents array to the reference time grid using the DTW path,
    then compute MAE only on frames that are voiced in both.
    signed_error_cents: negative = user is flat, positive = user is sharp.
    """
    path_ref  = alignment.warping_path[:, 0]
    path_user = alignment.warping_path[:, 1]

    n_ref  = len(ref_pitch.cents)
    n_user = len(user_pitch.cents)

    user_cents_aligned = np.interp(
        np.arange(n_ref),
        path_ref,
        user_pitch.cents[np.clip(path_user, 0, n_user - 1)],
    ).astype(np.float32)

    user_voiced_aligned = np.interp(
        np.arange(n_ref),
        path_ref,
        ref_pitch.voiced_mask[np.clip(path_user, 0, n_ref - 1)].astype(float),
    ) > 0.5
    both_voiced = ref_pitch.voiced_mask & user_voiced_aligned

    signed_error = (user_cents_aligned - ref_pitch.cents).astype(np.float32)
    abs_error    = np.abs(signed_error)
    abs_error[~both_voiced]    = 0.0
    signed_error[~both_voiced] = 0.0

    if both_voiced.sum() == 0:
        return 0.0, 0.0, abs_error, signed_error

    mae   = float(np.mean(abs_error[both_voiced]))
    score = _score_from_mae(mae, PITCH_TOLERANCE_CENTS)
    return round(score, 1), round(mae, 1), abs_error, signed_error


# ── Rhythm scoring ───────────────────────────────────────────────────────────

def score_rhythm(ref_rhythm: RhythmData, user_rhythm: RhythmData) -> tuple[float, float]:
    """Returns (score, rms_ms)."""
    offsets = compute_onset_offsets(
        ref_rhythm.timing_onsets,
        user_rhythm.timing_onsets,
        tolerance_s=0.2,
    )
    valid = offsets[~np.isnan(offsets)]
    if len(valid) == 0:
        return 50.0, 0.0    # no onsets detected → neutral score

    rms_ms   = float(np.sqrt(np.mean(valid ** 2)) * 1000.0)  # s → ms
    score    = _score_from_rms(rms_ms, RHYTHM_TOLERANCE_MS)
    return round(score, 1), round(rms_ms, 1)


# ── Melody scoring ────────────────────────────────────────────────────────────

def score_melody(
    ref_pitch : PitchData,
    user_pitch: PitchData,
    alignment : AlignmentResult,
) -> tuple[float, float]:
    """Returns (score, cosine_similarity_0_to_1)."""
    path_ref  = alignment.warping_path[:, 0]
    path_user = alignment.warping_path[:, 1]
    n_ref     = len(ref_pitch.cents)
    n_user    = len(user_pitch.cents)

    user_cents_aligned = np.interp(
        np.arange(n_ref),
        path_ref,
        user_pitch.cents[np.clip(path_user, 0, n_user - 1)],
    ).astype(np.float32)

    sim   = _cosine_similarity(ref_pitch.cents, user_cents_aligned)
    score = round(sim * 100.0, 1)
    return score, round(sim, 4)


# ── Vibrato scoring ───────────────────────────────────────────────────────────

def score_vibrato(ref_vib: VibratoResult, user_vib: VibratoResult) -> tuple[float, int, int]:
    """
    Returns (score, n_ref_events, n_user_events).
    Score = fraction of reference vibrato regions where user also has vibrato.
    """
    ref_events  = ref_vib.events
    user_events = user_vib.events

    if not ref_events:
        # No vibrato in reference — reward user for also having none, penalise otherwise
        score = 100.0 if not user_events else 70.0
        return score, 0, len(user_events)

    matched = 0
    for r_ev in ref_events:
        for u_ev in user_events:
            # Overlap check: is centre of ref event within user event?
            r_centre = (r_ev.start_time + r_ev.end_time) / 2.0
            if u_ev.start_time <= r_centre <= u_ev.end_time:
                matched += 1
                break

    score = round(matched / len(ref_events) * 100.0, 1)
    return score, len(ref_events), len(user_events)


# ── Lyrics scoring ────────────────────────────────────────────────────────────

def score_lyrics(ref_lyrics: LyricsResult, user_lyrics: LyricsResult) -> tuple[float, list]:
    """Returns (accuracy_0_to_100, alignment_list)."""
    result = compare_lyrics(ref_lyrics, user_lyrics)
    return result["accuracy"], result["alignment"]


# ── Per-segment breakdown ────────────────────────────────────────────────────

def compute_segments(
    ref_pitch : PitchData,
    user_pitch: PitchData,
    alignment : AlignmentResult,
) -> List[SegmentScore]:
    """
    Break the analysis into SEGMENT_SEC windows and score pitch + melody per segment.
    """
    total_dur = ref_pitch.duration
    segments  : List[SegmentScore] = []
    t = 0.0

    while t < total_dur:
        t_end = min(t + SEGMENT_SEC, total_dur)
        mask  = (ref_pitch.times >= t) & (ref_pitch.times < t_end)

        if mask.sum() < 4:
            t = t_end
            continue

        seg_ref = PitchData(
            times       = ref_pitch.times[mask],
            frequencies = ref_pitch.frequencies[mask],
            confidence  = ref_pitch.confidence[mask],
            cents       = ref_pitch.cents[mask],
            voiced_mask = ref_pitch.voiced_mask[mask],
        )

        # Find corresponding user frames via alignment
        path_ref  = alignment.warping_path[:, 0]
        path_user = alignment.warping_path[:, 1]
        n_ref     = len(ref_pitch.cents)
        n_user    = len(user_pitch.cents)

        seg_mask_global = np.where(mask)[0]
        user_frames = np.interp(
            seg_mask_global, path_ref, np.clip(path_user, 0, n_user - 1)
        ).astype(int)
        user_frames = np.clip(user_frames, 0, n_user - 1)

        seg_user = PitchData(
            times       = user_pitch.times[user_frames],
            frequencies = user_pitch.frequencies[user_frames],
            confidence  = user_pitch.confidence[user_frames],
            cents       = user_pitch.cents[user_frames],
            voiced_mask = user_pitch.voiced_mask[user_frames],
        )

        # Minimal alignment object for segment scoring (identity path)
        from modules.aligner import AlignmentResult as AR
        n = len(seg_mask_global)
        seg_align = AR(
            warping_path = np.column_stack([np.arange(n), np.arange(n)]),
            ref_times    = seg_ref.times,
            user_times   = seg_user.times,
            time_offsets = np.zeros(n, dtype=np.float32),
            distance     = 0.0,
        )

        p_score, _, _, _ = score_pitch(seg_ref, seg_user, seg_align)
        m_score, _       = score_melody(seg_ref, seg_user, seg_align)

        segments.append(SegmentScore(
            start_sec = round(t, 1),
            end_sec   = round(t_end, 1),
            pitch     = p_score,
            melody    = m_score,
        ))
        t = t_end

    return segments


# ── Master scoring function ───────────────────────────────────────────────────

WEIGHTS = {
    "pitch"  : 0.35,
    "rhythm" : 0.20,
    "melody" : 0.25,
    "vibrato": 0.10,
    "lyrics" : 0.10,
}


def compute_overall_score(
    ref_pitch  : PitchData,
    user_pitch : PitchData,
    ref_rhythm : RhythmData,
    user_rhythm: RhythmData,
    ref_vib    : VibratoResult,
    user_vib   : VibratoResult,
    ref_lyrics : Optional[LyricsResult],
    user_lyrics: Optional[LyricsResult],
    alignment  : AlignmentResult,
) -> OverallScore:
    """Compute all scores and return an OverallScore."""

    pitch_score, pitch_mae, abs_err, signed_err = score_pitch(ref_pitch, user_pitch, alignment)
    rhythm_score, rhythm_rms                    = score_rhythm(ref_rhythm, user_rhythm)
    melody_score, cosine_sim                    = score_melody(ref_pitch, user_pitch, alignment)
    vib_score, n_ref_vib, n_user_vib            = score_vibrato(ref_vib, user_vib)

    # Signed onset offsets for rhythm coaching
    onset_offsets = compute_onset_offsets(
        ref_rhythm.timing_onsets, user_rhythm.timing_onsets, tolerance_s=0.2
    ) * 1000.0   # s → ms

    lyrics_score = 0.0
    lyr_alignment: list = []
    if ref_lyrics and user_lyrics:
        lyrics_score, lyr_alignment = score_lyrics(ref_lyrics, user_lyrics)
    else:
        lyrics_score = pitch_score

    segments = compute_segments(ref_pitch, user_pitch, alignment)

    # Median pitch offset & stability
    voiced_mask   = ref_pitch.voiced_mask
    voiced_signed = signed_err[voiced_mask]
    median_offset = float(np.median(voiced_signed)) if len(voiced_signed) > 0 else 0.0
    stability     = float(np.std(abs_err[voiced_mask]))  if voiced_mask.sum() > 0 else 0.0

    # Drift slope (linear trend of absolute error over time)
    times = ref_pitch.times
    drift_slope = 0.0
    if voiced_mask.sum() > 10:
        t_v = times[voiced_mask].astype(np.float64)
        e_v = abs_err[voiced_mask].astype(np.float64)
        if t_v.std() > 0:
            coeffs = np.polyfit(t_v, e_v, 1)
            drift_slope = float(coeffs[0])

    weighted = (
        WEIGHTS["pitch"]   * pitch_score  +
        WEIGHTS["rhythm"]  * rhythm_score +
        WEIGHTS["melody"]  * melody_score +
        WEIGHTS["vibrato"] * vib_score    +
        WEIGHTS["lyrics"]  * lyrics_score
    )

    return OverallScore(
        pitch                = pitch_score,
        rhythm               = rhythm_score,
        melody               = melody_score,
        vibrato              = vib_score,
        lyrics               = lyrics_score,
        weighted             = round(weighted, 1),
        pitch_mae_cents      = pitch_mae,
        rhythm_rms_ms        = rhythm_rms,
        melody_cosine_sim    = cosine_sim,
        vibrato_events_ref   = n_ref_vib,
        vibrato_events_user  = n_user_vib,
        lyrics_accuracy      = lyrics_score,
        segments             = segments,
        lyrics_alignment     = lyr_alignment,
        error_cents          = abs_err,
        signed_error_cents   = signed_err,
        onset_offsets_ms     = onset_offsets,
        median_offset_cents  = round(median_offset, 1),
        pitch_stability      = round(stability, 1),
        pitch_drift_slope    = round(drift_slope, 3),
    )
