"""
modules/vibrato_detector.py — Detect vibrato in a pitch (F0) time series.

Vibrato is detected by:
  1. Lightly smoothing the F0 curve (median filter) to remove micro-jitter.
  2. Bandpass-filtering the F0 curve in the 4-9 Hz range (human vibrato rate).
  3. Finding sustained oscillations with sufficient amplitude (≥ config.VIBRATO_EXTENT_MIN cents).
  4. Reporting vibrato events: start_time, end_time, rate_hz, extent_cents.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from scipy import signal as sig

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    VIBRATO_EXTENT_MIN, VIBRATO_MIN_DUR,
    VIBRATO_RATE_MAX, VIBRATO_RATE_MIN,
)
from modules.pitch_extractor import PitchData


# ── Data container ────────────────────────────────────────────────────────────

@dataclass
class VibratoEvent:
    start_time  : float   # seconds
    end_time    : float   # seconds
    rate_hz     : float   # oscillation rate
    extent_cents: float   # peak-to-peak amplitude in cents


@dataclass
class VibratoResult:
    events         : List[VibratoEvent]
    filtered_f0    : np.ndarray   # bandpass-filtered F0 curve (for plotting)
    times          : np.ndarray   # time axis matching filtered_f0
    has_vibrato    : bool         # True if at least one event found

    @property
    def mean_rate(self) -> float:
        if not self.events:
            return 0.0
        return float(np.mean([e.rate_hz for e in self.events]))

    @property
    def mean_extent(self) -> float:
        if not self.events:
            return 0.0
        return float(np.mean([e.extent_cents for e in self.events]))


# ── Core detector ─────────────────────────────────────────────────────────────

def detect_vibrato(pitch: PitchData) -> VibratoResult:
    """
    Detect vibrato events in a PitchData object.

    Parameters
    ----------
    pitch : PitchData from pitch_extractor.extract_pitch()

    Returns
    -------
    VibratoResult with list of VibratoEvent items
    """
    times = pitch.times
    f0    = pitch.frequencies.copy()
    mask  = pitch.voiced_mask

    # --- Step 1: median filter to remove micro-jitter ---
    # Only operate on voiced frames; fill gaps with interpolation
    f0_clean = _interpolate_unvoiced(f0, mask)

    # Estimate frame rate for the F0 time series
    if len(times) < 2:
        return VibratoResult(events=[], filtered_f0=np.zeros_like(times),
                             times=times, has_vibrato=False)

    fps = 1.0 / float(np.median(np.diff(times)))

    # Median filter kernel: ~20 ms
    kernel = max(3, int(0.02 * fps) | 1)   # round to odd
    f0_smooth = sig.medfilt(f0_clean, kernel_size=kernel)

    # --- Step 2: bandpass filter 4–9 Hz ---
    nyq = fps / 2.0
    low = VIBRATO_RATE_MIN / nyq
    high = VIBRATO_RATE_MAX / nyq
    # Clamp to valid Butterworth range
    low  = max(low,  1e-3)
    high = min(high, 0.99)
    if low >= high:
        return VibratoResult(events=[], filtered_f0=np.zeros_like(times),
                             times=times, has_vibrato=False)

    sos = sig.butter(4, [low, high], btype="bandpass", output="sos")
    f0_band = sig.sosfiltfilt(sos, f0_smooth)

    # --- Step 3: detect vibrato regions ---
    events = _find_vibrato_events(times, f0_band, fps, mask)

    return VibratoResult(
        events=events,
        filtered_f0=f0_band.astype(np.float32),
        times=times,
        has_vibrato=len(events) > 0,
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _interpolate_unvoiced(f0: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Linear interpolation to fill silence gaps (prevents filter edge artifacts)."""
    out = f0.copy().astype(np.float64)
    if mask.sum() < 2:
        return out
    voiced_idx = np.where(mask)[0]
    # Fill leading silence with first voiced value
    out[:voiced_idx[0]] = out[voiced_idx[0]]
    # Fill trailing silence with last voiced value
    out[voiced_idx[-1]:] = out[voiced_idx[-1]]
    # Interpolate interior gaps
    for start, end in _gap_ranges(mask):
        if start == 0 or end >= len(out):
            continue
        v0 = out[start - 1]
        v1 = out[end]
        n  = end - start
        out[start:end] = np.linspace(v0, v1, n)
    return out


def _gap_ranges(mask: np.ndarray):
    """Yield (start, end) index pairs for False runs in mask."""
    in_gap = False
    start  = 0
    for i, v in enumerate(mask):
        if not v and not in_gap:
            in_gap = True
            start  = i
        elif v and in_gap:
            in_gap = False
            yield start, i
    if in_gap:
        yield start, len(mask)


def _find_vibrato_events(
    times: np.ndarray,
    f0_band: np.ndarray,
    fps: float,
    voiced_mask: np.ndarray,
) -> List[VibratoEvent]:
    """
    Detect contiguous regions where the bandpass-filtered F0 has:
      - sufficient amplitude (≥ VIBRATO_EXTENT_MIN cents p-p)
      - sufficient duration (≥ VIBRATO_MIN_DUR s)
    """
    events: List[VibratoEvent] = []

    # Convert filtered F0 to cents (relative to local RMS, not absolute)
    # Actually f0_band already represents deviation from the slow trend in Hz
    # Convert to approximate cents via: Δcents ≈ 1200 * Δf / (ln2 * f0)
    # Use a rough f0 =200 Hz for the conversion (typical singing range)
    approx_f0 = 200.0
    band_cents = f0_band * (1200.0 / (approx_f0 * np.log(2)))

    # Compute local peak-to-peak in a sliding window of ~0.5 s
    win = max(1, int(0.5 * fps))
    half = win // 2

    amplitude = np.zeros(len(band_cents))
    for i in range(len(band_cents)):
        sl = band_cents[max(0, i - half): min(len(band_cents), i + half)]
        amplitude[i] = sl.max() - sl.min()

    # Threshold: mark frames as "vibrato" if amplitude ≥ VIBRATO_EXTENT_MIN
    vibrato_frame = (amplitude >= VIBRATO_EXTENT_MIN) & voiced_mask

    # Find contiguous vibrato regions
    for start, end in _gap_ranges(~vibrato_frame):
        duration = float(times[end - 1] - times[start]) if end > start else 0.0
        if duration < VIBRATO_MIN_DUR:
            continue

        # Estimate rate using zero-crossing frequency of the bandpass signal
        segment = f0_band[start:end]
        zero_crossings = np.where(np.diff(np.sign(segment)))[0]
        if len(zero_crossings) >= 2:
            # Each pair of ZC = one half-cycle
            n_cycles = len(zero_crossings) / 2.0
            rate_hz = n_cycles / duration
        else:
            rate_hz = float(np.mean([VIBRATO_RATE_MIN, VIBRATO_RATE_MAX]))

        extent = float(np.max(amplitude[start:end]))

        # Only accept if rate is in the expected vibrato range
        if VIBRATO_RATE_MIN <= rate_hz <= VIBRATO_RATE_MAX:
            events.append(VibratoEvent(
                start_time   = float(times[start]),
                end_time     = float(times[end - 1]),
                rate_hz      = round(rate_hz, 2),
                extent_cents = round(extent, 1),
            ))

    return events
