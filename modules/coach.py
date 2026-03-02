"""
modules/coach.py — Personalised teaching engine.

Analyses the OverallScore + raw pitch/rhythm data to produce:
  - Actionable coaching tips (plain English, prioritised by severity)
  - Worst moment timestamps with descriptions
  - Hz → musical note name conversion
  - Pitch drift detection (gradually going flat / sharp)
  - Practice exercise recommendations
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from modules.pitch_extractor  import PitchData
from modules.rhythm_analyzer  import RhythmData, compute_onset_offsets
from modules.vibrato_detector import VibratoResult
from modules.comparator       import OverallScore, SegmentScore


# ── Note-name helpers ─────────────────────────────────────────────────────────

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def hz_to_note_name(freq_hz: float) -> str:
    """Convert a frequency in Hz to the nearest MIDI note name (e.g. 'A4', 'C#3')."""
    if freq_hz <= 0:
        return "—"
    midi = 69 + 12 * np.log2(freq_hz / 440.0)
    midi_int = int(round(midi))
    note = NOTE_NAMES[midi_int % 12]
    octave = (midi_int // 12) - 1
    return f"{note}{octave}"


def hz_to_midi(freq_hz: float) -> float:
    """Continuous MIDI note number for a frequency (unrounded)."""
    if freq_hz <= 0:
        return 0.0
    return 69.0 + 12.0 * np.log2(freq_hz / 440.0)


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def note_grid_hz(f_min: float, f_max: float) -> List[Tuple[float, str]]:
    """
    Return (hz, name) pairs for every semitone grid line between f_min and f_max.
    Useful for drawing note grid lines on pitch plots.
    """
    result = []
    midi_lo = int(np.floor(hz_to_midi(f_min)))
    midi_hi = int(np.ceil( hz_to_midi(f_max)))
    for m in range(midi_lo, midi_hi + 1):
        f = midi_to_hz(float(m))
        if f_min <= f <= f_max:
            name = NOTE_NAMES[m % 12]
            octave = (m // 12) - 1
            result.append((f, f"{name}{octave}"))
    return result


# ── Pitch drift detection ─────────────────────────────────────────────────────

def detect_pitch_drift(
    ref_pitch : PitchData,
    error_cents: np.ndarray,
) -> Tuple[float, str]:
    """
    Fit a linear trend to the signed pitch error over time.
    Returns (slope_cents_per_sec, description).
    Positive slope = voice drifts sharp over time.
    Negative slope = voice drifts flat over time.
    """
    times = ref_pitch.times
    mask  = ref_pitch.voiced_mask & (error_cents > 0)
    if mask.sum() < 10:
        return 0.0, "Insufficient voiced frames to detect drift."

    t = times[mask].astype(np.float64)
    e = error_cents[mask].astype(np.float64)

    # Least-squares fit
    if len(t) < 2 or t.std() == 0:
        return 0.0, "Not enough variation to detect drift."

    coeffs = np.polyfit(t, e, 1)
    slope  = float(coeffs[0])   # cents per second

    if abs(slope) < 0.5:
        desc = "Pitch is stable over time — no drift detected."
    elif slope > 0:
        desc = f"⚠️ Voice drifts SHARP by {abs(slope):.1f} cents/s — you tend to go overly high as the song progresses."
    else:
        desc = f"⚠️ Voice drifts FLAT by {abs(slope):.1f} cents/s — your pitch drops as you sing longer phrases."

    return slope, desc


# ── Worst moments ─────────────────────────────────────────────────────────────

@dataclass
class BadMoment:
    time_s      : float
    duration_s  : float
    error_cents : float
    ref_note    : str
    user_note   : str
    description : str   # plain English coaching note


def find_worst_moments(
    ref_pitch  : PitchData,
    user_pitch : PitchData,
    error_cents: np.ndarray,
    alignment_offsets_ms: np.ndarray,   # per-path timing offsets
    n: int = 6,
) -> List[BadMoment]:
    """
    Find the N worst pitch error moments and describe what to fix.
    Uses a sliding window to avoid reporting overlapping events.
    """
    moments: List[BadMoment] = []
    times   = ref_pitch.times
    mask    = ref_pitch.voiced_mask

    # Smooth errors with a 300 ms window to cluster nearby bad frames
    from scipy.signal import medfilt
    smoothed = medfilt(error_cents, kernel_size=max(3, int(0.3 / (times[1] - times[0])) | 1))

    min_gap_frames = int(1.0 / (times[1] - times[0]))   # 1 s gap between events
    used = np.zeros(len(times), dtype=bool)

    # Sort frames by error
    ranked = np.argsort(-smoothed)

    for idx in ranked:
        if len(moments) >= n:
            break
        if not mask[idx]:
            continue
        if used[max(0, idx - min_gap_frames): idx + min_gap_frames].any():
            continue
        if smoothed[idx] < 25:   # below threshold — not worth flagging
            break

        t    = float(times[idx])
        err  = float(error_cents[idx])

        # Find the ref and user frequencies at this moment
        ref_f  = float(ref_pitch.frequencies[idx])
        # Map to user frame
        user_idx = min(idx, len(user_pitch.frequencies) - 1)
        user_f = float(user_pitch.frequencies[user_idx])

        ref_note  = hz_to_note_name(ref_f)
        user_note = hz_to_note_name(user_f)

        # Determine direction
        ref_midi  = hz_to_midi(ref_f)  if ref_f  > 0 else 0
        user_midi = hz_to_midi(user_f) if user_f > 0 else 0
        if user_f == 0:
            direction = "missing / silent"
        elif user_midi < ref_midi - 10:
            direction = f"too LOW by {err:.0f} cents — aim for {ref_note}"
        elif user_midi > ref_midi + 10:
            direction = f"too HIGH by {err:.0f} cents — aim for {ref_note}"
        elif user_midi < ref_midi:
            direction = f"slightly FLAT ({err:.0f} ¢) — push pitch up a little"
        else:
            direction = f"slightly SHARP ({err:.0f} ¢) — relax and ease pitch down"

        moments.append(BadMoment(
            time_s      = round(t, 2),
            duration_s  = 0.3,
            error_cents = round(err, 1),
            ref_note    = ref_note,
            user_note   = user_note,
            description = f"At {t:.1f}s you sang {user_note} but the note is {ref_note} — {direction}",
        ))

        used[max(0, idx - min_gap_frames): idx + min_gap_frames] = True

    moments.sort(key=lambda m: m.time_s)
    return moments


# ── Coaching tips ─────────────────────────────────────────────────────────────

@dataclass
class CoachingReport:
    overall_grade    : str                # "Excellent" / "Good" / "Needs Practice" / "Beginner"
    summary          : str                # one-sentence summary
    priorities       : List[str]          # top 3 things to work on
    tips             : dict               # keyed by dimension: list[str]
    worst_moments    : List[BadMoment]
    exercises        : List[str]          # specific practice exercises
    drift_desc       : str
    drift_slope      : float
    note_accuracy    : dict               # note_name → accuracy%
    median_offset_cents: float            # negative=flat, positive=sharp


def generate_report(
    overall    : OverallScore,
    ref_pitch  : PitchData,
    user_pitch : PitchData,
    error_cents: np.ndarray,
    ref_rhythm : RhythmData,
    user_rhythm: RhythmData,
    ref_vib    : VibratoResult,
    user_vib   : VibratoResult,
    alignment_offsets_ms: np.ndarray,
) -> CoachingReport:
    """Generate a complete coaching report from all analysis outputs."""

    # ── Grade ──────────────────────────────────────────────────────────────
    w = overall.weighted
    if w >= 85:   grade = "Excellent 🌟"
    elif w >= 70: grade = "Good 👍"
    elif w >= 50: grade = "Needs Practice 📚"
    else:         grade = "Beginner — Keep Going! 💪"

    # ── Median pitch offset (flat/sharp bias) ─────────────────────────────
    voiced_mask = ref_pitch.voiced_mask
    n_ref  = len(ref_pitch.cents)
    n_user = len(user_pitch.cents)
    user_cents_aligned = np.interp(
        np.arange(n_ref),
        np.arange(n_user),
        user_pitch.cents,
    )
    signed_diff = (user_cents_aligned - ref_pitch.cents)
    voiced_diff = signed_diff[voiced_mask]
    median_offset = float(np.median(voiced_diff)) if len(voiced_diff) > 0 else 0.0

    # ── Drift ──────────────────────────────────────────────────────────────
    drift_slope, drift_desc = detect_pitch_drift(ref_pitch, error_cents)

    # ── Worst moments ──────────────────────────────────────────────────────
    worst = find_worst_moments(ref_pitch, user_pitch, error_cents,
                                alignment_offsets_ms, n=6)

    # ── Note-level accuracy ────────────────────────────────────────────────
    note_accuracy = _compute_note_accuracy(ref_pitch, error_cents)

    # ── Dimension-level tips ───────────────────────────────────────────────
    tips: dict = {}

    # Pitch tips
    p = overall.pitch
    pitch_tips = []
    if p < 50:
        pitch_tips.append("Your pitch needs significant work. Start by matching single sustained notes on a keyboard/piano before attempting full phrases.")
        pitch_tips.append("Record yourself humming a musical scale and compare to a reference — this builds ear-voice coordination.")
    elif p < 70:
        pitch_tips.append("Your pitch is on track but there are consistent missed notes. Slow the song down by 50% and practice each phrase in isolation.")
        pitch_tips.append("Focus on the phrases flagged in 'Worst Moments' — those are your highest-priority targets.")
    else:
        pitch_tips.append("Pitch accuracy is solid! Now focus on consistency — eliminate the remaining flat/sharp moments in longer phrases.")

    if median_offset < -20:
        pitch_tips.append(f"You are consistently FLAT by {abs(median_offset):.0f} cents overall. Try 'thinking up' slightly when approaching target notes, and check your breath support.")
    elif median_offset > 20:
        pitch_tips.append(f"You are consistently SHARP by {median_offset:.0f} cents overall. Relax your throat and jaw, and avoid over-pushing air.")

    if abs(drift_slope) > 1.0:
        pitch_tips.append(drift_desc)
    tips["pitch"] = pitch_tips

    # Rhythm tips
    r = overall.rhythm
    rhythm_tips = []
    if r < 50:
        rhythm_tips.append("Rhythm needs major work. Clap along to the song's beat before singing — internalise the pulse first.")
        rhythm_tips.append("Use a metronome at 70% tempo and tap your foot on every beat while singing.")
    elif r < 75:
        rhythm_tips.append("Your overall timing is good but you rush/drag in some phrases. Mark the lyrics where beats fall and practice those bars separately.")
    else:
        rhythm_tips.append("Timing is strong! Work on micro-timing — the subtle 'feel' of landing slightly before or on a beat for expressive styles.")

    bpm_diff = abs(ref_rhythm.tempo_bpm - user_rhythm.tempo_bpm)
    if bpm_diff > 5:
        rhythm_tips.append(f"Your average tempo ({user_rhythm.tempo_bpm:.0f} BPM) differs from the reference ({ref_rhythm.tempo_bpm:.0f} BPM) by {bpm_diff:.0f} BPM — practice with a click track.")
    tips["rhythm"] = rhythm_tips

    # Melody tips
    m = overall.melody
    melody_tips = []
    if m < 50:
        melody_tips.append("Melody contour needs work — your pitch curve shape doesn't follow the song's rises and falls. Listen actively to the melody 5× before singing.")
        melody_tips.append("Sing along silently (mouth the words) tracking only the high/low shape of the melody first.")
    elif m < 75:
        melody_tips.append("Melody shape is mostly correct but some phrases lose the contour. Pay attention to where phrases go UP and DOWN, not just the specific notes.")
    else:
        melody_tips.append("Excellent melodic shape! The contour closely matches the reference.")
    tips["melody"] = melody_tips

    # Vibrato tips
    v = overall.vibrato
    vib_tips = []
    if ref_vib.events and v < 50:
        vib_tips.append("The reference has vibrato in several spots but yours is missing. Vibrato is produced by small diaphragm pulses — try pulsing 'ha-ha-ha' rapidly on a held note.")
        vib_tips.append("Don't force vibrato — it will develop naturally with proper breath support. Focus on breath first.")
    elif not ref_vib.events and user_vib.events:
        vib_tips.append("You're adding vibrato where the reference sings straight. For this song, practise holding long notes completely straight with no wavering.")
    elif v >= 80:
        vib_tips.append("Vibrato is well-matched! Aim to keep rate (5–7 Hz) and extent (50–100 cents) consistent.")
    tips["vibrato"] = vib_tips

    # Lyrics tips
    l = overall.lyrics
    lyrics_tips = []
    if l < 60:
        lyrics_tips.append("Many lyrics are unclear or missing. Print the lyrics and lip-sync to the song 3× before singing.")
        lyrics_tips.append("Focus on consonant clarity — strong consonants (T, K, P, B) define words and help with articulation.")
    elif l < 80:
        lyrics_tips.append("Most words are correct but a few are swallowed or mispronounced. Review the highlighted words in the Lyrics tab and practise those phrases in isolation.")
    else:
        lyrics_tips.append("Lyrics are clear and accurate!")
    tips["lyrics"] = lyrics_tips

    # ── Exercise recommendations ────────────────────────────────────────────
    exercises = _recommend_exercises(overall, ref_vib, median_offset, bpm_diff=bpm_diff)

    # ── Priority list ───────────────────────────────────────────────────────
    dimension_scores = {
        "Pitch"  : overall.pitch,
        "Rhythm" : overall.rhythm,
        "Melody" : overall.melody,
        "Vibrato": overall.vibrato,
        "Lyrics" : overall.lyrics,
    }
    sorted_dims = sorted(dimension_scores.items(), key=lambda x: x[1])
    priorities = []
    for dim, score in sorted_dims[:3]:
        emoji = {"Pitch": "🎵", "Rhythm": "🥁", "Melody": "🎼", "Vibrato": "🎶", "Lyrics": "📝"}[dim]
        if score < 50:
            level = "needs significant work"
        elif score < 70:
            level = "needs improvement"
        else:
            level = "is almost there"
        priorities.append(f"{emoji} **{dim}** ({score:.0f}/100) — {level}")

    # ── Summary ─────────────────────────────────────────────────────────────
    best_dim = max(dimension_scores, key=dimension_scores.get)
    worst_dim = min(dimension_scores, key=dimension_scores.get)
    summary = (
        f"Your strongest dimension is **{best_dim}** ({dimension_scores[best_dim]:.0f}/100). "
        f"Your biggest opportunity is **{worst_dim}** ({dimension_scores[worst_dim]:.0f}/100). "
        f"Overall: **{overall.weighted:.0f}/100** — {grade}"
    )

    return CoachingReport(
        overall_grade      = grade,
        summary            = summary,
        priorities         = priorities,
        tips               = tips,
        worst_moments      = worst,
        exercises          = exercises,
        drift_desc         = drift_desc,
        drift_slope        = drift_slope,
        note_accuracy      = note_accuracy,
        median_offset_cents= round(median_offset, 1),
    )


def _compute_note_accuracy(ref_pitch: PitchData, error_cents: np.ndarray) -> dict:
    """
    Group frames by the reference note they belong to.
    Return {note_name: accuracy_percent} for each note that appears.
    """
    note_errors: dict = {}
    for i, (f, mask, err) in enumerate(
        zip(ref_pitch.frequencies, ref_pitch.voiced_mask, error_cents)
    ):
        if not mask or f <= 0:
            continue
        note = hz_to_note_name(f)
        # Strip octave for chromatic grouping
        note_class = note.rstrip("0123456789-")
        if note_class not in note_errors:
            note_errors[note_class] = []
        note_errors[note_class].append(float(err))

    accuracy = {}
    for note, errors in note_errors.items():
        mae = float(np.mean(errors))
        # Map MAE → accuracy (50 cents = 0%, 0 cents = 100%)
        acc = float(np.clip(100.0 - mae * 2.0, 0.0, 100.0))
        accuracy[note] = round(acc, 1)
    return dict(sorted(accuracy.items(), key=lambda x: NOTE_NAMES.index(x[0]) if x[0] in NOTE_NAMES else 99))


def _recommend_exercises(
    overall    : OverallScore,
    ref_vib    : VibratoResult,
    median_offset: float,
    bpm_diff   : float,
) -> List[str]:
    exercises = []

    # Pitch-targeted exercises
    if overall.pitch < 70:
        exercises.append(
            "**Siren Exercise** — Slide your voice from your lowest note to highest and back, "
            "like a siren. Do this 5× daily to improve pitch range and control."
        )
        exercises.append(
            "**Scale Matching** — Play a C major scale on a piano/app and sing each note "
            "immediately after hearing it. Hold each note 3 seconds. Record yourself and compare."
        )
    if abs(median_offset) > 20:
        bias = "flat" if median_offset < 0 else "sharp"
        exercises.append(
            f"**Pitch Bias Correction** — You sing consistently {bias}. "
            "Before each practice session, hum a comfortable note and find it on a tuner app — "
            "adjust your starting pitch until the tuner reads 0 cents deviation, then begin."
        )

    # Rhythm exercises
    if overall.rhythm < 70:
        exercises.append(
            "**Metronome Drill** — Set a metronome to the song's BPM. Speak (don't sing) the lyrics "
            "in rhythm first. Once perfect, add the melody."
        )
        if bpm_diff > 5:
            exercises.append(
                "**Tempo Anchoring** — Record yourself clapping the beat for 30 seconds — "
                "verify it matches the reference BPM with a tap-tempo app before singing."
            )

    # Melody exercises
    if overall.melody < 65:
        exercises.append(
            "**Contour Tracing** — Listen to the song with your eyes closed. Draw the melody's "
            "shape in the air with your hand (up = higher, down = lower). Sing it back following "
            "your hand motion."
        )

    # Vibrato exercises
    if ref_vib.events and overall.vibrato < 60:
        exercises.append(
            "**Diaphragm Pulse** — On a held 'Ah' note, pulse your diaphragm 6× per second "
            "to create vibrato. Start at 4 Hz and work up to 6–7 Hz. Use your hand on your belly "
            "to feel the pulsing."
        )

    # Lyrics exercises
    if overall.lyrics < 70:
        exercises.append(
            "**Lyric Memorisation** — Write out the lyrics by hand, then cover them and recall "
            "from memory. Repeat until you can recite them without music."
        )

    if not exercises:
        exercises.append(
            "**Maintenance Practice** — Your performance is strong! Practise 20 minutes daily "
            "focusing on musical expression, dynamics (loud/soft), and emotional delivery."
        )
    return exercises
