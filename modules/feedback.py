"""
modules/feedback.py — Rich visualisations for Streamlit.  (v2)

All functions return matplotlib Figure objects → pass to st.pyplot().

New in v2:
  - Musical note grid lines on pitch Y-axis
  - Filled error ribbon (green→yellow→red) between ref and user pitch curves
  - Worst-moment arrow annotations on pitch plot
  - Signed timing-offset bar chart (positive = late, negative = early)
  - Pitch distribution histogram (flat/sharp bias)
  - Chromatic note accuracy bar chart
  - Spectrogram comparison panel
  - Vibrato oscillation waveform panel
  - Segment heatmap grid
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — required for Streamlit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import HOP_LENGTH, N_FFT, SAMPLE_RATE
from modules.pitch_extractor  import PitchData
from modules.rhythm_analyzer  import RhythmData
from modules.vibrato_detector import VibratoResult
from modules.comparator       import OverallScore


# ── Palette ───────────────────────────────────────────────────────────────────
COLOUR_REF   = "#5bc0f8"    # bright sky-blue  — reference
COLOUR_USER  = "#ffb347"    # warm orange      — user
COLOUR_OK    = "#50fa7b"    # green
COLOUR_WARN  = "#f1fa8c"    # yellow
COLOUR_ERR   = "#ff5555"    # red
COLOUR_BG    = "#13131f"
COLOUR_PANEL = "#1e1e2e"
COLOUR_GRID  = "#313244"
COLOUR_TEXT  = "#cdd6f4"
COLOUR_MUT   = "#6272a4"

plt.rcParams.update({
    "axes.facecolor"    : COLOUR_PANEL,
    "figure.facecolor"  : COLOUR_BG,
    "axes.labelcolor"   : COLOUR_TEXT,
    "xtick.color"       : COLOUR_TEXT,
    "ytick.color"       : COLOUR_TEXT,
    "text.color"        : COLOUR_TEXT,
    "grid.color"        : COLOUR_GRID,
    "axes.edgecolor"    : "#45475a",
    "axes.spines.right" : False,
    "axes.spines.top"   : False,
    "font.family"       : "DejaVu Sans",
    "font.size"         : 10,
    "legend.framealpha" : 0.25,
    "legend.edgecolor"  : "#45475a",
})

# ── Error → colour gradient ────────────────────────────────────────────────────
_ERR_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "err_ramp",
    [(0.0, COLOUR_OK), (0.35, COLOUR_WARN), (1.0, COLOUR_ERR)],
)

def _err_rgba(error_cents: float, max_cents: float = 80.0) -> tuple:
    t = float(np.clip(error_cents / max_cents, 0.0, 1.0))
    return _ERR_CMAP(t)

def _score_colour(s: float) -> str:
    if s >= 80: return COLOUR_OK
    if s >= 55: return COLOUR_WARN
    return COLOUR_ERR

def _note_grid(f_min: float, f_max: float) -> List[Tuple[float, str]]:
    """Semitone grid lines between f_min and f_max."""
    A4 = 440.0
    NOTE_NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
    result = []
    midi_lo = int(np.floor(69 + 12 * np.log2(max(f_min, 20) / A4)))
    midi_hi = int(np.ceil( 69 + 12 * np.log2(max(f_max, 20) / A4)))
    for m in range(midi_lo, midi_hi + 1):
        f = A4 * (2 ** ((m - 69) / 12))
        if f_min * 0.98 <= f <= f_max * 1.02:
            name   = NOTE_NAMES[m % 12]
            octave = (m // 12) - 1
            result.append((f, f"{name}{octave}"))
    return result

def _green_red_cmap():
    return mcolors.LinearSegmentedColormap.from_list(
        "gr", [(0, "#3a1010"), (0.55, "#3a2f10"), (0.75, "#1a3a1a"), (1.0, COLOUR_OK)]
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 1. PITCH COMPARISON — ribbon + note grid + annotations
# ═══════════════════════════════════════════════════════════════════════════════

def plot_pitch_comparison(
    ref_pitch   : PitchData,
    user_pitch  : PitchData,
    error_cents : np.ndarray,
    signed_cents: Optional[np.ndarray] = None,
    worst_times : Optional[List[float]] = None,
    title       : str = "Pitch Comparison",
) -> plt.Figure:
    """
    3-panel pitch comparison:
      Top    : F0 curves (Hz) with musical note grid lines + worst-moment markers
      Middle : Signed error ribbon  (negative = flat, positive = sharp)
      Bottom : Absolute error colour bar (green→yellow→red)
    """
    fig, axes = plt.subplots(
        3, 1, figsize=(14, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.5, 1]},
    )
    fig.subplots_adjust(hspace=0.08)
    ax_hz, ax_signed, ax_abs = axes

    t_ref  = ref_pitch.times
    t_user = user_pitch.times
    ref_hz  = np.where(ref_pitch.voiced_mask,  ref_pitch.frequencies,  np.nan)
    user_hz = np.where(user_pitch.voiced_mask, user_pitch.frequencies, np.nan)

    # ── Musical note grid lines ──────────────────────────────────────────
    voiced_f = ref_pitch.frequencies[ref_pitch.voiced_mask]
    if len(voiced_f) > 0:
        f_lo = max(float(np.nanpercentile(voiced_f, 5))  * 0.85, 50.0)
        f_hi = min(float(np.nanpercentile(voiced_f, 95)) * 1.15, 2000.0)
        for (fq, nm) in _note_grid(f_lo, f_hi):
            is_sharp = "#" in nm
            ax_hz.axhline(fq, color=COLOUR_GRID,
                          lw=0.7 if not is_sharp else 0.35,
                          ls="-" if not is_sharp else "--",
                          alpha=0.8, zorder=1)
            if not is_sharp:
                ax_hz.text(t_ref[-1] * 1.002, fq, nm,
                           va="center", ha="left", fontsize=7.5,
                           color=COLOUR_MUT, clip_on=False)
        ax_hz.set_ylim(f_lo * 0.9, f_hi * 1.1)

    # ── Pitch curves ─────────────────────────────────────────────────────
    ax_hz.plot(t_ref,  ref_hz,  color=COLOUR_REF,  lw=2.0, label="Reference",    alpha=0.90, zorder=4)
    ax_hz.plot(t_user, user_hz, color=COLOUR_USER, lw=2.0, label="Your singing", alpha=0.85, zorder=5)

    # Filled error ribbon between the two curves
    interp_user = np.interp(t_ref, t_user,
                            np.where(user_pitch.voiced_mask, user_pitch.frequencies, np.nan),
                            left=np.nan, right=np.nan)
    for i in range(len(t_ref) - 1):
        r0, r1 = ref_hz[i],       ref_hz[i+1]
        u0, u1 = interp_user[i],  interp_user[i+1]
        if any(np.isnan([r0, r1, u0, u1])):
            continue
        err_mid = float(error_cents[i]) if i < len(error_cents) else 0
        ax_hz.fill_between([t_ref[i], t_ref[i+1]], [r0, r1], [u0, u1],
                           color=_err_rgba(err_mid), alpha=0.35, linewidth=0, zorder=2)

    # Worst-moment vertical markers
    if worst_times:
        y_top = ax_hz.get_ylim()[1] if ax_hz.get_ylim()[1] > 0 else (f_hi if len(voiced_f) > 0 else 500)
        for wt in worst_times:
            ax_hz.axvline(wt, color=COLOUR_ERR, lw=1.2, ls=":", alpha=0.8, zorder=6)
            ax_hz.text(wt + 0.05, y_top * 0.96,
                       f"{wt:.1f}s", fontsize=7, color=COLOUR_ERR,
                       ha="left", va="top", rotation=90, clip_on=True)

    ax_hz.set_ylabel("Pitch (Hz)", fontsize=10)
    ax_hz.set_title(title, pad=10, fontsize=13, fontweight="bold")
    ax_hz.legend(loc="upper left", fontsize=9, ncol=2)
    ax_hz.grid(True, axis="x", alpha=0.3)

    # ── Signed error panel (flat/sharp) ──────────────────────────────────
    if signed_cents is not None and len(signed_cents) == len(t_ref):
        se = np.where(ref_pitch.voiced_mask, signed_cents, np.nan)
        ax_signed.fill_between(t_ref, 0, se, where=(~np.isnan(se)) & (se >= 0),
                               color=COLOUR_ERR, alpha=0.55, interpolate=True, label="Too SHARP ↑")
        ax_signed.fill_between(t_ref, 0, se, where=(~np.isnan(se)) & (se <  0),
                               color=COLOUR_REF, alpha=0.55, interpolate=True, label="Too FLAT ↓")
        ax_signed.axhline( 0,  color=COLOUR_TEXT, lw=0.7,  alpha=0.5)
        ax_signed.axhline( 25, color=COLOUR_OK,   lw=0.7, ls="--", alpha=0.5, label="±25¢ OK zone")
        ax_signed.axhline(-25, color=COLOUR_OK,   lw=0.7, ls="--", alpha=0.5)
        ax_signed.set_ylabel("Flat / Sharp (¢)", fontsize=9)
        ax_signed.legend(loc="upper right", fontsize=8, ncol=3)
        ax_signed.grid(True, axis="x", alpha=0.25)
        ax_signed.set_ylim(-130, 130)

    # ── Absolute error bar ────────────────────────────────────────────────
    ae       = np.where(ref_pitch.voiced_mask, error_cents, 0.0)
    bar_w    = float(t_ref[1] - t_ref[0]) if len(t_ref) > 1 else 0.01
    bar_cols = [_err_rgba(v) for v in ae]
    ax_abs.bar(t_ref, np.clip(ae, 0, 100), width=bar_w, color=bar_cols,
               align="edge", linewidth=0, zorder=3)
    ax_abs.axhline(25, color=COLOUR_OK,   lw=0.8, ls="--", alpha=0.6, label="25¢")
    ax_abs.axhline(50, color=COLOUR_WARN, lw=0.8, ls="--", alpha=0.6, label="50¢")
    ax_abs.set_ylabel("|Error| (¢)", fontsize=9)
    ax_abs.set_xlabel("Time (s)", fontsize=10)
    ax_abs.set_ylim(0, 105)
    ax_abs.legend(loc="upper right", fontsize=7, ncol=2)
    ax_abs.grid(True, axis="x", alpha=0.25)

    # Colourbar
    sm = cm.ScalarMappable(cmap=_ERR_CMAP, norm=mcolors.Normalize(0, 80))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.015, pad=0.01)
    cbar.set_label("Pitch error (¢)", fontsize=8, color=COLOUR_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=COLOUR_TEXT, fontsize=7)

    fig.tight_layout(rect=[0, 0, 0.97, 1])
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 2. RHYTHM — onset waveform + signed timing-offset bar chart
# ═══════════════════════════════════════════════════════════════════════════════

def plot_rhythm_comparison(
    ref_rhythm       : RhythmData,
    user_rhythm      : RhythmData,
    duration         : float,
    onset_offsets_ms : Optional[np.ndarray] = None,
    title            : str = "Rhythm & Timing",
) -> plt.Figure:
    """
    Two-panel rhythm plot:
      Top   : onset strength waveform + ref beats + user onset markers
      Bottom: per-onset timing offset bar chart (ms; negative=early, positive=late)
    """
    import librosa
    n_panels = 2 if (onset_offsets_ms is not None and len(onset_offsets_ms) > 0) else 1
    fig, axes = plt.subplots(
        n_panels, 1,
        figsize=(14, 4 if n_panels == 1 else 6.5),
        sharex=(n_panels == 2),
    )
    if n_panels == 1:
        axes = [axes]
    ax_wave = axes[0]

    times_env = librosa.frames_to_time(
        np.arange(len(ref_rhythm.onset_strength)), sr=SAMPLE_RATE
    )
    env_norm = ref_rhythm.onset_strength / (ref_rhythm.onset_strength.max() + 1e-9)
    ax_wave.fill_between(times_env, 0, env_norm, color=COLOUR_REF, alpha=0.18, zorder=1)
    ax_wave.plot(times_env, env_norm, color=COLOUR_REF, lw=0.8, alpha=0.45, label="Ref. onset strength")

    for bt in ref_rhythm.beat_times:
        ax_wave.axvline(bt, color=COLOUR_REF, lw=0.7, alpha=0.4, zorder=2)
    for ot in user_rhythm.timing_onsets:
        ax_wave.axvline(ot, color=COLOUR_USER, lw=0.9, alpha=0.65, zorder=3)

    ax_wave.scatter([], [], marker="|", color=COLOUR_USER, s=50, label="Your onsets")
    ax_wave.scatter([], [], marker="|", color=COLOUR_REF,  s=35, label="Ref beats", alpha=0.5)
    ax_wave.set_xlim(0, duration)
    ax_wave.set_ylim(0, 1.15)
    ax_wave.set_ylabel("Onset strength", fontsize=9)
    ax_wave.set_title(title, pad=9, fontsize=13, fontweight="bold")
    ax_wave.legend(loc="upper right", fontsize=9, ncol=3)
    ax_wave.grid(True, axis="x", alpha=0.3)

    if n_panels == 2 and onset_offsets_ms is not None:
        ax_off = axes[1]
        ref_onsets = ref_rhythm.timing_onsets
        valid_mask = ~np.isnan(onset_offsets_ms)
        n_min      = min(len(ref_onsets), len(onset_offsets_ms))
        valid_t    = ref_onsets[:n_min][valid_mask[:n_min]]
        valid_off  = onset_offsets_ms[:n_min][valid_mask[:n_min]]
        if len(valid_t) > 0:
            bar_w  = max(0.08, duration / max(len(valid_t) * 2, 1))
            colors = [COLOUR_ERR if abs(v) > 80 else (COLOUR_WARN if abs(v) > 40 else COLOUR_OK)
                      for v in valid_off]
            ax_off.bar(valid_t, valid_off, width=bar_w, color=colors, zorder=3, align="center")
            ax_off.axhline( 0,   color=COLOUR_TEXT, lw=0.8,  alpha=0.5)
            ax_off.axhline( 50,  color=COLOUR_OK,   lw=0.7, ls="--", alpha=0.5)
            ax_off.axhline(-50,  color=COLOUR_OK,   lw=0.7, ls="--", alpha=0.5)
            ax_off.axhline( 100, color=COLOUR_ERR,  lw=0.6, ls=":",  alpha=0.45)
            ax_off.axhline(-100, color=COLOUR_ERR,  lw=0.6, ls=":",  alpha=0.45)
            ax_off.set_ylabel("Offset (ms)\nneg=early  pos=late", fontsize=8)
            ax_off.set_xlabel("Time (s)", fontsize=10)
            ax_off.set_xlim(0, duration)
            ax_off.grid(True, axis="x", alpha=0.25)
            ax_off.legend(handles=[
                mpatches.Patch(color=COLOUR_OK,   label="≤50 ms ✓"),
                mpatches.Patch(color=COLOUR_WARN, label="50–100 ms"),
                mpatches.Patch(color=COLOUR_ERR,  label=">100 ms ✗"),
            ], loc="upper right", fontsize=8, ncol=3)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 3. VIBRATO — pitch curve + filtered oscillation panel
# ═══════════════════════════════════════════════════════════════════════════════

def plot_vibrato(
    ref_pitch  : PitchData,
    ref_vib    : VibratoResult,
    user_pitch : PitchData,
    user_vib   : VibratoResult,
    title      : str = "Vibrato Analysis",
) -> plt.Figure:
    """
    Two-panel vibrato analysis:
      Top   : pitch curves with shaded vibrato regions + rate/extent labels
      Bottom: bandpass-filtered F0 oscillation waveform (shows vibrato shape)
    """
    fig, (ax_hz, ax_osc) = plt.subplots(2, 1, figsize=(14, 6), sharex=True,
                                         gridspec_kw={"height_ratios": [2, 1]})
    fig.subplots_adjust(hspace=0.08)

    t_ref   = ref_pitch.times
    t_user  = user_pitch.times
    ref_hz  = np.where(ref_pitch.voiced_mask,  ref_pitch.frequencies,  np.nan)
    user_hz = np.where(user_pitch.voiced_mask, user_pitch.frequencies, np.nan)

    ax_hz.plot(t_ref,  ref_hz,  color=COLOUR_REF,  lw=2.0, label="Reference",    alpha=0.90, zorder=4)
    ax_hz.plot(t_user, user_hz, color=COLOUR_USER, lw=2.0, label="Your singing", alpha=0.85, zorder=5)

    # Ref vibrato shading with labels
    for ev in ref_vib.events:
        ax_hz.axvspan(ev.start_time, ev.end_time, color=COLOUR_OK, alpha=0.15, zorder=2)
        mid_t  = (ev.start_time + ev.end_time) / 2
        y_vals = ref_hz[np.searchsorted(t_ref, mid_t)]
        if not np.isnan(y_vals):
            ax_hz.annotate(
                f"Ref\n{ev.rate_hz:.1f}Hz\n{ev.extent_cents:.0f}¢",
                xy=(mid_t, y_vals), xytext=(mid_t, y_vals * 1.05),
                fontsize=7, color=COLOUR_OK, ha="center",
                arrowprops=dict(arrowstyle="-", color=COLOUR_OK, lw=0.5),
            )

    # User vibrato shading
    for ev in user_vib.events:
        ax_hz.axvspan(ev.start_time, ev.end_time, color=COLOUR_USER, alpha=0.12, zorder=3)
        mid_t = (ev.start_time + ev.end_time) / 2
        ax_hz.text(mid_t, ax_hz.get_ylim()[0] if ax_hz.get_ylim()[0] > 0 else 50,
                   f"You\n{ev.rate_hz:.1f}Hz",
                   ha="center", va="bottom", fontsize=7, color=COLOUR_USER)

    ax_hz.set_ylabel("Pitch (Hz)", fontsize=10)
    ax_hz.set_title(title, pad=9, fontsize=13, fontweight="bold")
    ax_hz.legend(loc="upper right", fontsize=9)
    ax_hz.grid(True, axis="x", alpha=0.3)

    # Oscillation waveform panels
    if len(ref_vib.filtered_f0) == len(t_ref):
        ax_osc.plot(t_ref,  ref_vib.filtered_f0,  color=COLOUR_REF,  lw=1.2, alpha=0.85, label="Ref oscillation")
    if len(user_vib.filtered_f0) == len(t_user):
        ax_osc.plot(t_user, user_vib.filtered_f0, color=COLOUR_USER, lw=1.2, alpha=0.80, label="Your oscillation")
    ax_osc.axhline(0, color=COLOUR_TEXT, lw=0.6, alpha=0.4)
    ax_osc.set_ylabel("Vibrato signal\n(Hz deviation)", fontsize=8)
    ax_osc.set_xlabel("Time (s)", fontsize=10)
    ax_osc.legend(loc="upper right", fontsize=8, ncol=2)
    ax_osc.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SCORE BARS (improved — target zones + value labels)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_score_bars(overall: OverallScore) -> plt.Figure:
    """
    Horizontal bar chart with background target zone and value labels.
    """
    labels = ["Lyrics", "Vibrato", "Melody", "Rhythm", "Pitch", "🌟 OVERALL"]
    scores = [
        overall.lyrics,
        overall.vibrato,
        overall.melody,
        overall.rhythm,
        overall.pitch,
        overall.weighted,
    ]
    bar_colors = [_score_colour(s) for s in scores[:-1]] + ["#bd93f9"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axvspan(70, 100, color="#1a2a1a", alpha=0.6, zorder=0)
    ax.axvspan(55,  70, color="#2a2a10", alpha=0.6, zorder=0)
    ax.axvspan(0,   55, color="#2a1010", alpha=0.4, zorder=0)

    bars = ax.barh(labels, scores, color=bar_colors, height=0.55, zorder=3)
    ax.set_xlim(0, 115)
    ax.axvline(70, color="#888", lw=1.0, ls="--", alpha=0.5, zorder=4)
    ax.text(71, -0.7, "Target ≥70", fontsize=7.5, color="#888", va="bottom")
    ax.set_xlabel("Score (out of 100)", fontsize=10)
    ax.set_title("Performance Scores", pad=9, fontsize=13, fontweight="bold")

    for bar, score in zip(bars, scores):
        ax.text(score + 1.5, bar.get_y() + bar.get_height() / 2,
                f"{score:.0f}",
                va="center", ha="left", fontsize=11, fontweight="bold",
                color=_score_colour(score) if score < 100 else "#bd93f9")
    ax.grid(False)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 5. SEGMENT HEATMAP  (imshow grid)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_segment_heatmap(overall: OverallScore) -> plt.Figure:
    """
    Heatmap grid: rows = Pitch / Melody, columns = time segments.
    """
    segs = overall.segments
    if not segs:
        fig, ax = plt.subplots(figsize=(4, 1))
        ax.text(0.5, 0.5, "No segment data", ha="center", va="center",
                transform=ax.transAxes, color=COLOUR_TEXT)
        ax.axis("off")
        return fig

    pitch_vals  = np.array([s.pitch  if s.pitch  is not None else 0.0 for s in segs])
    melody_vals = np.array([s.melody if s.melody is not None else 0.0 for s in segs])
    seg_labels  = [f"{s.start_sec:.0f}–{s.end_sec:.0f}s" for s in segs]
    data        = np.stack([pitch_vals, melody_vals], axis=1).T   # (2, N)
    norm        = mcolors.Normalize(vmin=0, vmax=100)

    fig, ax = plt.subplots(figsize=(max(6, len(segs) * 0.95 + 1.5), 2.8))
    im = ax.imshow(data, aspect="auto", cmap=_green_red_cmap(), norm=norm, origin="lower")
    ax.set_xticks(np.arange(len(segs)))
    ax.set_xticklabels(seg_labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Pitch", "Melody"], fontsize=11)
    ax.set_title("Segment-by-Segment Performance", pad=9, fontsize=12, fontweight="bold")

    for row, vals in enumerate([pitch_vals, melody_vals]):
        for col, val in enumerate(vals):
            ax.text(col, row, f"{val:.0f}",
                    ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white" if val < 60 else "#1e1e2e")

    cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.04, pad=0.02)
    cbar.set_label("Score", fontsize=8, color=COLOUR_TEXT)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=COLOUR_TEXT, fontsize=7)
    fig.tight_layout()
    return fig


# Keep old name as alias for backward compatibility
def plot_segment_table(overall: OverallScore) -> plt.Figure:
    return plot_segment_heatmap(overall)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. PITCH HISTOGRAM  (flat/sharp bias)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_pitch_histogram(
    signed_cents: np.ndarray,
    voiced_mask : np.ndarray,
    title       : str = "Pitch Error Distribution",
) -> plt.Figure:
    """
    Histogram of *signed* pitch error on voiced frames.
    Negative = flat, Positive = sharp.
    The median line shows your systematic flat/sharp bias.
    """
    fig, ax = plt.subplots(figsize=(7, 3.5))
    vals = signed_cents[voiced_mask]
    vals = vals[vals != 0]
    if len(vals) == 0:
        ax.text(0.5, 0.5, "No voiced frames", ha="center", va="center",
                transform=ax.transAxes, color=COLOUR_TEXT)
        fig.tight_layout()
        return fig

    bins = np.arange(-200, 201, 10)
    counts, edges, patches = ax.hist(vals, bins=bins, zorder=3, edgecolor="none")
    for patch, left in zip(patches, edges[:-1]):
        mid = left + 5
        if   mid < -50: patch.set_facecolor(COLOUR_REF)
        elif mid >  50: patch.set_facecolor(COLOUR_ERR)
        elif abs(mid) < 25: patch.set_facecolor(COLOUR_OK)
        else:           patch.set_facecolor(COLOUR_WARN)

    ax.axvline(0,    color=COLOUR_TEXT, lw=1.3, alpha=0.7, zorder=4)
    ax.axvline( 25,  color=COLOUR_OK,   lw=0.9, ls="--", alpha=0.5, zorder=4)
    ax.axvline(-25,  color=COLOUR_OK,   lw=0.9, ls="--", alpha=0.5, zorder=4)
    ax.axvline( 50,  color=COLOUR_ERR,  lw=0.7, ls=":",  alpha=0.5, zorder=4)
    ax.axvline(-50,  color=COLOUR_ERR,  lw=0.7, ls=":",  alpha=0.5, zorder=4)

    median = float(np.median(vals))
    ax.axvline(median, color=COLOUR_USER, lw=1.8, zorder=5,
               label=f"Median offset: {median:+.1f}¢  ({'flat ↓' if median < 0 else 'sharp ↑'})")

    ax.set_xlabel("Signed pitch error (¢)   <-- flat   |   sharp -->", fontsize=9)
    ax.set_ylabel("Frame count", fontsize=9)
    ax.set_title(title, pad=9, fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 7. NOTE ACCURACY CHART
# ═══════════════════════════════════════════════════════════════════════════════

def plot_note_accuracy(note_accuracy: dict) -> plt.Figure:
    """
    Bar chart of accuracy per chromatic note (C, C#, D … B).
    Shows which specific notes need the most practice.
    """
    if not note_accuracy:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No note data", ha="center", va="center",
                transform=ax.transAxes, color=COLOUR_TEXT)
        ax.axis("off")
        return fig

    notes  = list(note_accuracy.keys())
    scores = [note_accuracy[n] for n in notes]
    colors = [_score_colour(s) for s in scores]

    fig, ax = plt.subplots(figsize=(max(6, len(notes) * 0.75), 3.5))
    bars = ax.bar(notes, scores, color=colors, zorder=3, width=0.62)
    ax.set_ylim(0, 118)
    ax.axhline(70, color="#888", lw=0.9, ls="--", alpha=0.5)
    ax.text(len(notes) - 0.5, 71, "Target", fontsize=7.5, color="#888", ha="right")
    ax.set_xlabel("Pitch class", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("Accuracy by Musical Note", pad=9, fontsize=12, fontweight="bold")
    for bar, sc in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, sc + 1.5,
                f"{sc:.0f}", ha="center", va="bottom", fontsize=8.5,
                color=_score_colour(sc), fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 8. LYRICS DIFF
# ═══════════════════════════════════════════════════════════════════════════════

def build_lyrics_html(alignment: list) -> str:
    """
    HTML word-by-word diff for st.markdown().
    Green = correct  |  Red wavy underline = wrong / missing.
    Hover tooltip shows what you sang instead.
    """
    parts = []
    for ref_w, user_w, match in alignment:
        if match:
            parts.append(
                f'<span style="color:{COLOUR_OK};font-size:16px;margin:2px">'
                f'{ref_w}</span>'
            )
        else:
            tip = user_w if user_w not in ("", "[missing]", "[extra]") else f"[{ref_w}?]"
            parts.append(
                f'<span style="color:{COLOUR_ERR};font-size:16px;'
                f'text-decoration:underline wavy;margin:2px" '
                f'title="You sang: {tip}">'
                f'{ref_w}</span>'
            )
    return " ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# 9. WAVEFORM OVERVIEW  (with RMS envelope + beat markers)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_waveforms(
    ref_audio  : np.ndarray,
    user_audio : np.ndarray,
    sr         : int  = SAMPLE_RATE,
    ref_beats  : Optional[np.ndarray] = None,
    user_beats : Optional[np.ndarray] = None,
    title_ref  : str  = "Reference (Original)",
    title_user : str  = "Your Recording",
) -> plt.Figure:
    """
    Side-by-side waveforms with RMS envelope overlay and beat markers.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 3))

    def _draw(ax, audio, color, title, beats):
        t    = np.linspace(0, len(audio) / sr, num=len(audio))
        step = max(1, len(audio) // 4000)
        ax.fill_between(t[::step], audio[::step], 0, color=color, alpha=0.30, zorder=2)
        ax.plot(t[::step], audio[::step], color=color, lw=0.4, alpha=0.55, zorder=3)
        hop = 512
        rms = np.sqrt(np.convolve(audio ** 2, np.ones(hop) / hop, mode="same"))
        ax.plot(t[::step], rms[::step], color="white", lw=1.0, alpha=0.5, zorder=4, label="RMS")
        if beats is not None:
            for bt in beats:
                ax.axvline(bt, color=COLOUR_WARN, lw=0.6, alpha=0.45, zorder=5)
        ax.set_title(title, pad=6, fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Amplitude", fontsize=9)
        ax.grid(True, axis="x", alpha=0.25)
        ax.set_xlim(0, t[-1])

    _draw(ax1, ref_audio,  COLOUR_REF,  title_ref,  ref_beats)
    _draw(ax2, user_audio, COLOUR_USER, title_user, user_beats)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# 10. SPECTROGRAM COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def plot_spectrograms(
    ref_audio  : np.ndarray,
    user_audio : np.ndarray,
    sr         : int = SAMPLE_RATE,
) -> plt.Figure:
    """
    Side-by-side log-power spectrograms.
    Shows tonal quality, breathiness, and harmonic richness differences.
    """
    import librosa
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    def _spec(ax, audio, ttl):
        D   = librosa.amplitude_to_db(
            np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)), ref=np.max
        )
        img = librosa.display.specshow(
            D, sr=sr, hop_length=HOP_LENGTH,
            x_axis="time", y_axis="log", ax=ax, cmap="magma",
        )
        ax.set_title(ttl, pad=6, fontsize=11, fontweight="bold")
        ax.set_ylim(50, 3000)
        return img

    _spec(ax1, ref_audio,  "Reference — Spectrogram")
    img2 = _spec(ax2, user_audio, "Your Singing — Spectrogram")
    fig.colorbar(img2, ax=[ax1, ax2], format="%+2.0f dB",
                 orientation="vertical", fraction=0.015, pad=0.01)
    fig.tight_layout()
    return fig
