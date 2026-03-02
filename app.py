"""
app.py — Singer Shanu: Vocal Coach powered by Deep Learning
============================================================
Streamlit entry point.  Run with:
    streamlit run app.py

Tabs
----
  Analysis  — side-by-side audio + waveforms + overall score gauge
  Pitch     — F0 comparison curves + per-frame error heatmap
  Rhythm    — onset timeline
  Vibrato   — vibrato region annotations
  Lyrics    — word-level diff with accuracy score
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

# ── Project root on path ─────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import APP_TITLE, MAX_UPLOAD_MB, SAMPLE_RATE, OUTPUTS_DIR
from modules.audio_input       import (load_uploaded_file, numpy_to_wav_bytes,
                                        render_mic_recorder, save_numpy_to_wav)
from modules.vocal_isolator    import isolate_vocals, load_vocals
from modules.pitch_extractor   import extract_pitch
from modules.rhythm_analyzer   import analyze_rhythm
from modules.vibrato_detector  import detect_vibrato
from modules.lyrics_recognizer import transcribe
from modules.aligner           import align_subsequence
from modules.comparator        import compute_overall_score
from modules.coach             import generate_report
from modules.feedback          import (
    plot_pitch_comparison,
    plot_rhythm_comparison,
    plot_vibrato,
    plot_score_bars,
    plot_segment_heatmap,
    plot_waveforms,
    plot_spectrograms,
    plot_pitch_histogram,
    plot_note_accuracy,
    build_lyrics_html,
)


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS = """
<style>
    .main > div { padding-top: 1rem; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    .score-pill {
        display: inline-block; padding: 4px 14px; border-radius: 20px;
        font-size: 1.3rem; font-weight: bold; margin: 4px;
    }
    .good  { background: #1e3a2f; color: #4CAF50; border: 1px solid #4CAF50; }
    .ok    { background: #3a2f10; color: #FFC107; border: 1px solid #FFC107; }
    .bad   { background: #3a1a1a; color: #F44336; border: 1px solid #F44336; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


# ── Sidebar — settings ────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/1/1d/Musical_note_nicu_bucule_01.svg",
             width=60)
    st.title("⚙️ Settings")

    st.info("Pitch extraction uses **librosa pYIN** — fast and accurate, no GPU needed.", icon="🎵")
    use_whisper = st.toggle("Enable lyrics recognition (Whisper)", value=True,
                             help="Disable if you only want pitch/rhythm feedback.")
    whisper_model = st.selectbox(
        "Whisper model size",
        options=["turbo", "medium", "small", "base"],
        index=0,
        disabled=not use_whisper,
        help="'turbo' is the fastest. 'medium' is better for non-English songs.",
    )
    demucs_model = st.selectbox(
        "Vocal isolation model",
        options=["htdemucs", "htdemucs_ft"],
        index=0,
        help="'htdemucs_ft' is the fine-tuned version — better quality, slower.",
    )

    st.divider()
    st.caption("Singer Shanu v1.0 · March 2026")


# ── Header ────────────────────────────────────────────────────────────────────

st.title("🎤 Singer Shanu — Vocal Coach")
st.markdown(
    "Upload the **original song** and your **singing** (or record live), "
    "then click **Analyse** to get detailed feedback on pitch, rhythm, melody, vibrato, and lyrics."
)

# ── Input section ─────────────────────────────────────────────────────────────

col_ref, col_user = st.columns(2)

with col_ref:
    st.subheader("🎵 Original Song")
    ref_file = st.file_uploader(
        "Upload reference track (WAV / MP3)",
        type=["wav", "mp3", "flac", "m4a", "ogg"],
        key="ref_upload",
        help=f"Max {MAX_UPLOAD_MB} MB",
    )

with col_user:
    st.subheader("🎤 Your Singing")
    user_input_mode = st.radio(
        "How are you providing your singing?",
        options=["Upload a file", "Record live"],
        horizontal=True,
    )

    user_file   = None
    user_audio  = None

    if user_input_mode == "Upload a file":
        user_file = st.file_uploader(
            "Upload your vocal recording (WAV / MP3)",
            type=["wav", "mp3", "flac", "m4a", "ogg"],
            key="user_upload",
        )
    else:
        st.info("Click **START** below to activate your microphone, sing along, then click **STOP**.")
        mic_result = render_mic_recorder()
        if mic_result is not None:
            user_audio, _sr = mic_result
            st.success("✅ Recording captured! Ready to analyse.")
            st.audio(numpy_to_wav_bytes(user_audio, SAMPLE_RATE), format="audio/wav")
            st.session_state["mic_audio"] = user_audio
        elif "mic_audio" in st.session_state:
            user_audio = st.session_state["mic_audio"]

# ── Analyse button ────────────────────────────────────────────────────────────

st.divider()
analyse_btn = st.button("🚀 Analyse My Singing", type="primary", use_container_width=True)

if analyse_btn:
    # ---- Validate inputs ----
    if ref_file is None:
        st.error("Please upload the original song first.", icon="❌")
        st.stop()
    if user_file is None and user_audio is None:
        st.error("Please upload or record your singing first.", icon="❌")
        st.stop()

    # ── Status bar ──────────────────────────────────────────────────────────
    status = st.status("Loading audio…", expanded=True)

    try:
        # ── 1. Load audio ──────────────────────────────────────────────────
        with status:
            st.write("📂 Loading audio files…")
        ref_audio, _  = load_uploaded_file(ref_file,  "reference")
        if user_file is not None:
            user_audio, _ = load_uploaded_file(user_file, "user")
        # user_audio already set if mic recording

        # ── 2. Save to disk for Demucs ────────────────────────────────────
        ref_path  = save_numpy_to_wav(ref_audio,  SAMPLE_RATE, "reference.wav")
        user_path = save_numpy_to_wav(user_audio, SAMPLE_RATE, "user_recording.wav")

        # ── 3. Vocal isolation (Demucs) ───────────────────────────────────
        with status:
            st.write("🎸 Isolating vocals (Demucs)…")

        def _demucs_status(msg):
            status.write(msg)

        ref_vocal_path  = isolate_vocals(ref_path,  progress_callback=_demucs_status)
        user_vocal_path = isolate_vocals(user_path, progress_callback=_demucs_status)

        ref_vocals,  _ = load_vocals(ref_vocal_path)
        user_vocals, _ = load_vocals(user_vocal_path)

        # ── 4. Subsequence alignment ──────────────────────────────────────
        # Must run FIRST so that all subsequent analysis uses a matched pair.
        # Steps inside: trim user silence → cross-correlate chroma to find
        # where in the original the user's singing starts → crop ref to that
        # window → run FastDTW on the matched pair.
        with status:
            st.write("⏳ Finding where your singing matches the original…")

        alignment, user_vocals_a, ref_vocals_a = align_subsequence(
            ref_vocals, user_vocals, SAMPLE_RATE,
            trim_user=True, margin_sec=2.0,
        )
        ref_start_sec = alignment.ref_crop_start_sec
        ref_end_sec   = alignment.ref_crop_end_sec

        def _fmt_sec(sec: float) -> str:
            m, s = int(sec) // 60, int(sec) % 60
            return f"{m}:{s:02d}"

        with status:
            st.write(
                f"✅ Match found — your recording aligns to "
                f"**{_fmt_sec(ref_start_sec)} – {_fmt_sec(ref_end_sec)}** "
                f"of the original "
                f"({_fmt_sec(ref_end_sec - ref_start_sec)} matched, "
                f"DTW distance: {alignment.distance:.0f})."
            )

        # Crop raw waveforms to the same matched window for display
        ref_audio_a  = ref_audio[
            int(ref_start_sec * SAMPLE_RATE) : int(ref_end_sec * SAMPLE_RATE)
        ]
        # Match user waveform length to the trimmed vocals
        trim_samples = len(user_vocals_a)
        user_audio_a = user_audio[:trim_samples]

        # ── 5. Pitch extraction ───────────────────────────────────────────
        with status:
            st.write("🎵 Extracting pitch (pYIN)…")

        ref_pitch  = extract_pitch(ref_vocals_a,  SAMPLE_RATE)
        user_pitch = extract_pitch(user_vocals_a, SAMPLE_RATE)

        # ── 6. Rhythm analysis ────────────────────────────────────────────
        with status:
            st.write("🥁 Analysing rhythm…")

        ref_rhythm  = analyze_rhythm(ref_vocals_a,  SAMPLE_RATE)
        user_rhythm = analyze_rhythm(user_vocals_a, SAMPLE_RATE)

        # ── 7. Vibrato detection ──────────────────────────────────────────
        with status:
            st.write("🎶 Detecting vibrato…")

        ref_vib  = detect_vibrato(ref_pitch)
        user_vib = detect_vibrato(user_pitch)

        # ── 8. Lyrics recognition (Whisper) ───────────────────────────────
        ref_lyrics  = None
        user_lyrics = None
        if use_whisper:
            with status:
                st.write(f"📝 Recognising lyrics (Whisper {whisper_model})…")
            try:
                ref_lyrics  = transcribe(ref_vocals_a,  SAMPLE_RATE, model_name=whisper_model)
                user_lyrics = transcribe(user_vocals_a, SAMPLE_RATE, model_name=whisper_model)
            except Exception as e:
                st.warning(f"Whisper failed: {e}. Skipping lyrics analysis.", icon="⚠️")

        # ── 9. Scoring ────────────────────────────────────────────────────────
        with status:
            st.write("🧮 Computing scores…")

        overall = compute_overall_score(
            ref_pitch, user_pitch,
            ref_rhythm, user_rhythm,
            ref_vib, user_vib,
            ref_lyrics, user_lyrics,
            alignment,
        )

        # ── 10. Coaching report ────────────────────────────────────────────
        with status:
            st.write("🎓 Generating coaching report…")
        try:
            _ec = getattr(overall, "error_cents",     np.zeros(len(ref_pitch.times)))
            _om = getattr(overall, "onset_offsets_ms", np.array([]))
            if _ec is None: _ec = np.zeros(len(ref_pitch.times))
            if _om is None: _om = np.array([])
            coach_report = generate_report(
                overall, ref_pitch, user_pitch,
                _ec,
                ref_rhythm, user_rhythm,
                ref_vib, user_vib,
                _om,
            )
        except Exception as _ce:
            coach_report = None
            st.warning(f"Coaching report skipped: {_ce}", icon="⚠️")

        status.update(label="✅ Analysis complete!", state="complete", expanded=False)

        # ── Store in session state for display ────────────────────────────
        st.session_state.update({
            "ref_audio"      : ref_audio_a,
            "user_audio"     : user_audio_a,
            "ref_wav_bytes"  : numpy_to_wav_bytes(ref_audio_a,  SAMPLE_RATE),
            "user_wav_bytes" : numpy_to_wav_bytes(user_audio_a, SAMPLE_RATE),
            "ref_crop_start_sec": ref_start_sec,
            "ref_crop_end_sec"  : ref_end_sec,
            "ref_pitch"    : ref_pitch,
            "user_pitch"   : user_pitch,
            "ref_rhythm"   : ref_rhythm,
            "user_rhythm"  : user_rhythm,
            "ref_vib"      : ref_vib,
            "user_vib"     : user_vib,
            "ref_lyrics"   : ref_lyrics,
            "user_lyrics"  : user_lyrics,
            "alignment"    : alignment,
            "overall"       : overall,
            "coach_report"  : coach_report,
            "analysis_done" : True,
        })

    except Exception as exc:
        status.update(label="❌ Analysis failed", state="error")
        st.exception(exc)
        st.stop()


# ── Results display ───────────────────────────────────────────────────────────

if st.session_state.get("analysis_done"):
    overall       = st.session_state["overall"]
    ref_pitch     = st.session_state["ref_pitch"]
    user_pitch    = st.session_state["user_pitch"]
    ref_rhythm    = st.session_state["ref_rhythm"]
    user_rhythm   = st.session_state["user_rhythm"]
    ref_vib       = st.session_state["ref_vib"]
    user_vib      = st.session_state["user_vib"]
    ref_audio     = st.session_state["ref_audio"]
    user_audio    = st.session_state["user_audio"]
    coach_report  = st.session_state.get("coach_report")
    ref_crop_start = st.session_state.get("ref_crop_start_sec", 0.0)
    ref_crop_end   = st.session_state.get("ref_crop_end_sec",   0.0)

    def _fmt_sec(sec: float) -> str:
        m, s = int(sec) // 60, int(sec) % 60
        return f"{m}:{s:02d}"

    def _pill(label: str, score: float) -> str:
        cls = "good" if score >= 75 else ("ok" if score >= 50 else "bad")
        return f'<span class="score-pill {cls}">{label}: {score:.0f}</span>'

    # Overall score banner
    st.markdown("### 📊 Overall Scores")
    pills = " ".join([
        _pill("Pitch",   overall.pitch),
        _pill("Rhythm",  overall.rhythm),
        _pill("Melody",  overall.melody),
        _pill("Vibrato", overall.vibrato),
        _pill("Lyrics",  overall.lyrics),
        _pill("⭐ TOTAL",  overall.weighted),
    ])
    st.markdown(pills, unsafe_allow_html=True)
    st.markdown("---")

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_analysis, tab_pitch, tab_rhythm, tab_vibrato, tab_lyrics, tab_coach = st.tabs(
        ["📊 Analysis", "🎵 Pitch", "🥁 Rhythm", "🎶 Vibrato", "📝 Lyrics", "🎓 Coach"]
    )

    # ─────────────────────────────────────────────
    # TAB 1 — Analysis: side-by-side audio + scores
    # ─────────────────────────────────────────────
    with tab_analysis:
        # ── Match info banner ────────────────────────────────────────────
        if ref_crop_start > 0 or ref_crop_end > 0:
            matched_dur = ref_crop_end - ref_crop_start
            st.info(
                f"📍 Your singing was matched to **{_fmt_sec(ref_crop_start)} – {_fmt_sec(ref_crop_end)}** "
                f"of the original song ({_fmt_sec(matched_dur)} matched segment used for all analysis). "
                f"Leading/trailing silence and unsung sections are excluded.",
                icon="ℹ️",
            )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🎵 Original Song**")
            st.audio(st.session_state["ref_wav_bytes"], format="audio/wav")
        with c2:
            st.markdown("**🎤 Your Singing**")
            st.audio(st.session_state["user_wav_bytes"], format="audio/wav")

        st.markdown("#### Waveform Overview")
        st.pyplot(
            plot_waveforms(
                ref_audio, user_audio,
                ref_beats=ref_rhythm.beat_times,
                user_beats=user_rhythm.beat_times,
            ),
            use_container_width=True,
        )

        st.markdown("#### Score Summary")
        c_bar, c_seg = st.columns([1, 2])
        with c_bar:
            st.pyplot(plot_score_bars(overall), use_container_width=True)
        with c_seg:
            st.markdown("**Per-segment breakdown**")
            st.pyplot(plot_segment_heatmap(overall), use_container_width=True)

        with st.expander("🔬 Spectrogram comparison (tonal quality)"):
            st.pyplot(plot_spectrograms(ref_audio, user_audio), use_container_width=True)

        # Detailed numbers
        with st.expander("📋 Detailed metrics"):
            st.markdown(f"""
| Metric | Value |
|---|---|
| Matched section of original | **{_fmt_sec(ref_crop_start)} – {_fmt_sec(ref_crop_end)}** |
| Matched duration | **{_fmt_sec(ref_crop_end - ref_crop_start)}** |
| Pitch MAE | **{overall.pitch_mae_cents:.1f} cents** |
| Rhythm RMS offset | **{overall.rhythm_rms_ms:.0f} ms** |
| Melody cosine similarity | **{overall.melody_cosine_sim:.3f}** |
| Vibrato regions (ref / you) | **{overall.vibrato_events_ref} / {overall.vibrato_events_user}** |
| Lyrics accuracy | **{overall.lyrics_accuracy:.1f}%** |
| Reference tempo | **{ref_rhythm.tempo_bpm:.0f} BPM** |
| Your tempo | **{user_rhythm.tempo_bpm:.0f} BPM** |
""")

    # ─────────────────────────────────────────────
    # TAB 2 — Pitch
    # ─────────────────────────────────────────────
    with tab_pitch:
        _drift_desc = ""
        if hasattr(overall, "pitch_drift_slope") and overall.pitch_drift_slope is not None:
            slope = overall.pitch_drift_slope
            _drift_desc = (
                f"  ·  Pitch drift: **{'↑ going sharp' if slope > 0.05 else ('↓ going flat' if slope < -0.05 else 'stable')}** ({slope:+.2f} ¢/s)"
            )
        _median_desc = ""
        if hasattr(overall, "median_offset_cents") and overall.median_offset_cents is not None:
            m = overall.median_offset_cents
            _median_desc = (
                f"  ·  Bias: **{'sharp' if m > 0 else 'flat'} by {abs(m):.0f}¢**"
            )
        st.markdown(
            f"**Pitch score: {overall.pitch:.0f}/100** · "
            f"Mean error: **{overall.pitch_mae_cents:.1f} cents**"
            f"{_drift_desc}{_median_desc}  "
            f"*(25 cents = quarter-tone; 100 cents = 1 semitone)*"
        )

        # Recompute per-frame error for plotting
        from modules.comparator import score_pitch as _sp
        _, _, error_cents, signed_error_cents = _sp(ref_pitch, user_pitch, st.session_state["alignment"])

        _wt = [m.time_s for m in coach_report.worst_moments] if coach_report else None
        st.pyplot(
            plot_pitch_comparison(
                ref_pitch, user_pitch, error_cents,
                signed_cents=signed_error_cents,
                worst_times=_wt,
            ),
            use_container_width=True,
        )

        col_hist, col_note = st.columns(2)
        with col_hist:
            st.markdown("##### Flat/Sharp Bias Distribution")
            st.pyplot(
                plot_pitch_histogram(signed_error_cents, ref_pitch.voiced_mask),
                use_container_width=True,
            )
        with col_note:
            if coach_report and coach_report.note_accuracy:
                st.markdown("##### Accuracy by Musical Note")
                st.pyplot(
                    plot_note_accuracy(coach_report.note_accuracy),
                    use_container_width=True,
                )

        with st.expander("ℹ️ How to read this chart"):
            st.markdown("""
- **Top panel** — F0 curves with musical note grid; coloured ribbon shows error magnitude
- Vertical dashed lines mark your worst pitch moments (timestamps shown)
- **Middle panel** — signed error: blue fill = you are **flat**, red fill = **sharp**
- **Bottom panel** — absolute error bar; green ≈ ≤25 ¢, yellow ≈ 50 ¢, red = >50 ¢
- **Histogram** — distribution of flat/sharp bias; median line shows systematic offset
- **Note accuracy** — which musical notes you nail and which need work
""")

    # ─────────────────────────────────────────────
    # TAB 3 — Rhythm
    # ─────────────────────────────────────────────
    with tab_rhythm:
        duration = float(ref_pitch.times[-1]) if len(ref_pitch.times) else 60.0
        st.markdown(
            f"**Rhythm score: {overall.rhythm:.0f}/100** · "
            f"RMS timing offset: **{overall.rhythm_rms_ms:.0f} ms** · "
            f"Reference tempo: **{ref_rhythm.tempo_bpm:.0f} BPM** · "
            f"Your tempo: **{user_rhythm.tempo_bpm:.0f} BPM**"
        )
        st.pyplot(
            plot_rhythm_comparison(
                ref_rhythm, user_rhythm, duration,
                onset_offsets_ms=getattr(overall, "onset_offsets_ms", None),
            ),
            use_container_width=True,
        )
        with st.expander("ℹ️ How to read this chart"):
            st.markdown("""
- **Top panel** — onset strength waveform. Blue vertical lines = reference beats. Orange lines = your onsets.
- **Bottom panel** — per-onset timing offset in milliseconds.  
  - Green bar = within 50 ms ✅  
  - Amber bar = 50–100 ms (noticeable) ⚠️  
  - Red bar = >100 ms (clearly off) ✗  
  - Negative = you came in **early**, positive = **late**
""")

    # ─────────────────────────────────────────────
    # TAB 4 — Vibrato
    # ─────────────────────────────────────────────
    with tab_vibrato:
        st.markdown(
            f"**Vibrato score: {overall.vibrato:.0f}/100** · "
            f"Reference: **{overall.vibrato_events_ref} vibrato region(s)** · "
            f"Yours: **{overall.vibrato_events_user} vibrato region(s)**"
        )
        st.pyplot(
            plot_vibrato(ref_pitch, ref_vib, user_pitch, user_vib),
            use_container_width=True,
        )

        if ref_vib.events:
            st.markdown("**Reference vibrato events:**")
            for ev in ref_vib.events:
                st.markdown(
                    f"- `{ev.start_time:.2f}s – {ev.end_time:.2f}s` · "
                    f"Rate: **{ev.rate_hz:.1f} Hz** · Extent: **{ev.extent_cents:.0f} ¢**"
                )
        else:
            st.info("No vibrato detected in the reference track.", icon="ℹ️")

        if user_vib.events:
            st.markdown("**Your vibrato events:**")
            for ev in user_vib.events:
                st.markdown(
                    f"- `{ev.start_time:.2f}s – {ev.end_time:.2f}s` · "
                    f"Rate: **{ev.rate_hz:.1f} Hz** · Extent: **{ev.extent_cents:.0f} ¢**"
                )
        else:
            st.info("No vibrato detected in your recording.", icon="ℹ️")

    # ─────────────────────────────────────────────
    # TAB 5 — Lyrics
    # ─────────────────────────────────────────────
    with tab_lyrics:
        ref_lyrics  = st.session_state.get("ref_lyrics")
        user_lyrics = st.session_state.get("user_lyrics")

        if not ref_lyrics:
            st.warning("Lyrics recognition was disabled or failed. Enable Whisper in the sidebar.", icon="⚠️")
        else:
            st.markdown(
                f"**Lyrics accuracy: {overall.lyrics_accuracy:.1f}%**"
            )

            c_ref, c_usr = st.columns(2)
            with c_ref:
                st.markdown("**Reference lyrics:**")
                st.markdown(f"> {ref_lyrics.full_text}")
            with c_usr:
                st.markdown("**Your lyrics:**")
                st.markdown(f"> {user_lyrics.full_text if user_lyrics else '—'}")

            align_list = overall.lyrics_alignment
            if align_list:
                st.markdown("**Word-by-word comparison** (green = correct, red = fix):")
                html = build_lyrics_html(align_list)
                st.markdown(
                    f'<div style="background:#1e1e2e;padding:12px;border-radius:8px;line-height:2.2">'
                    f'{html}</div>',
                    unsafe_allow_html=True,
                )


    # ─────────────────────────────────────────────
    # TAB 6 — Coach
    # ─────────────────────────────────────────────
    with tab_coach:
        if coach_report is None:
            st.warning("Coaching report unavailable.", icon="⚠️")
        else:
            cr = coach_report

            # Grade badge
            grade_color = {"Excellent 🌟": "#50fa7b", "Good 👍": "#8be9fd",
                           "Needs Practice 📚": "#f1fa8c", "Beginner — Keep Going! 💪": "#ff5555"}
            gcolor = grade_color.get(cr.overall_grade, "#cdd6f4")
            st.markdown(
                f'<div style="text-align:center;margin-bottom:1rem">'
                f'<span style="font-size:2.2rem;font-weight:900;color:{gcolor}">{cr.overall_grade}</span><br/>'
                f'<span style="font-size:1.1rem;color:#cdd6f4">{cr.summary}</span></div>',
                unsafe_allow_html=True,
            )

            # Priority actions
            if cr.priorities:
                st.markdown("### 🎯 Top Priorities")
                for i, p in enumerate(cr.priorities, 1):
                    st.markdown(f"{i}. {p}")

            st.divider()

            # Per-dimension tips
            st.markdown("### 💡 Actionable Tips")
            tip_icons = {"pitch": "🎵", "rhythm": "🥁", "melody": "🎶",
                         "vibrato": "🌊", "lyrics": "📝"}
            for dim, tips in cr.tips.items():
                if tips:
                    with st.expander(f"{tip_icons.get(dim,'💡')} {dim.capitalize()} — {len(tips)} tip(s)", expanded=True):
                        for tip in tips:
                            st.markdown(f"- {tip}")

            st.divider()

            # Worst moments table
            if cr.worst_moments:
                st.markdown("### 🚨 Worst Moments — Jump to these timestamps")
                rows = []
                for bm in cr.worst_moments:
                    rows.append({
                        "Time": f"{bm.time_s:.1f} s",
                        "Error": f"{bm.error_cents:.0f} ¢",
                        "Reference Note": bm.ref_note,
                        "You Sang": bm.user_note,
                        "Description": bm.description,
                    })
                import pandas as pd
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.divider()

            # Exercises
            if cr.exercises:
                st.markdown("### 🏋️ Practice Exercises")
                for ex in cr.exercises:
                    st.markdown(f"- 🎤 **{ex}**")

            # Drift
            if cr.drift_desc:
                st.info(f"📈 Pitch drift: {cr.drift_desc}", icon="ℹ️")


# ── First-run placeholder ─────────────────────────────────────────────────────

elif not analyse_btn:
    st.info(
        "👆 Upload both audio files above and click **Analyse My Singing** to get started.",
        icon="🎤",
    )
