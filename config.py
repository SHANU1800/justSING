"""
config.py — Global constants, thresholds, and model settings.
All tunable values live here so nothing is magic-numbered in the modules.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).parent
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# ── Audio ─────────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 22050    # Hz  — librosa/crepe default; downsampled from 44100
HOP_LENGTH    = 512      # frames for STFT / chroma features
N_FFT         = 2048

# ── Demucs (vocal isolation) ──────────────────────────────────────────────────
DEMUCS_MODEL  = "htdemucs"   # or "htdemucs_ft" for fine-tuned (slower, higher quality)
DEMUCS_STEMS  = "vocals"     # "--two-stems=vocals" karaoke mode

# ── CREPE (pitch extraction) ──────────────────────────────────────────────────
CREPE_MODEL       = "full"   # "tiny" | "small" | "medium" | "large" | "full"
CREPE_STEP_SIZE   = 10       # ms between pitch estimates (10 ms = 100 fps)
CREPE_VITERBI     = True     # Viterbi smoothing for cleaner F0 curves
CREPE_CONF_THRESH = 0.5      # frames below this confidence are treated as unvoiced

# ── pYIN fallback ─────────────────────────────────────────────────────────────
PYIN_FMIN = 50    # Hz
PYIN_FMAX = 2000  # Hz

# ── Whisper (lyrics) ──────────────────────────────────────────────────────────
# "turbo" = best speed/accuracy tradeoff (based on large-v3, ~800 MB download)
# Alternatives: "medium" (~1.5 GB) | "small" (~500 MB) | "base" (~150 MB)
WHISPER_MODEL         = "turbo"
WHISPER_WORD_TIMESTAMPS = True   # get per-word timing for lyric sync

# ── FastDTW (alignment) ───────────────────────────────────────────────────────
DTW_RADIUS = 20   # FastDTW window radius — larger = more accurate, slower

# ── Vibrato detection (scipy bandpass on F0 curve) ────────────────────────────
VIBRATO_RATE_MIN   = 4.5   # Hz — lower bound of vibrato oscillation rate
VIBRATO_RATE_MAX   = 9.0   # Hz — upper bound
VIBRATO_EXTENT_MIN = 20    # cents peak-to-peak — below this = jitter, not vibrato
VIBRATO_MIN_DUR    = 0.2   # s  — minimum continuous vibrato segment

# ── Scoring ───────────────────────────────────────────────────────────────────
# Pitch: mean-absolute-error in cents → 100 − clip(MAE / PITCH_TOLERANCE * 100, 0, 100)
PITCH_TOLERANCE_CENTS  = 50   # 50 cents error = score of 0

# Rhythm: RMS of onset timing offsets in ms → map to 0–100
RHYTHM_TOLERANCE_MS    = 100  # 100 ms late/early = score of 0

# Lyrics: word-level accuracy = (matched words) / (total ref words) * 100
# No extra threshold needed — raw percentage.

# Melody: cosine similarity of DTW-aligned cent arrays → already 0–100 after × 100

# Vibrato: binary score per ref-vibrato region: 1 if user also has vibrato there, else 0.
#           Final score = (matched regions / total ref regions) * 100

# ── UI ────────────────────────────────────────────────────────────────────────
APP_TITLE       = "Singer Shanu — Vocal Coach"
SEGMENT_SEC     = 5      # seconds per analysis segment for the per-segment table
MAX_UPLOAD_MB   = 100    # Streamlit file uploader limit (set via config.toml too)
