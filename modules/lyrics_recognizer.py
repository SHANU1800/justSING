"""
modules/lyrics_recognizer.py — Lyrics transcription using OpenAI Whisper.

Runs on isolated vocals (post-Demucs) for best accuracy.
Returns per-word transcripts with timestamps for lyric comparison.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SAMPLE_RATE, WHISPER_MODEL, WHISPER_WORD_TIMESTAMPS


# ── Data containers ───────────────────────────────────────────────────────────

@dataclass
class Word:
    word  : str
    start : float    # seconds
    end   : float    # seconds
    prob  : float    # whisper word-probability


@dataclass
class LyricsResult:
    full_text : str            # raw transcript string
    words     : List[Word]     # per-word timing
    language  : str = "en"

    @property
    def word_list(self) -> List[str]:
        """Lower-cased words stripped of punctuation for comparison."""
        import re
        return [re.sub(r"[^\w]", "", w.word.lower()) for w in self.words if w.word.strip()]


# ── Whisper loader (cached) ───────────────────────────────────────────────────

_model_cache: Dict[str, object] = {}


def _load_model(model_name: str):
    """Load (and cache) a Whisper model by name."""
    if model_name not in _model_cache:
        try:
            import whisper
        except ImportError as e:
            raise ImportError(
                "openai-whisper is not installed. Run: pip install openai-whisper"
            ) from e
        _model_cache[model_name] = whisper.load_model(model_name)
    return _model_cache[model_name]


# ── Core transcription ────────────────────────────────────────────────────────

def transcribe(
    audio: np.ndarray,
    sr:    int    = SAMPLE_RATE,
    model_name: str = WHISPER_MODEL,
    language:   Optional[str] = None,   # None = auto-detect
) -> LyricsResult:
    """
    Transcribe isolated vocal audio using Whisper.

    Parameters
    ----------
    audio      : mono float32 numpy array
    sr         : sample rate of *audio* (will be resampled to 16 kHz for Whisper)
    model_name : Whisper model size ("turbo", "medium", "small", …)
    language   : ISO-639-1 code e.g. "en", "hi".  None = auto-detect.

    Returns
    -------
    LyricsResult with full transcript and per-word timing.

    Notes
    -----
    - Whisper expects 16 kHz mono float32.  We resample internally.
    - 'turbo' model cannot translate — use 'medium' / 'large' for non-English songs
      if translation to English is required.
    - Word timestamps are available via the word_timestamps parameter (uses dynamic
      programming alignment introduced in Whisper 2023-03-09 release).
    """
    import librosa
    import whisper

    model = _load_model(model_name)

    # Resample to 16 kHz (Whisper's native rate)
    audio_16k = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    # Whisper expects float32 in [-1, 1]
    audio_16k = audio_16k.astype(np.float32)
    audio_16k = np.clip(audio_16k, -1.0, 1.0)

    transcribe_opts: dict = {
        "word_timestamps": WHISPER_WORD_TIMESTAMPS,
        "verbose": False,
    }
    if language:
        transcribe_opts["language"] = language

    result = model.transcribe(audio_16k, **transcribe_opts)

    words: List[Word] = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            words.append(Word(
                word  = w.get("word", ""),
                start = float(w.get("start", 0.0)),
                end   = float(w.get("end",   0.0)),
                prob  = float(w.get("probability", 0.0)),
            ))

    return LyricsResult(
        full_text = result.get("text", "").strip(),
        words     = words,
        language  = result.get("language", "en"),
    )


# ── Lyric comparison ──────────────────────────────────────────────────────────

def compare_lyrics(ref: LyricsResult, user: LyricsResult) -> dict:
    """
    Compare two transcripts at the word level.

    Returns
    -------
    dict with keys:
      accuracy  : float [0–100] — matching words / total ref words
      ref_words : list[str]
      user_words: list[str]
      alignment : list of (ref_word, user_word, match: bool) — Levenshtein alignment
    """
    try:
        import Levenshtein
        has_lev = True
    except ImportError:
        has_lev = False

    ref_words  = ref.word_list
    user_words = user.word_list

    if not ref_words:
        return {"accuracy": 100.0, "ref_words": [], "user_words": user_words,
                "alignment": []}

    if has_lev:
        ops = Levenshtein.editops(ref_words, user_words)
        # Count correct = total ref - (inserts + deletes + substitutions at ref positions)
        # Simpler: accuracy via ratio
        accuracy = Levenshtein.ratio(" ".join(ref_words), " ".join(user_words)) * 100.0
    else:
        # Simple word-overlap as fallback
        matches = sum(1 for w in ref_words if w in user_words)
        accuracy = matches / len(ref_words) * 100.0

    # Build aligned pairs using SequenceMatcher for display
    from difflib import SequenceMatcher
    matcher = SequenceMatcher(None, ref_words, user_words)
    alignment = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for rw, uw in zip(ref_words[i1:i2], user_words[j1:j2]):
                alignment.append((rw, uw, True))
        elif tag == "replace":
            for rw, uw in zip(ref_words[i1:i2], user_words[j1:j2]):
                alignment.append((rw, uw, False))
            # Handle length mismatch
            for rw in ref_words[min(i2, i1 + len(user_words[j1:j2])):i2]:
                alignment.append((rw, "", False))
        elif tag == "delete":
            for rw in ref_words[i1:i2]:
                alignment.append((rw, "[missing]", False))
        elif tag == "insert":
            for uw in user_words[j1:j2]:
                alignment.append(("[extra]", uw, False))

    return {
        "accuracy"  : round(accuracy, 1),
        "ref_words" : ref_words,
        "user_words": user_words,
        "alignment" : alignment,
    }
