"""
modules/audio_input.py — Audio intake: file upload and live microphone recording.

Two modes:
  1. File upload  — accepts .wav / .mp3, decoded via librosa.
  2. Live mic     — captured via streamlit-webrtc, accumulated into a WAV buffer.
"""

import io
import queue
import threading
import wave
from pathlib import Path
from typing import Optional, Tuple

import av
import numpy as np
import soundfile as sf
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

import sys, os
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SAMPLE_RATE, OUTPUTS_DIR


# ── File upload ───────────────────────────────────────────────────────────────

def load_uploaded_file(uploaded_file, label: str = "audio") -> Tuple[np.ndarray, int]:
    """
    Read a Streamlit UploadedFile (wav or mp3) into a float32 mono numpy array.

    Returns
    -------
    audio : np.ndarray  shape (N,)  float32, range [-1, 1]
    sr    : int         actual sample rate (always resampled to config.SAMPLE_RATE)
    """
    import librosa

    # Write to a temp file because librosa.load needs a file-like seekable object
    suffix = Path(uploaded_file.name).suffix.lower()
    tmp_path = OUTPUTS_DIR / f"_tmp_{label}{suffix}"
    tmp_path.write_bytes(uploaded_file.read())

    audio, sr = librosa.load(str(tmp_path), sr=SAMPLE_RATE, mono=True)
    return audio, sr


def save_numpy_to_wav(audio: np.ndarray, sr: int, name: str) -> Path:
    """
    Persist a numpy audio array as a WAV file under OUTPUTS_DIR.
    Returns the Path of the saved file.
    """
    out_path = OUTPUTS_DIR / name
    sf.write(str(out_path), audio, sr, subtype="PCM_16")
    return out_path


# ── Live mic recording (streamlit-webrtc) ────────────────────────────────────

class _AudioCollector:
    """
    Thread-safe collector for av.AudioFrame chunks coming from the webrtc callback.
    Frames are enqueued from the RTC thread and drained from the main Streamlit thread.
    """

    def __init__(self) -> None:
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue()
        self._lock = threading.Lock()
        self._sr: Optional[int] = None

    # Called from the webrtc background thread
    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        pcm = frame.to_ndarray()                          # shape: (channels, samples)
        mono = pcm.mean(axis=0).astype(np.float32)        # mix to mono float32
        mono /= 32768.0                                    # int16 → float norm
        with self._lock:
            if self._sr is None:
                self._sr = frame.sample_rate
        self._queue.put_nowait(mono)
        return frame  # pass through so the browser hears playback (echo)

    def drain(self) -> Optional[np.ndarray]:
        """Drain all queued chunks; return None if nothing recorded yet."""
        chunks = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if not chunks:
            return None
        return np.concatenate(chunks)

    @property
    def sample_rate(self) -> Optional[int]:
        with self._lock:
            return self._sr


# Module-level singleton so it survives Streamlit reruns
_collector: Optional[_AudioCollector] = None


def render_mic_recorder() -> Optional[Tuple[np.ndarray, int]]:
    """
    Render the webrtc microphone widget in the current Streamlit context.
    Returns (audio_array, sample_rate) if the user has stopped recording and
    audio is available, otherwise returns None.

    Usage in app.py
    ---------------
    result = render_mic_recorder()
    if result:
        audio, sr = result
    """
    global _collector

    if _collector is None:
        _collector = _AudioCollector()

    ctx = webrtc_streamer(
        key="mic-recorder",
        mode=WebRtcMode.SENDONLY,
        audio_receiver_size=1024,
        media_stream_constraints={"audio": True, "video": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        audio_frame_callback=_collector.recv,
    )

    if ctx.state.playing:
        st.info("🎙️ Recording… click **STOP** when finished.", icon="🔴")
        return None

    # User has stopped — drain whatever was accumulated
    audio = _collector.drain()
    if audio is None or len(audio) == 0:
        return None

    raw_sr = _collector.sample_rate or 48000

    # Resample to project sample rate using librosa
    import librosa
    if raw_sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=raw_sr, target_sr=SAMPLE_RATE)

    # Reset collector for next recording session
    _collector = _AudioCollector()

    return audio, SAMPLE_RATE


# ── Bytes serialisation for st.audio() ───────────────────────────────────────

def numpy_to_wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    """
    Convert a float32 numpy array to WAV bytes suitable for `st.audio()`.
    This avoids writing a temp file for small in-memory playback.
    """
    buf = io.BytesIO()
    # soundfile writes to file-like objects
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()
