"""
kiwi_tts.voice — Piper model loader and synthesis.

Two functions, no other knowledge:
  load_voice(model_path) -> PiperVoice
  synthesize(voice, text, length_scale) -> np.ndarray  (mono float32 @ 22050 Hz)

The `model_path` resolves the KIWI_TTS_MODEL env var (the TTS- prefix avoids
colliding with the Claude Code CLI's own KIWI_MODEL).

No knowledge of effects, resample, devices, stdin, or the protocol. Errors
inside Piper are propagated to the caller.
"""
import os

import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig


def _default_model_path():
    """Resolve KIWI_TTS_MODEL → absolute path (or voices-dir-relative)."""
    this_dir = os.path.dirname(os.path.abspath(__file__))
    voices_dir = os.path.join(os.path.dirname(this_dir), "piper_voices")
    env = os.environ.get("KIWI_TTS_MODEL", "en_US-amy-medium.onnx")
    return env if os.path.isabs(env) else os.path.join(voices_dir, env)


def load_voice(model_path: str = None) -> PiperVoice:
    """Load the Piper ONNX model. The first call is slow (graph load); the
    returned object can synthesize many utterances."""
    if model_path is None:
        model_path = _default_model_path()
    return PiperVoice.load(model_path)


def synthesize(voice: PiperVoice, text: str, length_scale: float = 1.0) -> np.ndarray:
    """Synthesize `text` → mono float32 audio at Piper's native rate (22050 Hz
    for en_US-amy-medium). `length_scale` is Piper's tempo knob: higher =
    SLOWER (so a length_scale of 0.5 plays at 2x speed)."""
    if not text or not text.strip():
        return np.zeros(0, dtype=np.float32)
    syn_config = SynthesisConfig(length_scale=float(length_scale))
    chunks = [c.audio_float_array for c in voice.synthesize(text, syn_config=syn_config)]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    out = np.concatenate(chunks).astype(np.float32)
    return out
