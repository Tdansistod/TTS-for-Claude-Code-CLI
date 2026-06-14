"""
kiwi_tts.resample — sample-rate conversion.

Wraps scipy.signal.resample_poly with an integer ratio reduced by gcd so the
polyphase filter is efficient. No knowledge of effects, devices, or stdin.

Two functions:
  resample(samples, from_sr, to_sr)        — pure rate conversion
  pitch_resample(samples, from_sr, to_sr, pitch)  — bakes pitch into the ratio
    so the OUTPUT is at `to_sr` but the audio sounds at `pitch`x speed
    (and `1/pitch`x duration).
"""
from math import gcd

import numpy as np
import scipy.signal


def resample(samples: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    """Polyphase resample from `from_sr` to `to_sr`. If the rates already
    match, returns the input unchanged (cast to float32)."""
    if from_sr == to_sr or len(samples) == 0:
        return np.asarray(samples, dtype=np.float32)
    g = gcd(int(from_sr), int(to_sr))
    up = int(to_sr) // g
    down = int(from_sr) // g
    if up == down:
        return np.asarray(samples, dtype=np.float32)
    return scipy.signal.resample_poly(samples, up, down).astype(np.float32)


def pitch_resample(samples: np.ndarray, from_sr: int, to_sr: int, pitch: float = 1.0) -> np.ndarray:
    """Resample with pitch baked into the from-rate. The output is at `to_sr`
    but the audio is stretched/compressed by 1/pitch in duration (so pitch>1
    plays faster AND shorter). pitch=1.0 is identical to resample()."""
    if pitch == 1.0:
        return resample(samples, from_sr, to_sr)
    g = gcd(int(round(from_sr * pitch)), int(to_sr))
    up = int(to_sr) // g
    down = int(round(from_sr * pitch)) // g
    if up == down:
        return np.asarray(samples, dtype=np.float32)
    return scipy.signal.resample_poly(samples, up, down).astype(np.float32)
