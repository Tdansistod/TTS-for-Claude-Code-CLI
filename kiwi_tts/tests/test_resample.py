"""
resample tests — the "amazing" sound comes from getting the sample-rate
conversion right (Piper 22050 Hz → device 48000 Hz, non-integer ratio).
These tests pin the math so a refactor of the polyphase filter can't
silently change duration or pitch.
"""
import unittest

import numpy as np

from kiwi_tts.resample import resample, pitch_resample


class TestResampleIdentity(unittest.TestCase):
    """No-ops that must stay no-ops."""

    def test_same_rate_returns_float32(self):
        x = np.array([0.1, 0.2, 0.3, -0.1, -0.2], dtype=np.float32)
        y = resample(x, 22050, 22050)
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_array_equal(y, x)

    def test_empty_input_returns_empty(self):
        x = np.array([], dtype=np.float32)
        y = resample(x, 22050, 48000)
        self.assertEqual(len(y), 0)
        self.assertEqual(y.dtype, np.float32)


class TestResampleRateChange(unittest.TestCase):
    """22050 → 48000 is the actual case. 320:147 is the irreducible
    ratio used by the polyphase filter. Output length = ceil(N * 320/147)."""

    def test_22050_to_48000_length(self):
        x = np.zeros(22050, dtype=np.float32)  # 1 second
        y = resample(x, 22050, 48000)
        # 22050 * 48000 / 22050 = 48000 exactly (1s at 48kHz)
        self.assertEqual(len(y), 48000)

    def test_22050_to_48000_dtype(self):
        x = np.zeros(100, dtype=np.float64)
        y = resample(x, 22050, 48000)
        self.assertEqual(y.dtype, np.float32)

    def test_sine_wave_passes_through_amplitude(self):
        """A 1 kHz sine at 22050 Hz, resampled to 48000 Hz, should still
        be roughly a 1 kHz sine at the same amplitude. Loose tolerance
        because resample_poly's anti-alias filter attenuates slightly."""
        t = np.arange(22050) / 22050.0
        x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        y = resample(x, 22050, 48000)
        # Peak amplitude should be in the same ballpark.
        self.assertGreater(np.max(np.abs(y)), 0.40)
        self.assertLess(np.max(np.abs(y)), 0.60)


class TestPitchResample(unittest.TestCase):
    """pitch_resample bakes pitch into the from-rate so the OUTPUT rate
    matches the device but the audio plays pitch times faster/slower."""

    def test_pitch_one_is_same_as_resample(self):
        x = np.random.randn(1000).astype(np.float32)
        a = resample(x, 22050, 48000)
        b = pitch_resample(x, 22050, 48000, pitch=1.0)
        np.testing.assert_array_equal(a, b)

    def test_pitch_two_shortens_audio(self):
        """pitch=2.0 should produce ~half as many output samples as pitch=1.0,
        because the audio plays twice as fast."""
        x = np.ones(10000, dtype=np.float32)
        normal  = resample(x, 22050, 48000)
        pitched = pitch_resample(x, 22050, 48000, pitch=2.0)
        self.assertAlmostEqual(len(pitched), len(normal) / 2, delta=len(normal) * 0.02)


if __name__ == "__main__":
    unittest.main()
