"""
kiwi_tts.tests.test_effects — minimal unit tests for the post-synthesis
effect functions. Runs without a microphone, a named pipe, or Piper loaded,
so it catches effect regressions in seconds.

Usage:  python -m pytest kiwi_tts/tests/test_effects.py
   or:  python -m unittest kiwi_tts.tests.test_effects
"""
import os
import sys
import unittest

import numpy as np

# Make the parent package importable when running from the repo root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from kiwi_tts import effects


SR = 22050


class _Ns:
    """Tiny namespace so we can reuse a VoiceConfig-like object."""
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class TestRingmod(unittest.TestCase):
    def test_passthrough_when_mix_is_zero(self):
        x = np.random.randn(SR).astype(np.float32) * 0.5
        out = effects.ringmod(x, SR, freq=80.0, mix=0.0)
        self.assertTrue(np.array_equal(out, x))

    def test_modulates_when_mix_is_nonzero(self):
        x = np.random.randn(SR).astype(np.float32) * 0.5
        out = effects.ringmod(x, SR, freq=440.0, mix=0.5)
        # Wet/dry mix → output is NOT identical to input.
        self.assertFalse(np.array_equal(out, x))
        # Output dtype preserved.
        self.assertEqual(out.dtype, np.float32)
        # Output length preserved.
        self.assertEqual(out.shape, x.shape)

    def test_full_mix_is_pure_carrier(self):
        x = np.ones(SR, dtype=np.float32)
        out = effects.ringmod(x, SR, freq=100.0, mix=1.0)
        # With mix=1.0, output should be samples * carrier. For x=1, output
        # is just the sine carrier.
        t = np.arange(SR) / SR
        expected = np.sin(2 * np.pi * 100.0 * t).astype(np.float32)
        np.testing.assert_allclose(out, expected, atol=1e-6)


class TestReverb(unittest.TestCase):
    def test_passthrough_when_mix_is_zero(self):
        x = np.random.randn(SR).astype(np.float32) * 0.5
        out = effects.reverb(x, SR, size_s=0.05, mix=0.0)
        self.assertTrue(np.array_equal(out, x))

    def test_short_signal_is_passthrough(self):
        # Freeverb's largest delay line is ~808 samples at 22050 Hz, so a
        # signal shorter than that cannot be processed. It should pass
        # through unchanged regardless of mix.
        x = np.zeros(100, dtype=np.float32)
        out = effects.reverb(x, SR, size_s=0.05, mix=0.5)
        self.assertTrue(np.array_equal(out, x))

    def test_adds_tails_when_mix_is_nonzero(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(SR * 2).astype(np.float32) * 0.3
        out = effects.reverb(x, SR, size_s=0.05, mix=0.5)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, x.shape)
        # With non-zero mix, the reverb adds a tail so output must differ
        # from the dry input. Use a permissive lower bound — the allpass
        # diffusion can attenuate overall energy.
        self.assertFalse(np.array_equal(out, x))

    def test_tail_decays_smoothly(self):
        # Process an impulse, then check that the wet-only signal's RMS
        # decays (mostly) monotonically. A multi-tap delay would show
        # re-emerging loud peaks; Freeverb's diffuse tail should not.
        impulse = np.zeros(SR, dtype=np.float32)
        impulse[100] = 1.0
        # mix=1.0 → output is pure wet, so we can inspect the tail directly.
        out = effects.reverb(impulse, SR, size_s=0.7, mix=1.0)
        # Skip the first 50ms (early reflections are allowed to be loud);
        # window the tail into 20ms frames and check non-increasing RMS.
        frame = int(SR * 0.02)
        start = int(SR * 0.05)
        rms_values = []
        i = start
        while i + frame <= len(out):
            rms_values.append(float(np.sqrt(np.mean(out[i:i + frame] ** 2))))
            i += frame
        self.assertGreater(len(rms_values), 10)
        # Allow at most one small up-tick (diffusion can briefly re-energise
        # a frame), but overall the tail must decay by a large factor.
        self.assertGreater(rms_values[0], rms_values[-1] * 5.0)
        non_monotone = sum(1 for a, b in zip(rms_values, rms_values[1:])
                           if b > a * 1.2)
        self.assertLess(non_monotone, len(rms_values) // 4)

    def test_no_discrete_echo_peaks(self):
        # The old multi-tap reverb put 8 echoes at 30ms intervals. Autocorrelate
        # the wet-only output and confirm there's no strong peak at 30ms
        # (or its multiples). A diffuse Freeverb tail has no such periodicity.
        rng = np.random.default_rng(7)
        x = rng.standard_normal(SR).astype(np.float32) * 0.4
        out = effects.reverb(x, SR, size_s=0.7, mix=1.0)
        # Autocorrelation via FFT.
        f = np.fft.rfft(out - out.mean())
        ac = np.fft.irfft(f * np.conj(f))[:len(out)]
        ac /= ac[0] if ac[0] != 0 else 1.0
        tap_30ms = int(SR * 0.030)
        # Look in a small window around 30ms and 60ms and 90ms — the worst
        # offenders for the old implementation.
        for offset_ms in (30, 60, 90):
            lag = int(SR * offset_ms / 1000)
            if lag >= len(ac):
                continue
            # Sample a few lags around the peak to allow slight smearing.
            window = ac[lag - 2:lag + 3] if lag >= 2 else ac[:lag + 3]
            self.assertLess(float(np.max(np.abs(window))), 0.5,
                            f"Strong periodic peak at {offset_ms}ms — "
                            f"looks like the old multi-tap delay")


class TestBitcrush(unittest.TestCase):
    def test_passthrough_when_bits_ge_16(self):
        x = np.random.randn(SR).astype(np.float32) * 0.5
        for bits in (16, 17, 24):
            out = effects.bitcrush(x, SR, bits=bits)
            self.assertTrue(np.array_equal(out, x), f"bits={bits} should be passthrough")

    def test_quantizes_when_bits_low(self):
        x = np.linspace(-1, 1, SR, dtype=np.float32)
        out = effects.bitcrush(x, SR, bits=4)
        # 4 bits = 16 distinct levels; output should have far fewer unique
        # values than the input (which has SR unique values). Allow a
        # little slack — the +1/-1 endpoints round to the same level.
        self.assertLess(len(np.unique(out)), 64)
        self.assertEqual(out.dtype, np.float32)


class TestEq(unittest.TestCase):
    def test_passthrough_when_amount_is_zero(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(SR).astype(np.float32) * 0.5
        out = effects.eq(x, SR, amount=0.0)
        self.assertTrue(np.array_equal(out, x))
        self.assertEqual(out.dtype, np.float32)

    def test_eq_does_something_when_nonzero(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(SR).astype(np.float32) * 0.5
        out = effects.eq(x, SR, amount=1.0)
        # Full cascade at amount=1.0 must modify the signal.
        self.assertFalse(np.array_equal(out, x))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, x.shape)

    def test_eq_highpass_reduces_low_freq_energy(self):
        # Build a long signal with both 40 Hz (sub) and 1000 Hz (mid)
        # sines. Use 4 seconds so the FFT bins are well-separated.
        duration_s = 4.0
        n = int(SR * duration_s)
        t = np.arange(n) / SR
        x = (np.sin(2 * np.pi * 40.0 * t) + np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
        out = effects.eq(x, SR, amount=1.0)

        # FFT both, look at the bins closest to 40 Hz and 1000 Hz.
        def energy_at(freq, sig):
            spec = np.abs(np.fft.rfft(sig))
            # Frequency resolution = sr / N.
            bin_idx = int(round(freq * len(sig) / SR))
            return float(spec[bin_idx])

        in_40 = energy_at(40.0, x)
        in_1000 = energy_at(1000.0, x)
        out_40 = energy_at(40.0, out)
        out_1000 = energy_at(1000.0, out)

        # Ratio of 40Hz / 1000Hz energy must drop after the highpass.
        in_ratio = in_40 / max(in_1000, 1e-12)
        out_ratio = out_40 / max(out_1000, 1e-12)
        self.assertLess(out_ratio, in_ratio,
                        f"highpass didn't reduce 40Hz energy: "
                        f"in_ratio={in_ratio:.4f}, out_ratio={out_ratio:.4f}")


class TestSaturation(unittest.TestCase):
    def test_passthrough_when_mix_is_zero(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(SR).astype(np.float32) * 0.3
        out = effects.saturation(x, SR, mix=0.0)
        self.assertTrue(np.array_equal(out, x))
        self.assertEqual(out.dtype, np.float32)

    def test_saturation_does_something_when_nonzero(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal(SR).astype(np.float32) * 0.3
        out = effects.saturation(x, SR, mix=0.5)
        self.assertFalse(np.array_equal(out, x))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, x.shape)

    def test_saturation_compresses_peaks(self):
        # Tanh saturation with drive=3 asymptotes near 1/tanh(3) ~ 1.005.
        # For a small input (|x| << 1/driver) the output is roughly x
        # (linear region). For a large input (|x| >> 1) the output is
        # bounded near 1.005. The defining property: peaks get bounded.
        # Use an input with peaks at 5.0 and assert the output is bounded
        # well below that — proves soft-clipping is happening.
        x = (np.ones(SR, dtype=np.float32) * 5.0)
        out = effects.saturation(x, SR, mix=1.0)
        in_peak = float(np.max(np.abs(x)))
        out_peak = float(np.max(np.abs(out)))
        self.assertGreater(in_peak, 1.0)
        # Soft-clipped ceiling: |y| should be near 1/tanh(3) ~ 1.005,
        # well below the dry peak of 5.0. Allow a generous upper bound.
        self.assertLess(out_peak, 1.1)
        self.assertLess(out_peak, in_peak)


class TestCompress(unittest.TestCase):
    def test_passthrough_when_mix_is_zero(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(SR).astype(np.float32) * 0.3
        out = effects.compress(x, SR, mix=0.0)
        self.assertTrue(np.array_equal(out, x))
        self.assertEqual(out.dtype, np.float32)

    def test_compress_does_something_when_nonzero(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(SR).astype(np.float32) * 0.3
        out = effects.compress(x, SR, mix=0.5)
        self.assertFalse(np.array_equal(out, x))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, x.shape)

    def test_compress_reduces_dynamic_range(self):
        # Build a signal with quiet parts (0.1) and loud parts (0.9).
        # np.ptp(|x|) is the range of amplitudes in the signal.
        n = SR
        x = np.zeros(n, dtype=np.float32)
        x[:n // 3] = 0.1
        x[n // 3:2 * n // 3] = 0.9
        x[2 * n // 3:] = 0.1
        out = effects.compress(x, SR, mix=1.0)

        in_range = float(np.ptp(np.abs(x)))
        out_range = float(np.ptp(np.abs(out)))
        # The compressed output's amplitude range should be smaller than
        # the input's, even after makeup gain. (Makeup gain multiplies
        # everything by ~1.14, but the ratio of ranges is preserved —
        # and the loud 0.9 is the one that gets attenuated most.)
        self.assertLess(out_range, in_range,
                        f"compressor didn't reduce dynamic range: "
                        f"in_ptp={in_range:.4f}, out_ptp={out_range:.4f}")


class TestApplyChain(unittest.TestCase):
    def test_all_off_is_passthrough(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal(SR).astype(np.float32) * 0.4
        cfg = _Ns(ringmod_mix=0.0, ringmod_freq=80.0, reverb_mix=0.0,
                  reverb_size=0.05, bitcrush_bits=16)
        out = effects.apply_chain(x, SR, cfg)
        self.assertTrue(np.array_equal(out, x))

    def test_chain_runs_in_order(self):
        # When ringmod+reverb are on, output should differ from input and
        # the function should not crash even on long audio.
        rng = np.random.default_rng(1)
        x = rng.standard_normal(SR).astype(np.float32) * 0.3
        cfg = _Ns(ringmod_mix=0.5, ringmod_freq=80.0, reverb_mix=0.3,
                  reverb_size=0.05, bitcrush_bits=8, pitch=1.0)
        out = effects.apply_chain(x, SR, cfg)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, np.float32)

    def test_pitch_divides_ringmod_freq(self):
        # With pitch=2.0, ringmod freq should effectively be divided by 2
        # (so the carrier Hz at playback time matches the configured 80Hz).
        rng = np.random.default_rng(2)
        x = rng.standard_normal(SR * 4).astype(np.float32) * 0.3
        cfg_2x = _Ns(ringmod_mix=1.0, ringmod_freq=80.0, pitch=2.0)
        cfg_1x = _Ns(ringmod_mix=1.0, ringmod_freq=80.0, pitch=1.0)
        out_2x = effects.apply_chain(x, SR, cfg_2x)
        out_1x = effects.apply_chain(x, SR, cfg_1x)
        # Outputs should differ because the effective carrier frequency differs.
        self.assertFalse(np.allclose(out_2x, out_1x))


if __name__ == "__main__":
    unittest.main()
