"""
Pipeline tests — exercise the threading, queue, and cancel-fencing logic
WITHOUT loading Piper or opening an audio device. The voice and audio
modules are stubbed at the import boundary.

These tests catch the class of bug that bit us hard: workers dying
without a 'done', the watchdog firing, the user hearing audio cuts.
The cancel-fence test in particular pins the epoch invariant — a STOP
must NEVER reach forward and eat a later turn's audio.
"""
import sys
import time
import types
import unittest
from unittest import mock

import numpy as np


# ── Stubs for the heavy modules so importing pipeline doesn't pull in
#    Piper (~400 MB ONNX) or sounddevice.
def _install_stubs():
    # Stub the voice module: synthesize() returns a fixed-duration tone.
    voice_stub = types.ModuleType("kiwi_tts.voice")
    def _synthesize(piper_voice, text, length_scale):
        n = int(22050 * 0.3)  # 300 ms of audio
        t = np.arange(n) / 22050.0
        return (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    def _load_voice(path):
        return mock.Mock()
    voice_stub.synthesize = _synthesize
    voice_stub.load_voice  = _load_voice
    sys.modules["kiwi_tts.voice"] = voice_stub

    # Stub the audio module: open_output_stream returns a mock stream,
    # resolve_device returns None, and list_output_devices returns [].
    audio_stub = types.ModuleType("kiwi_tts.audio")
    fake_stream = mock.Mock()
    fake_stream.write = mock.Mock()
    fake_stream.start = mock.Mock()
    fake_stream.stop  = mock.Mock()
    def _open_output_stream(**kw):
        return fake_stream
    def _resolve_device(name):
        return None
    def _list_output_devices():
        return []
    audio_stub.open_output_stream   = _open_output_stream
    audio_stub.resolve_device       = _resolve_device
    audio_stub.list_output_devices  = _list_output_devices
    sys.modules["kiwi_tts.audio"] = audio_stub

_install_stubs()

from kiwi_tts import pipeline as _pipeline  # noqa: E402  (after stubs)


class TestPipelineEpochFencing(unittest.TestCase):
    """The barge-in invariant: a STOP can never cancel a later turn's audio."""

    def setUp(self):
        # Build a pipeline without calling preload() (which would open a
        # stream). We only test the cancel-fence bookkeeping.
        self.p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        # Initialize the state without starting threads.
        self.p._state = {"epoch": 0, "cancel_through": -1}
        self.p._epoch_lock = __import__("threading").Lock()
        self.p._synth_q = __import__("queue").Queue()
        self.p._play_q  = __import__("queue").Queue()
        self.p._pending_new_turn = True

    def test_first_synth_advances_epoch(self):
        self.p.synthesize_and_play("hello")
        self.assertEqual(self.p._state["epoch"], 1)
        ep, text = self.p._synth_q.get_nowait()
        self.assertEqual(ep, 1)
        self.assertEqual(text, "hello")

    def test_subsequent_synth_in_same_turn_keeps_epoch(self):
        self.p.synthesize_and_play("hello")
        self.p.synthesize_and_play("world")
        ep1, _ = self.p._synth_q.get_nowait()
        ep2, _ = self.p._synth_q.get_nowait()
        self.assertEqual(ep1, ep2, "two sentences of the same turn should share an epoch")

    def test_barge_in_raises_cancel_through_current_epoch(self):
        self.p.synthesize_and_play("hello")  # epoch = 1
        ep_queued, _ = self.p._synth_q.get_nowait()
        self.p.barge_in()
        self.assertEqual(self.p._state["cancel_through"], 1)
        # The queued item is dropped (its epoch 1 <= cancel_through 1).
        self.assertTrue(self.p._cancelled(ep_queued))

    def test_barge_in_does_not_cancel_future_turn(self):
        """This is THE invariant. After a STOP, the NEXT turn's audio
        must NOT be eaten by the cancel fence."""
        self.p.synthesize_and_play("turn one")  # epoch = 1
        self.p._synth_q.get_nowait()
        self.p.barge_in()  # cancel_through = 1
        # The next turn starts. Its epoch should be > 1, NOT cancelled.
        self.p.synthesize_and_play("turn two")  # epoch = 2
        ep_next, _ = self.p._synth_q.get_nowait()
        self.assertEqual(ep_next, 2)
        self.assertFalse(self.p._cancelled(ep_next),
                         "STOP for turn 1 must NOT cancel turn 2's audio")


class TestPipelineDrain(unittest.TestCase):
    def test_drain_empties_queue(self):
        import queue
        q = queue.Queue()
        for i in range(5):
            q.put(i)
        _pipeline.VoicePipeline._drain(None, q)
        self.assertTrue(q.empty())

    def test_drain_on_empty_queue_is_noop(self):
        import queue
        q = queue.Queue()
        _pipeline.VoicePipeline._drain(None, q)
        self.assertTrue(q.empty())


class TestPlayLoopDeviceLost(unittest.TestCase):
    """When WASAPI invalidates the device mid-stream (user unplugs headphones),
    the play thread must exit hard with a machine-parseable WORKER_FATAL line
    so the server can respawn the worker. In-place stream recovery is racy."""

    def setUp(self):
        # Build a pipeline without preload() — same as the other test classes.
        self.p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        self.p._state = {"epoch": 0, "cancel_through": -1}
        self.p._epoch_lock = __import__("threading").Lock()
        self.p._synth_q = __import__("queue").Queue()
        self.p._play_q  = __import__("queue").Queue()
        self.p._pending_new_turn = True
        # _silence normally built in preload(); give the loop something to write.
        self.p._silence = np.zeros(100, dtype=np.float32)

    def test_play_loop_exits_on_portaudio_error(self):
        """A PortAudioError on the first .write() (lead-in silence) must
        propagate as os._exit(1) after printing a WORKER_FATAL line to
        stderr — the server's respawn path keys off that line."""
        import sounddevice as sd
        from unittest.mock import MagicMock, patch

        # 100 ms of fake audio — small enough that the lead-in silence write
        # is the first .write() call and we don't have to await many frames.
        samples = np.zeros(1600, dtype=np.float32)
        self.p._play_q.put((1, samples))
        # Sentinel to make the loop terminable if os._exit somehow didn't fire.
        # In practice SystemExit short-circuits before we ever get here.
        self.p._play_q.put(_pipeline._END)

        # Replace the stream with a mock whose .write() raises PortAudioError.
        # side_effect raises on every call, so it doesn't matter which write
        # (silence or samples) hits the broken device first.
        fake_stream = MagicMock()
        fake_stream.write.side_effect = sd.PortAudioError("AUDCLNT_E_DEVICE_INVALIDATED")
        self.p._stream = fake_stream

        # os._exit MUST be mocked — otherwise it would kill the pytest
        # process from a non-main thread. We substitute it with a callable
        # that raises SystemExit, which lets the test thread unwind cleanly.
        with patch('kiwi_tts.pipeline.os._exit', side_effect=SystemExit(1)) as fake_exit:
            with self.assertRaises(SystemExit):
                self.p._play_loop()
            # The exit MUST be called with code 1 — that's what the server
            # looks for to distinguish a fatal audio error from a clean close.
            fake_exit.assert_called_with(1)
            # The first .write() call (lead-in silence) is what raised.
            self.assertGreaterEqual(fake_stream.write.call_count, 1)


class TestPipelineConstants(unittest.TestCase):
    """Pin the user-facing constants so a tweak to GAP_SECS or FRAME
    can't silently change the audio cadence."""

    def test_gap_secs_unchanged(self):
        self.assertEqual(_pipeline.GAP_SECS, 0.20)

    def test_frame_unchanged(self):
        self.assertEqual(_pipeline.FRAME, 4800)


class TestPipelineFxWiring(unittest.TestCase):
    """Pin the studio-chain wiring (eq, saturation, compress) so a
    signature/field mismatch at the pipeline boundary dies loudly in
    tests instead of killing the worker at startup."""

    def test_fx_namespace_has_studio_chain_attrs(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        for attr in ("eq", "saturation", "compress"):
            self.assertTrue(hasattr(p.fx, attr),
                            f"self.fx missing {attr!r} — apply_chain would fall back to 0")

    def test_studio_chain_defaults_match_voice_config(self):
        """Defaults must match VoiceConfig so a worker built with the
        baseline config produces the dry Amy reference output."""
        from kiwi_tts.config import VoiceConfig
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        cfg = VoiceConfig()
        self.assertEqual(p.fx.eq,         cfg.eq)
        self.assertEqual(p.fx.saturation, cfg.saturation)
        self.assertEqual(p.fx.compress,   cfg.compress)
        self.assertEqual(p.fx.eq,         0.0)
        self.assertEqual(p.fx.saturation, 0.0)
        self.assertEqual(p.fx.compress,   0.0)

    def test_studio_chain_stores_non_zero_kwargs(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0,
                                    eq=0.4, saturation=0.3, compress=0.2)
        self.assertEqual(p.fx.eq,         0.4)
        self.assertEqual(p.fx.saturation, 0.3)
        self.assertEqual(p.fx.compress,   0.2)

    def test_fx_namespace_has_saturation_drive(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        self.assertTrue(hasattr(p.fx, "saturation_drive"),
                        "self.fx missing 'saturation_drive'")

    def test_saturation_drive_default_matches_voice_config(self):
        from kiwi_tts.config import VoiceConfig
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        cfg = VoiceConfig()
        self.assertEqual(p.fx.saturation_drive, 3.0)
        self.assertEqual(p.fx.saturation_drive, cfg.saturation_drive)

    def test_saturation_drive_stores_non_default_kwarg(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0,
                                    saturation_drive=7.5)
        self.assertEqual(p.fx.saturation_drive, 7.5)

    def test_fx_namespace_has_freqshift_attrs(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        for attr in ("freqshift_mix", "freqshift_freq"):
            self.assertTrue(hasattr(p.fx, attr),
                            f"self.fx missing {attr!r} — apply_chain would fall back to 0")

    def test_freqshift_defaults_match_voice_config(self):
        """Defaults must match VoiceConfig so a worker built with the
        baseline config produces the dry Amy reference output."""
        from kiwi_tts.config import VoiceConfig
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        cfg = VoiceConfig()
        self.assertEqual(p.fx.freqshift_mix,  cfg.freqshift_mix)
        self.assertEqual(p.fx.freqshift_freq, cfg.freqshift_freq)
        self.assertEqual(p.fx.freqshift_mix,  0.0)
        self.assertEqual(p.fx.freqshift_freq, 500.0)

    def test_freqshift_stores_non_zero_kwargs(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0,
                                    freqshift_mix=0.3, freqshift_freq=750)
        self.assertEqual(p.fx.freqshift_mix,  0.3)
        self.assertEqual(p.fx.freqshift_freq, 750.0)

    def test_fx_namespace_has_ringmod_lfo_attrs(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        for attr in ("ringmod_lfo", "ringmod_lfo_depth"):
            self.assertTrue(hasattr(p.fx, attr),
                            f"self.fx missing {attr!r} — apply_chain would fall back to 0")

    def test_ringmod_lfo_defaults_match_voice_config(self):
        """Defaults must match VoiceConfig so a worker built with the
        baseline config produces the dry Amy reference output."""
        from kiwi_tts.config import VoiceConfig
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0)
        cfg = VoiceConfig()
        self.assertEqual(p.fx.ringmod_lfo,       cfg.ringmod_lfo)
        self.assertEqual(p.fx.ringmod_lfo_depth, cfg.ringmod_lfo_depth)
        self.assertEqual(p.fx.ringmod_lfo,       0.0)
        self.assertEqual(p.fx.ringmod_lfo_depth, 0.0)

    def test_ringmod_lfo_accepted(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0, ringmod_lfo=0.5)
        self.assertEqual(p.fx.ringmod_lfo, 0.5)

    def test_ringmod_lfo_depth_accepted(self):
        p = _pipeline.VoicePipeline(voice_name="test", tempo=1.0, ringmod_lfo_depth=350.0)
        self.assertEqual(p.fx.ringmod_lfo_depth, 350.0)


class TestPipelineUpdateFx(unittest.TestCase):
    """Hot-reload tests for VoicePipeline.update_fx. The method mutates the
    running config in place — it must NOT call preload() or reload the
    Piper model."""

    def setUp(self):
        # Build a pipeline without preload() (no model load, no audio stream).
        # We only test the in-place mutation logic.
        self.p = _pipeline.VoicePipeline(
            voice_name="test", tempo=1.05, pitch=1.0, volume=0.7,
            ringmod_mix=0.1, reverb_mix=0.2, eq=0.3,
        )
        # _length_scale is normally set in preload(); set a sentinel so we
        # can assert it gets recomputed on tempo changes.
        self.p._length_scale = 0.95

    def test_update_fx_changes_volume_in_place(self):
        ok, msg = self.p.update_fx("KIWI_VOL", "0.5")
        self.assertTrue(ok, msg)
        self.assertEqual(self.p.volume, 0.5)

    def test_update_fx_changes_ringmod_in_place(self):
        ok, msg = self.p.update_fx("KIWI_RINGMOD", "0.4")
        self.assertTrue(ok, msg)
        self.assertEqual(self.p.fx.ringmod_mix, 0.4)

    def test_update_fx_recomputes_length_scale_on_tempo(self):
        # KIWI_SPEED maps to self.tempo, which feeds into self._length_scale.
        before = self.p._length_scale
        ok, msg = self.p.update_fx("KIWI_SPEED", "1.5")
        self.assertTrue(ok, msg)
        self.assertEqual(self.p.tempo, 1.5)
        # Recomputed: 1.0 / ((1.5 * 1.05) / 1.0) = 1.0 / 1.575
        self.assertAlmostEqual(self.p._length_scale, 1.0 / 1.575, places=6)
        self.assertNotEqual(self.p._length_scale, before)

    def test_update_fx_rejects_invalid_value(self):
        # KIWI_RINGMOD is clamped to 0.0..1.0
        ok, msg = self.p.update_fx("KIWI_RINGMOD", "2.0")
        self.assertFalse(ok)
        # Pipeline state must NOT have changed on rejection.
        self.assertEqual(self.p.fx.ringmod_mix, 0.1)

    def test_update_fx_mirrors_to_fx_pitch_on_pitch_change(self):
        ok, msg = self.p.update_fx("KIWI_PITCH", "0.9")
        self.assertTrue(ok, msg)
        self.assertEqual(self.p.pitch, 0.9)
        # apply_chain uses self.fx.pitch, not self.pitch, so it must mirror.
        self.assertEqual(self.p.fx.pitch, 0.9)

    def test_update_fx_rejects_voice_key(self):
        # KIWI_VOICE requires a respawn; update_fx must reject it.
        ok, msg = self.p.update_fx("KIWI_VOICE", "en_GB-alan-medium")
        self.assertFalse(ok)

    def test_update_fx_rejects_unknown_key(self):
        ok, msg = self.p.update_fx("KIWI_BOGUS", "1.0")
        self.assertFalse(ok)

    def test_update_fx_changes_ringmod_lfo(self):
        ok, msg = self.p.update_fx("KIWI_RINGMOD_LFO", "0.5")
        self.assertTrue(ok, msg)
        self.assertEqual(self.p.fx.ringmod_lfo, 0.5)

    def test_update_fx_changes_ringmod_lfo_depth(self):
        ok, msg = self.p.update_fx("KIWI_RINGMOD_LFO_DEPTH", "350")
        self.assertTrue(ok, msg)
        self.assertEqual(self.p.fx.ringmod_lfo_depth, 350.0)

    def test_update_fx_rejects_out_of_range_lfo(self):
        ok, msg = self.p.update_fx("KIWI_RINGMOD_LFO", "11.0")
        self.assertFalse(ok)
        # Value must NOT have changed on rejection.
        self.assertEqual(self.p.fx.ringmod_lfo, 0.0)


class TestChunkedEffects(unittest.TestCase):
    """The post-synthesis effects used to call scipy.signal.lfilter and
    scipy.signal.hilbert on the full multi-second buffer — slow enough to
    cause a noticeable lag between Piper finishing synthesis and the first
    audio hitting the speaker. The chunked implementation processes in
    ~0.5s chunks (reverb) and ~0.2s chunks (freqshift) with state
    threaded across chunk boundaries, so the IIR tail is continuous and
    the Hilbert transform stays cheap on long buffers.

    These tests pin two things:
      * Bit-identicality for short buffers (single-chunk path = old path).
      * Speed + continuity for long buffers (multi-chunk path).
    """

    SR = 22050
    TIME_BUDGET_S = 1.0  # a 5-second buffer must process in well under this

    # ── Reverb ────────────────────────────────────────────────────────────

    def test_reverb_short_buffer_unchanged(self):
        """A 1-second buffer (≤ chunk size) must match the old single-call
        lfilter output to within float32 tolerance."""
        from kiwi_tts import effects
        rng = np.random.default_rng(123)
        x = (rng.standard_normal(self.SR).astype(np.float32) * 0.3)
        out = effects.reverb(x, self.SR, size_s=0.4, mix=0.4)
        # Recompute the "old" output by running lfilter directly on the
        # whole buffer with the same coefficients the new code uses.
        # We rebuild the same coefficient arrays and call the
        # single-shot lfilter, which is exactly what the old code did.
        from scipy.signal import lfilter
        sr = self.SR
        scale = sr / 44100.0
        comb_lengths = [int(round(L * scale))
                        for L in (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)]
        ap_lengths = [int(round(L * scale)) for L in (225, 556, 441, 341)]
        room_size = 0.4
        damp = 0.5
        ap_coeff = 0.5
        feedback = room_size * 0.96 + 0.05
        damp1 = damp * 0.4
        damp2 = 1.0 - damp1
        comb_out = np.zeros(self.SR, dtype=np.float32)
        for L in comb_lengths:
            a = np.zeros(L + 2, dtype=np.float32)
            a[0] = 1.0
            a[1] = -damp2
            a[L] = -feedback * damp1
            b = np.zeros(L + 2, dtype=np.float32)
            b[L] = 1.0
            b[L + 1] = -damp2
            comb_out = comb_out + lfilter(b, a, x)
        comb_out /= 8.0
        wet = comb_out
        for L in ap_lengths:
            a = np.zeros(L + 1, dtype=np.float32)
            a[0] = 1.0
            a[L] = -ap_coeff
            b = np.zeros(L + 1, dtype=np.float32)
            b[0] = -ap_coeff
            b[L] = 1.0
            wet = lfilter(b, a, wet)
        old_out = (x * (1.0 - 0.4) + wet * 0.4).astype(np.float32)
        np.testing.assert_allclose(out, old_out, atol=1e-5, rtol=1e-5)

    def test_reverb_long_buffer_runs_quickly(self):
        """A 5-second buffer must process well under 1 second."""
        from kiwi_tts import effects
        rng = np.random.default_rng(7)
        x = (rng.standard_normal(self.SR * 5).astype(np.float32) * 0.3)
        t0 = time.perf_counter()
        out = effects.reverb(x, self.SR, size_s=0.4, mix=0.4)
        elapsed = time.perf_counter() - t0
        self.assertEqual(out.shape, x.shape)
        self.assertLess(elapsed, self.TIME_BUDGET_S,
                        f"reverb on 5s buffer took {elapsed:.2f}s")

    def test_reverb_chunk_continuity(self):
        """A 2-second buffer's first 1 second must match the 1-second output
        — no click or zipper at the chunk boundary in the middle."""
        from kiwi_tts import effects
        rng = np.random.default_rng(99)
        # Single draw of 2 seconds so the first 1s is bit-identical to a
        # draw of 1 second from the same RNG with the same seed state.
        x_long = (rng.standard_normal(self.SR * 2).astype(np.float32) * 0.3)
        x_short = x_long[:self.SR].copy()
        out_short = effects.reverb(x_short, self.SR, size_s=0.4, mix=0.4)
        out_long = effects.reverb(x_long, self.SR, size_s=0.4, mix=0.4)
        # Allow a few ULPs of float32 rounding (the chunked path goes
        # through float64 zi state; the single-shot path uses float32
        # internally — they round to the same float32 except in the
        # last bit or two).
        np.testing.assert_allclose(out_long[:self.SR], out_short,
                                   atol=1e-5, rtol=1e-5,
                                   err_msg="chunk boundary corrupted the first 1s of output")

    # ── Freqshift ─────────────────────────────────────────────────────────

    def test_freqshift_short_buffer_unchanged(self):
        """A 1-second buffer must match the single-call hilbert output."""
        from kiwi_tts import effects
        from scipy.signal import hilbert
        rng = np.random.default_rng(2024)
        x = (rng.standard_normal(self.SR).astype(np.float32) * 0.3)
        out = effects.freqshift(x, self.SR, mix=0.4, freq=500.0)
        n = self.SR
        t = np.arange(n) / self.SR
        analytic = hilbert(x)
        shifted = np.real(analytic * np.exp(1j * 2 * np.pi * 500.0 * t))
        old_out = ((1.0 - 0.4) * x + 0.4 * shifted).astype(np.float32)
        np.testing.assert_allclose(out, old_out, atol=1e-5, rtol=1e-5)

    def test_freqshift_long_buffer_runs_quickly(self):
        """A 5-second buffer must process well under 1 second."""
        from kiwi_tts import effects
        rng = np.random.default_rng(2025)
        x = (rng.standard_normal(self.SR * 5).astype(np.float32) * 0.3)
        t0 = time.perf_counter()
        out = effects.freqshift(x, self.SR, mix=0.4, freq=500.0)
        elapsed = time.perf_counter() - t0
        self.assertEqual(out.shape, x.shape)
        self.assertLess(elapsed, self.TIME_BUDGET_S,
                        f"freqshift on 5s buffer took {elapsed:.2f}s")

    def test_perf_comparison(self):
        """Log the old vs new timing on a 5-second buffer for reverb and
        freqshift. The 'old' timing is the single-shot lfilter/hilbert
        call on the full buffer; the 'new' timing is the chunked
        implementation we ship. Useful for regression-spotting if
        performance ever drifts back up."""
        from scipy.signal import lfilter, hilbert
        sr = self.SR
        rng = np.random.default_rng(4242)
        x = (rng.standard_normal(sr * 5).astype(np.float32) * 0.3)
        # Build the reverb coefficient set (same as the test above).
        scale = sr / 44100.0
        comb_lengths = [int(round(L * scale))
                        for L in (1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617)]
        ap_lengths = [int(round(L * scale)) for L in (225, 556, 441, 341)]
        feedback = 0.4 * 0.96 + 0.05
        damp1 = 0.5 * 0.4
        damp2 = 1.0 - damp1
        g = 0.5

        def _old_reverb(x):
            n = len(x)
            comb_out = np.zeros(n, dtype=np.float32)
            for L in comb_lengths:
                a = np.zeros(L + 2, dtype=np.float32); a[0] = 1.0; a[1] = -damp2; a[L] = -feedback * damp1
                b = np.zeros(L + 2, dtype=np.float32); b[L] = 1.0; b[L + 1] = -damp2
                comb_out += lfilter(b, a, x)
            comb_out /= 8.0
            wet = comb_out
            for L in ap_lengths:
                a = np.zeros(L + 1, dtype=np.float32); a[0] = 1.0; a[L] = -g
                b = np.zeros(L + 1, dtype=np.float32); b[0] = -g; b[L] = 1.0
                wet = lfilter(b, a, wet)
            return (x * 0.6 + wet * 0.4).astype(np.float32)

        from kiwi_tts import effects

        def _old_freqshift(x):
            n = len(x)
            t = np.arange(n) / sr
            analytic = hilbert(x)
            shifted = np.real(analytic * np.exp(1j * 2 * np.pi * 500.0 * t))
            return (0.6 * x + 0.4 * shifted).astype(np.float32)

        # Warm up — first call to lfilter allocates buffers.
        _ = _old_reverb(x[:self.SR])
        _ = effects.reverb(x[:self.SR], sr, size_s=0.4, mix=0.4)
        _ = _old_freqshift(x[:self.SR])
        _ = effects.freqshift(x[:self.SR], sr, mix=0.4, freq=500.0)

        # Reverb timings.
        t0 = time.perf_counter(); _ = _old_reverb(x); t_old_rev = time.perf_counter() - t0
        t0 = time.perf_counter(); _ = effects.reverb(x, sr, size_s=0.4, mix=0.4); t_new_rev = time.perf_counter() - t0
        # Freqshift timings.
        t0 = time.perf_counter(); _ = _old_freqshift(x); t_old_fs = time.perf_counter() - t0
        t0 = time.perf_counter(); _ = effects.freqshift(x, sr, mix=0.4, freq=500.0); t_new_fs = time.perf_counter() - t0

        speedup_rev = t_old_rev / t_new_rev if t_new_rev > 0 else float("inf")
        speedup_fs  = t_old_fs  / t_new_fs  if t_new_fs  > 0 else float("inf")
        print(f"\n[perf] reverb  5s: old={t_old_rev*1000:.0f}ms  new={t_new_rev*1000:.0f}ms  "
              f"({speedup_rev:.1f}x)")
        print(f"[perf] freqsh  5s: old={t_old_fs*1000:.0f}ms  new={t_new_fs*1000:.0f}ms  "
              f"({speedup_fs:.1f}x)")
        # Both must finish under the time budget; perf is informational.
        self.assertLess(t_new_rev, self.TIME_BUDGET_S)
        self.assertLess(t_new_fs,  self.TIME_BUDGET_S)


class TestRingmodLfo(unittest.TestCase):
    """The ringmod LFO is a parameter of ringmod (not a new effect stage).
    Critical constraint: with `lfo=0` and `lfo_depth=0` (the defaults) the
    output must be bit-identical to the pre-LFO implementation. The
    LFO-off short-circuit to passthrough when `mix=0` must also hold."""

    SR = 22050

    def test_ringmod_lfo_off_matches_baseline(self):
        """lfo=0, lfo_depth=0 must produce the EXACT same output as the
        original two-arg ringmod (carrier = sin(2π*freq*t))."""
        from kiwi_tts import effects
        rng = np.random.default_rng(7)
        n = int(self.SR * 0.5)
        x = (rng.standard_normal(n).astype(np.float32) * 0.3)
        sr = self.SR
        freq, mix = 500.0, 0.4
        # New path with LFO off.
        out = effects.ringmod(x, sr, freq=freq, mix=mix, lfo=0, lfo_depth=0)
        # Legacy baseline: explicit carrier sin(2π*freq*t), then the same
        # dry/wet blend as the original implementation.
        t = np.arange(n) / sr
        carrier = np.sin(2 * np.pi * freq * t).astype(np.float32)
        baseline = (x * (1.0 - mix) + x * carrier * mix).astype(np.float32)
        np.testing.assert_allclose(out, baseline, atol=1e-5, rtol=1e-5)

    def test_ringmod_lfo_changes_output(self):
        """With lfo>0 and lfo_depth>0 the output must differ from the
        no-LFO baseline by a clearly audible amount (max abs diff > 0.01)."""
        from kiwi_tts import effects
        rng = np.random.default_rng(7)
        n = int(self.SR * 0.5)
        x = (rng.standard_normal(n).astype(np.float32) * 0.3)
        sr = self.SR
        freq, mix = 500.0, 0.4
        out_lfo = effects.ringmod(x, sr, freq=freq, mix=mix, lfo=0.5, lfo_depth=200)
        out_no  = effects.ringmod(x, sr, freq=freq, mix=mix, lfo=0,   lfo_depth=0)
        diff = float(np.max(np.abs(out_lfo - out_no)))
        self.assertGreater(diff, 0.01,
                           f"lfo=0.5 depth=200 changed output by only {diff}, expected audible wobble")

    def test_ringmod_lfo_off_short_circuits_to_passthrough_when_mix_zero(self):
        """With mix=0 the function early-returns `samples` UNCHANGED,
        regardless of lfo settings. The LFO must NOT affect the early-return
        path."""
        from kiwi_tts import effects
        rng = np.random.default_rng(11)
        n = int(self.SR * 0.25)
        x = (rng.standard_normal(n).astype(np.float32) * 0.3)
        # mix=0, LFO on — must be bit-identical passthrough.
        out = effects.ringmod(x, self.SR, freq=500, mix=0.0, lfo=5.0, lfo_depth=200.0)
        np.testing.assert_array_equal(out, x)


if __name__ == "__main__":
    unittest.main()
