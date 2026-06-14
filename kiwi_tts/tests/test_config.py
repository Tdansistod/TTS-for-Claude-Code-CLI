"""
VoiceConfig tests — every SET command goes through VoiceConfig.update(),
so the validation/clamping logic is the guard rail that keeps bad input
from crashing the worker. These tests pin down:
  - default values (so a regression in defaults surfaces immediately)
  - env/argv parsing (so a renamed env var or arg index breaks loudly)
  - update() rejection of out-of-range values
  - update() rejection of bad types
  - update() mirroring the new value into os.environ (so the next worker
    spawn reads the same value)
"""
import os
import unittest

from kiwi_tts.config import ENV_KEYS, VoiceConfig


class TestVoiceConfigDefaults(unittest.TestCase):
    """The defaults ARE the 'amazing' baseline. Pin them down so a tweak
    to the dataclass can't silently change the voice."""

    def test_defaults_match_amazing_baseline(self):
        cfg = VoiceConfig()
        self.assertEqual(cfg.voice, "en_US-amy-medium")
        self.assertEqual(cfg.speed, 1.05)
        self.assertEqual(cfg.pitch, 1.0)
        self.assertEqual(cfg.volume, 0.7)
        self.assertEqual(cfg.device, "headphones")
        self.assertTrue(cfg.prefer_wasapi)
        # All effects off — the current "amazing" sound.
        self.assertEqual(cfg.ringmod_mix, 0.0)
        self.assertEqual(cfg.reverb_mix, 0.0)
        self.assertEqual(cfg.bitcrush_bits, 16)
        # Studio processing off by default.
        self.assertEqual(cfg.eq, 0.0)
        self.assertEqual(cfg.saturation, 0.0)
        self.assertEqual(cfg.compress, 0.0)
        self.assertEqual(cfg.saturation_drive, 3.0)

    def test_defaults_freqshift_off(self):
        cfg = VoiceConfig()
        self.assertEqual(cfg.freqshift_mix, 0.0)
        self.assertEqual(cfg.freqshift_freq, 500.0)

    def test_defaults_lfo_off(self):
        """The ringmod LFO is off by default — its defaults must be 0.0 so
        the baseline audio output is bit-identical to the pre-LFO build."""
        cfg = VoiceConfig()
        self.assertEqual(cfg.ringmod_lfo, 0.0)
        self.assertEqual(cfg.ringmod_lfo_depth, 0.0)

    def test_env_keys_covers_all_public_tunables(self):
        """Every public tunable has a KIWI_* env var. If you add a field,
        this test will fail and force you to add the env mapping."""
        for fld in ("voice", "speed", "pitch", "volume",
                    "ringmod_mix", "ringmod_freq",
                    "ringmod_lfo", "ringmod_lfo_depth",
                    "reverb_mix", "reverb_size", "bitcrush_bits",
                    "eq", "saturation", "compress", "saturation_drive",
                    "freqshift_mix", "freqshift_freq"):
            self.assertIn(fld, ENV_KEYS.values(), f"{fld} has no KIWI_* env var")


class TestVoiceConfigFromEnv(unittest.TestCase):
    """Server side: build a config from KIWI_* env vars."""

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ENV_KEYS}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_from_env_uses_defaults_when_unset(self):
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        cfg = VoiceConfig.from_env()
        self.assertEqual(cfg.voice, VoiceConfig.voice)
        self.assertEqual(cfg.speed, VoiceConfig.speed)

    def test_from_env_reads_each_var(self):
        os.environ["KIWI_VOICE"]     = "en_US-ryan-high"
        os.environ["KIWI_SPEED"]     = "1.2"
        os.environ["KIWI_RINGMOD"]   = "0.3"
        os.environ["KIWI_BITCRUSH"]  = "8"
        cfg = VoiceConfig.from_env()
        self.assertEqual(cfg.voice, "en_US-ryan-high")
        self.assertEqual(cfg.speed, 1.2)
        self.assertEqual(cfg.ringmod_mix, 0.3)
        self.assertEqual(cfg.bitcrush_bits, 8)

    def test_from_env_ignores_garbage_values(self):
        os.environ["KIWI_SPEED"] = "banana"
        cfg = VoiceConfig.from_env()
        self.assertEqual(cfg.speed, VoiceConfig.speed)  # fell back to default


class TestVoiceConfigFromArgv(unittest.TestCase):
    """Worker side: build a config from the worker's argv.
    Order: voice speed pitch device volume."""

    def test_from_argv_positional_order(self):
        cfg = VoiceConfig.from_argv(["en_US-amy-medium", "1.10", "0.95", "headphones", "0.6"])
        self.assertEqual(cfg.voice, "en_US-amy-medium")
        self.assertEqual(cfg.speed, 1.10)
        self.assertEqual(cfg.pitch, 0.95)
        self.assertEqual(cfg.device, "headphones")
        self.assertEqual(cfg.volume, 0.6)

    def test_from_argv_defaults_when_short(self):
        cfg = VoiceConfig.from_argv([])
        self.assertEqual(cfg.voice, VoiceConfig.voice)
        self.assertEqual(cfg.speed, VoiceConfig.speed)

    def test_to_argv_round_trip(self):
        original = VoiceConfig(voice="en_US-amy-medium", speed=1.15,
                               pitch=1.0, device="headphones", volume=0.7)
        argv = original.to_argv()
        restored = VoiceConfig.from_argv(argv)
        self.assertEqual(restored.voice, original.voice)
        self.assertEqual(restored.speed, original.speed)
        self.assertEqual(restored.pitch, original.pitch)
        self.assertEqual(restored.device, original.device)
        self.assertEqual(restored.volume, original.volume)


class TestVoiceConfigUpdate(unittest.TestCase):
    """SET\tKEY=VALUE goes through update(). It must NEVER raise — bad
    values get logged and rejected, the worker keeps running."""

    def setUp(self):
        self.cfg = VoiceConfig()

    def test_update_valid_value(self):
        ok, msg = self.cfg.update("KIWI_SPEED", "1.20")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.speed, 1.20)
        self.assertIn("KIWI_SPEED=1.20", msg)

    def test_update_unknown_key_rejected(self):
        ok, msg = self.cfg.update("KIWI_BOGUS", "1.0")
        self.assertFalse(ok)
        self.assertIn("unknown", msg)

    def test_update_garbage_float_rejected(self):
        ok, msg = self.cfg.update("KIWI_SPEED", "banana")
        self.assertFalse(ok)
        self.assertIn("bad value", msg)
        # Value must be unchanged after a rejected update.
        self.assertEqual(self.cfg.speed, VoiceConfig.speed)

    def test_update_out_of_range_speed_rejected(self):
        ok, _ = self.cfg.update("KIWI_SPEED", "10.0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_SPEED", "0.1")
        self.assertFalse(ok)

    def test_update_out_of_range_mix_rejected(self):
        ok, _ = self.cfg.update("KIWI_RINGMOD", "2.0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_RINGMOD", "-0.1")
        self.assertFalse(ok)

    def test_update_out_of_range_eq_rejected(self):
        ok, _ = self.cfg.update("KIWI_EQ", "2.0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_EQ", "-0.1")
        self.assertFalse(ok)

    def test_update_out_of_range_saturation_rejected(self):
        ok, _ = self.cfg.update("KIWI_SATURATION", "1.5")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_SATURATION", "-0.5")
        self.assertFalse(ok)

    def test_update_out_of_range_compress_rejected(self):
        ok, _ = self.cfg.update("KIWI_COMPRESS", "2.0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_COMPRESS", "-0.1")
        self.assertFalse(ok)

    def test_update_valid_eq_accepted(self):
        ok, msg = self.cfg.update("KIWI_EQ", "0.5")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.eq, 0.5)
        self.assertEqual(os.environ["KIWI_EQ"], "0.5")
        self.assertIn("KIWI_EQ=0.5", msg)

    def test_update_valid_saturation_accepted(self):
        ok, msg = self.cfg.update("KIWI_SATURATION", "0.25")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.saturation, 0.25)
        self.assertEqual(os.environ["KIWI_SATURATION"], "0.25")
        self.assertIn("KIWI_SATURATION=0.25", msg)

    def test_update_valid_compress_accepted(self):
        ok, msg = self.cfg.update("KIWI_COMPRESS", "0.75")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.compress, 0.75)
        self.assertEqual(os.environ["KIWI_COMPRESS"], "0.75")
        self.assertIn("KIWI_COMPRESS=0.75", msg)

    def test_update_out_of_range_bitcrush_rejected(self):
        ok, _ = self.cfg.update("KIWI_BITCRUSH", "0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_BITCRUSH", "32")
        self.assertFalse(ok)

    def test_update_mirrors_to_environ(self):
        """After a SET, the next worker spawn (which reads env) should see
        the same value. This is what makes 'SET then send text' work."""
        self.cfg.update("KIWI_REVERB", "0.25")
        self.assertEqual(os.environ.get("KIWI_REVERB"), "0.25")

    def test_update_does_not_raise_on_anything(self):
        """The contract: update() must always return (ok, msg), never raise.
        The SET dispatcher depends on this to keep the worker alive."""
        for value in ("", " ", "∞", "\x00", "0", "-1", "1e100"):
            try:
                self.cfg.update("KIWI_SPEED", value)
            except Exception as e:
                self.fail(f"update() raised on {value!r}: {e}")

    def test_update_out_of_range_saturation_drive_rejected(self):
        ok, _ = self.cfg.update("KIWI_SATURATION_DRIVE", "0.5")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_SATURATION_DRIVE", "25.0")
        self.assertFalse(ok)

    def test_update_valid_saturation_drive_accepted(self):
        ok, msg = self.cfg.update("KIWI_SATURATION_DRIVE", "5.0")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.saturation_drive, 5.0)
        self.assertEqual(os.environ["KIWI_SATURATION_DRIVE"], "5.0")
        self.assertIn("KIWI_SATURATION_DRIVE=5.0", msg)

    def test_update_out_of_range_freqshift_mix_rejected(self):
        ok, _ = self.cfg.update("KIWI_FREQSHIFT", "2.0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_FREQSHIFT", "-0.1")
        self.assertFalse(ok)

    def test_update_out_of_range_freqshift_freq_rejected(self):
        ok, _ = self.cfg.update("KIWI_FREQSHIFT_FREQ", "0.5")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_FREQSHIFT_FREQ", "2500.0")
        self.assertFalse(ok)

    def test_update_valid_freqshift_mix_accepted(self):
        ok, msg = self.cfg.update("KIWI_FREQSHIFT", "0.3")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.freqshift_mix, 0.3)
        self.assertEqual(os.environ["KIWI_FREQSHIFT"], "0.3")
        self.assertIn("KIWI_FREQSHIFT=0.3", msg)

    def test_update_valid_freqshift_freq_accepted(self):
        ok, msg = self.cfg.update("KIWI_FREQSHIFT_FREQ", "750")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.freqshift_freq, 750.0)
        self.assertEqual(os.environ["KIWI_FREQSHIFT_FREQ"], "750")
        self.assertIn("KIWI_FREQSHIFT_FREQ=750", msg)

    def test_update_out_of_range_lfo_rejected(self):
        ok, _ = self.cfg.update("KIWI_RINGMOD_LFO", "11.0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_RINGMOD_LFO", "-0.1")
        self.assertFalse(ok)

    def test_update_out_of_range_lfo_depth_rejected(self):
        ok, _ = self.cfg.update("KIWI_RINGMOD_LFO_DEPTH", "1001.0")
        self.assertFalse(ok)
        ok, _ = self.cfg.update("KIWI_RINGMOD_LFO_DEPTH", "-1.0")
        self.assertFalse(ok)

    def test_update_valid_lfo_accepted(self):
        ok, msg = self.cfg.update("KIWI_RINGMOD_LFO", "0.5")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.ringmod_lfo, 0.5)
        self.assertEqual(os.environ["KIWI_RINGMOD_LFO"], "0.5")
        self.assertIn("KIWI_RINGMOD_LFO=0.5", msg)

    def test_update_valid_lfo_depth_accepted(self):
        ok, msg = self.cfg.update("KIWI_RINGMOD_LFO_DEPTH", "350.0")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.ringmod_lfo_depth, 350.0)
        self.assertEqual(os.environ["KIWI_RINGMOD_LFO_DEPTH"], "350.0")
        self.assertIn("KIWI_RINGMOD_LFO_DEPTH=350.0", msg)

    def test_update_saturation_drive_boundary_values(self):
        # 1.0 and 20.0 are the inclusive bounds.
        ok, _ = self.cfg.update("KIWI_SATURATION_DRIVE", "1.0")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.saturation_drive, 1.0)
        ok, _ = self.cfg.update("KIWI_SATURATION_DRIVE", "20.0")
        self.assertTrue(ok)
        self.assertEqual(self.cfg.saturation_drive, 20.0)


class TestVoiceConfigToPipelineKwargs(unittest.TestCase):
    """The VoicePipeline constructor takes a different kwarg name from the
    config field (voice vs voice_name, speed vs tempo). Pin the mapping."""

    def test_to_pipeline_kwargs_renames(self):
        cfg = VoiceConfig(voice="en_US-amy-medium", speed=1.10)
        kw = cfg.to_pipeline_kwargs()
        self.assertEqual(kw["voice_name"], "en_US-amy-medium")
        self.assertEqual(kw["tempo"], 1.10)
        self.assertNotIn("voice", kw)
        self.assertNotIn("speed", kw)

    def test_to_pipeline_kwargs_drops_audio_module_concerns(self):
        cfg = VoiceConfig()
        kw = cfg.to_pipeline_kwargs()
        # prefer_wasapi is an audio.py concern, not a pipeline concern.
        self.assertNotIn("prefer_wasapi", kw)


if __name__ == "__main__":
    unittest.main()
