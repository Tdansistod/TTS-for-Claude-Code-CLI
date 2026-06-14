"""
persistence tests — JSON sidecar for VoiceConfig.

Covers the contract from the brief:
  - round-trip (save then load returns the same dict)
  - missing file → {} (no exception)
  - corrupt file → {} + warning logged
  - load filters unknown keys to ENV_KEYS
  - save filters unrelated env keys to ENV_KEYS
  - save is atomic (no .tmp left over)
  - save overwrites existing files
"""
import json
import logging
import os
import tempfile
import unittest
from unittest.mock import patch

from kiwi_tts.config import ENV_KEYS
from kiwi_tts.persistence import load_persisted_config, save_persisted_config


class TestPersistenceRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "voice-config.json")
            env = {"KIWI_SPEED": "1.2", "KIWI_PITCH": "0.95", "KIWI_VOL": "0.7"}
            save_persisted_config(path, env)
            loaded = load_persisted_config(path)
            self.assertEqual(loaded, env)

    def test_save_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "voice-config.json")
            save_persisted_config(path, {"KIWI_SPEED": "1.2"})
            save_persisted_config(path, {"KIWI_SPEED": "1.4"})
            loaded = load_persisted_config(path)
            self.assertEqual(loaded, {"KIWI_SPEED": "1.4"})


class TestPersistenceLoadFailures(unittest.TestCase):
    def test_load_missing_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "does-not-exist.json")
            result = load_persisted_config(path)
            self.assertEqual(result, {})

    def test_load_corrupt_file_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "voice-config.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("this is not json {{{")
            with self.assertLogs("kiwi_tts.persistence", level="WARNING") as cm:
                result = load_persisted_config(path)
            self.assertEqual(result, {})
            # Sanity: the warning actually came from our logger.
            self.assertTrue(any("persisted config" in m for m in cm.output))

    def test_load_non_object_returns_empty(self):
        """A valid JSON file that isn't a dict (e.g. a list or a number)
        must not crash — just warn and return {}."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "voice-config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump([1, 2, 3], f)
            with self.assertLogs("kiwi_tts.persistence", level="WARNING"):
                result = load_persisted_config(path)
            self.assertEqual(result, {})


class TestPersistenceFiltering(unittest.TestCase):
    def test_load_filters_unknown_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "voice-config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"KIWI_SPEED": "1.2", "BOGUS_VAR": "x", "PATH": "C:\\Windows"}, f)
            loaded = load_persisted_config(path)
            self.assertEqual(loaded, {"KIWI_SPEED": "1.2"})

    def test_save_filters_unrelated_env_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "voice-config.json")
            # Don't clear=True so we don't nuke PATH during the patch — we
            # just want to verify the file contains ONLY KIWI_* keys.
            with patch.dict(os.environ,
                            {"KIWI_SPEED": "1.2", "PATH": "C:\\Windows", "USER": "Lautaro"},
                            clear=False):
                save_persisted_config(path, dict(os.environ))
            with open(path, "r", encoding="utf-8") as f:
                written = json.load(f)
            for k in written:
                self.assertIn(k, ENV_KEYS, f"{k} is not a KIWI_* env var")
            self.assertIn("KIWI_SPEED", written)
            self.assertNotIn("PATH", written)
            self.assertNotIn("USER", written)


class TestPersistenceAtomicity(unittest.TestCase):
    def test_save_atomic_no_temp_left(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "voice-config.json")
            save_persisted_config(path, {"KIWI_SPEED": "1.2"})
            self.assertTrue(os.path.exists(path))
            # No .tmp should be left in the same dir.
            leftovers = [n for n in os.listdir(d) if n.endswith(".tmp")]
            self.assertEqual(leftovers, [], f"temp files left behind: {leftovers}")


if __name__ == "__main__":
    unittest.main()
