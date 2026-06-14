"""
kiwi_tts.persistence — JSON-file sidecar for VoiceConfig.

VoiceConfig stays the single source of truth in process memory. This module
is a load/save sidecar: on boot we read a JSON file (if any) and inject
matching keys into os.environ so VoiceConfig.from_env() picks them up; on a
successful SET we write the live env back to the file so config survives a
restart.

Design notes:
  - Both functions are crash-proof: a corrupt or unreadable file is a warning,
    not a fatal error. The server should always come up.
  - Both functions filter to ENV_KEYS — anything else in the file or in the
    passed env dict is silently dropped.
  - save_persisted_config writes atomically: tmp + os.replace, so a crash
    mid-write can't leave a half-written voice-config.json.
  - No shared mutable state — safe to call from the main thread and from a
    pipe handler thread.
"""
import json
import logging
import os

from kiwi_tts.config import ENV_KEYS

logger = logging.getLogger("kiwi_tts.persistence")


def load_persisted_config(path):
    """Read the JSON config file at `path` and return a dict of env-var-name
    → stringified-value, restricted to keys in ENV_KEYS. Returns {} on any
    failure (missing file, bad JSON, permission error)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        logger.debug(f"no persisted config at {path!r}")
        return {}
    except (OSError, json.JSONDecodeError, ValueError) as e:
        logger.warning(f"failed to load persisted config at {path!r}: {e}")
        return {}
    except Exception as e:  # last-resort guard — never let persistence crash boot
        logger.warning(f"unexpected error loading persisted config at {path!r}: {e}")
        return {}

    if not isinstance(raw, dict):
        logger.warning(f"persisted config at {path!r} is not a JSON object — ignoring")
        return {}

    # Filter to known keys only; stringify values defensively.
    out = {}
    for k, v in raw.items():
        if k in ENV_KEYS and v is not None:
            out[k] = str(v)
    return out


def save_persisted_config(path, env_dict):
    """Write a JSON snapshot of KIWI_* env vars to `path` atomically. Returns
    None on success or on a soft failure (disk full, permission error, etc.)
    — persistence is a best-effort sidecar and must never crash the server."""
    try:
        # Filter to KIWI_* keys so unrelated env never leaks into the file.
        filtered = {k: str(env_dict[k]) for k in ENV_KEYS if k in env_dict and env_dict[k] is not None}
        # Ensure the target dir exists (it does — THIS_DIR — but be defensive).
        target_dir = os.path.dirname(path) or "."
        tmp_path = os.path.join(target_dir, f".{os.path.basename(path)}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(filtered, f, indent=2, sort_keys=True)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                # fsync isn't guaranteed on every filesystem — best-effort.
                pass
        os.replace(tmp_path, path)
    except (OSError, TypeError, ValueError) as e:
        logger.warning(f"failed to save persisted config to {path!r}: {e}")
        # Best-effort cleanup of an orphan temp file.
        try:
            if "tmp_path" in locals() and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return None
    except Exception as e:  # last-resort guard
        logger.warning(f"unexpected error saving persisted config to {path!r}: {e}")
        return None
    return None
