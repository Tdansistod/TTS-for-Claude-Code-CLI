"""
kiwi_tts.config — VoiceConfig is the single source of truth for every tunable.

Used by:
  tts-server.py: builds one at startup, mutates it on SET, passes kwargs to
                 Speaker.spawn_worker(). The worker is killed + respawned to
                 pick up the new config.
  piper_worker.py: builds one from argv at startup, hands it to VoicePipeline.

Adding a new tunable = add a field here + (optionally) a branch in
effects.apply_chain. No more env-var reads scattered across the worker.
"""
import os
from dataclasses import dataclass, fields, asdict


# Env-var name ↔ field name map. Single source of truth for which env vars
# the server can SET on the fly.
ENV_KEYS = {
    "KIWI_VOICE":         "voice",
    "KIWI_SPEED":         "speed",
    "KIWI_PITCH":         "pitch",
    "KIWI_VOL":           "volume",
    "KIWI_RINGMOD":       "ringmod_mix",
    "KIWI_RINGMOD_FREQ":  "ringmod_freq",
    "KIWI_RINGMOD_LFO":      "ringmod_lfo",
    "KIWI_RINGMOD_LFO_DEPTH":"ringmod_lfo_depth",
    "KIWI_REVERB":        "reverb_mix",
    "KIWI_REVERB_SIZE":   "reverb_size",
    "KIWI_BITCRUSH":      "bitcrush_bits",
    "KIWI_EQ":            "eq",
    "KIWI_SATURATION":    "saturation",
    "KIWI_COMPRESS":      "compress",
    "KIWI_SATURATION_DRIVE": "saturation_drive",
    "KIWI_FREQSHIFT": "freqshift_mix",
    "KIWI_FREQSHIFT_FREQ": "freqshift_freq",
}


@dataclass
class VoiceConfig:
    voice:         str   = "en_US-amy-medium"   # Piper voice filename (no .onnx)
    speed:         float = 1.05                  # tempo multiplier
    pitch:         float = 1.0                   # pitch multiplier
    volume:        float = 0.7
    device:        str   = "headphones"
    prefer_wasapi: bool  = True
    ringmod_mix:   float = 0.0
    ringmod_freq:  float = 80.0
    ringmod_lfo:   float = 0.0                 # 0..10, LFO rate Hz (0 = off)
    ringmod_lfo_depth: float = 0.0             # 0..1000, LFO depth Hz of carrier sweep (0 = off)
    reverb_mix:    float = 0.0
    reverb_size:   float = 0.05
    bitcrush_bits: int   = 16                    # 16+ = off
    eq:            float = 0.0                   # 0..1, EQ strength (front of chain)
    saturation:    float = 0.0                   # 0..1, tanh saturation mix
    compress:      float = 0.0                   # 0..1, compressor mix
    saturation_drive: float = 3.0                # tanh drive, 1..20
    freqshift_mix: float = 0.0                   # 0..1, single-sideband ringmod (freq shifter) mix
    freqshift_freq: float = 500.0               # 1..2000, shift in Hz (positive = up)

    # ── construction ────────────────────────────────────────────────────────

    @classmethod
    def from_env(cls):
        """Build a config by reading KIWI_* env vars (server side)."""
        return cls(
            voice         = os.environ.get("KIWI_VOICE",        cls.voice),
            speed         = _as_float(os.environ.get("KIWI_SPEED"),         cls.speed),
            pitch         = _as_float(os.environ.get("KIWI_PITCH"),         cls.pitch),
            volume        = _as_float(os.environ.get("KIWI_VOL"),           cls.volume),
            device        = os.environ.get("KIWI_DEVICE",       "headphones"),
            ringmod_mix   = _as_float(os.environ.get("KIWI_RINGMOD"),       cls.ringmod_mix),
            ringmod_freq  = _as_float(os.environ.get("KIWI_RINGMOD_FREQ"),  cls.ringmod_freq),
            ringmod_lfo      = _as_float(os.environ.get("KIWI_RINGMOD_LFO"),       cls.ringmod_lfo),
            ringmod_lfo_depth= _as_float(os.environ.get("KIWI_RINGMOD_LFO_DEPTH"), cls.ringmod_lfo_depth),
            reverb_mix    = _as_float(os.environ.get("KIWI_REVERB"),        cls.reverb_mix),
            reverb_size   = _as_float(os.environ.get("KIWI_REVERB_SIZE"),   cls.reverb_size),
            bitcrush_bits = _as_int(  os.environ.get("KIWI_BITCRUSH"),       cls.bitcrush_bits),
            eq            = _as_float(os.environ.get("KIWI_EQ"),            cls.eq),
            saturation    = _as_float(os.environ.get("KIWI_SATURATION"),    cls.saturation),
            compress      = _as_float(os.environ.get("KIWI_COMPRESS"),      cls.compress),
            saturation_drive = _as_float(os.environ.get("KIWI_SATURATION_DRIVE"), cls.saturation_drive),
            freqshift_mix  = _as_float(os.environ.get("KIWI_FREQSHIFT"),       cls.freqshift_mix),
            freqshift_freq = _as_float(os.environ.get("KIWI_FREQSHIFT_FREQ"),  cls.freqshift_freq),
        )

    @classmethod
    def from_argv(cls, argv):
        """Build a config from a worker's argv (worker side)."""
        def _at(i, default):
            return argv[i] if len(argv) > i else default
        return cls(
            voice  = _at(0, cls.voice),
            speed  = _as_float(_at(1, None), cls.speed),
            pitch  = _as_float(_at(2, None), cls.pitch),
            volume = _as_float(_at(4, None), cls.volume),
            device = _at(3, None) or "headphones",
        )

    # ── mutation ────────────────────────────────────────────────────────────

    def to_argv(self):
        """Serialize the config to a list of strings the worker can consume."""
        return [self.voice, str(self.speed), str(self.pitch),
                self.device, str(self.volume)]

    def to_pipeline_kwargs(self):
        """Return a kwargs dict that VoicePipeline.__init__ understands.
        Maps our field names to the pipeline's kwarg names and drops fields
        the pipeline doesn't take (e.g. prefer_wasapi is an audio-module
        concern, not a pipeline concern)."""
        d = asdict(self)
        d["voice_name"] = d.pop("voice")
        d["tempo"]      = d.pop("speed")
        d.pop("prefer_wasapi", None)  # audio module handles this
        return d

    def update(self, key: str, value):
        """Update one field by env-var name (e.g. 'KIWI_RINGMOD' = '0.3').
        Validates / clamps. Returns (ok, message). Does NOT raise on bad
        input — the SET command should log and continue, not crash."""
        field = ENV_KEYS.get(key)
        if field is None:
            return False, f"unknown key {key!r}"
        fld = next(f for f in fields(self) if f.name == field)
        try:
            if fld.type is int or fld.type == int:
                coerced = int(value)
            elif fld.type is bool or fld.type == bool:
                coerced = value.lower() in ("1", "true", "yes", "on")
            elif fld.type is float or fld.type == float:
                coerced = float(value)
            else:
                coerced = str(value)
        except (TypeError, ValueError) as e:
            return False, f"bad value for {key}: {e}"
        # Clamp numerics to sane ranges so a SET can't break the worker.
        if field in ("speed", "pitch") and not (0.25 <= coerced <= 4.0):
            return False, f"{key}={value} out of range (0.25..4.0)"
        if field == "volume" and not (0.0 <= coerced <= 2.0):
            return False, f"{key}={value} out of range (0.0..2.0)"
        if field in ("ringmod_mix", "reverb_mix", "eq", "saturation", "compress") and not (0.0 <= coerced <= 1.0):
            return False, f"{key}={value} out of range (0.0..1.0)"
        if field == "freqshift_mix" and not (0.0 <= coerced <= 1.0):
            return False, f"{key}={value} out of range (0.0..1.0)"
        if field == "reverb_size" and not (0.0 <= coerced <= 1.0):
            return False, f"{key}={value} out of range (0.0..1.0)"
        if field == "ringmod_freq" and not (1.0 <= coerced <= 2000.0):
            return False, f"{key}={value} out of range (1..2000)"
        if field == "ringmod_lfo" and not (0.0 <= coerced <= 10.0):
            return False, f"{key}={value} out of range (0.0..10.0)"
        if field == "ringmod_lfo_depth" and not (0.0 <= coerced <= 1000.0):
            return False, f"{key}={value} out of range (0.0..1000.0)"
        if field == "freqshift_freq" and not (1.0 <= coerced <= 2000.0):
            return False, f"{key}={value} out of range (1..2000)"
        if field == "bitcrush_bits" and not (1 <= coerced <= 24):
            return False, f"{key}={value} out of range (1..24)"
        if field == "saturation_drive" and not (1.0 <= coerced <= 20.0):
            return False, f"{key}={value} out of range (1.0..20.0)"
        setattr(self, field, coerced)
        # Mirror to the live environment so any process reading env sees it.
        os.environ[key] = str(value)
        return True, f"{key}={value}"


def _as_float(value, default):
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value, default):
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
