"""
piper_worker.py — thin stdin-protocol shell around VoicePipeline.

The model, effects, resample, audio, and threading all live in kiwi_tts/.
This file just:
  1. Reads argv into a VoiceConfig
  2. Constructs the pipeline and calls preload()
  3. Reads stdin lines and dispatches: STOP → barge_in, SET → hot-reload,
     plain text → speak
  4. On EOF, calls close() and exits cleanly

Wire protocol:
  stdin:  one line per command, newline-terminated
          plain text         → speak it
          "\x00STOP"         → cancel current speech + drop queue (barge-in)
          "SET\tKEY=VALUE"   → hot-reload a tunable on the running pipeline
                               (key is the KIWI_* env name; response is
                               "SET ok: ..." or "SET rejected: ...")
  stdout: "ready" once the model is warm, "speaking" + "done" per utterance
"""
import sys

from kiwi_tts.config import VoiceConfig
from kiwi_tts.pipeline import STOP, VoicePipeline

SET_PREFIX = "SET\t"


def main() -> None:
    cfg = VoiceConfig.from_argv(sys.argv[1:])
    # Apply env-overridable effect knobs (these aren't in argv, only env).
    import os
    cfg.ringmod_mix   = float(os.environ.get("KIWI_RINGMOD",       str(cfg.ringmod_mix)))
    cfg.ringmod_freq  = float(os.environ.get("KIWI_RINGMOD_FREQ",  str(cfg.ringmod_freq)))
    cfg.reverb_mix    = float(os.environ.get("KIWI_REVERB",        str(cfg.reverb_mix)))
    cfg.reverb_size   = float(os.environ.get("KIWI_REVERB_SIZE",   str(cfg.reverb_size)))
    cfg.bitcrush_bits = int(  os.environ.get("KIWI_BITCRUSH",      str(cfg.bitcrush_bits)))
    cfg.eq            = float(os.environ.get("KIWI_EQ",             str(cfg.eq)))
    cfg.saturation    = float(os.environ.get("KIWI_SATURATION",     str(cfg.saturation)))
    cfg.compress      = float(os.environ.get("KIWI_COMPRESS",       str(cfg.compress)))
    cfg.saturation_drive = float(os.environ.get("KIWI_SATURATION_DRIVE", str(cfg.saturation_drive)))
    cfg.freqshift_mix  = float(os.environ.get("KIWI_FREQSHIFT",       str(cfg.freqshift_mix)))
    cfg.freqshift_freq = float(os.environ.get("KIWI_FREQSHIFT_FREQ",  str(cfg.freqshift_freq)))

    pipeline = VoicePipeline(**cfg.to_pipeline_kwargs())
    pipeline.preload()

    for line in sys.stdin:
        text = line.rstrip("\n")
        if text == STOP:
            pipeline.barge_in()
            continue
        if text.startswith(SET_PREFIX):
            payload = text[len(SET_PREFIX):]
            if "=" in payload:
                k, v = payload.split("=", 1)
                ok, msg = pipeline.update_fx(k, v)
                print(f"SET {'ok' if ok else 'rejected'}: {msg}", flush=True)
            continue
        if not text.strip():
            continue
        pipeline.synthesize_and_play(text)

    pipeline.close()


if __name__ == "__main__":
    main()
