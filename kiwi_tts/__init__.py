"""kiwi_tts — cross-platform TTS core used by the Kiwi voice pipeline.

Public submodules:
  config    — VoiceConfig dataclass + env/argv mapping + SET validation
  voice     — PiperVoice loader + synthesize
  effects   — post-synthesis ringmod / reverb / bitcrush + apply_chain
  resample  — sample-rate conversion (with pitch variant)
  audio     — sounddevice wrapper: device resolution + output stream
  pipeline  — VoicePipeline: synth/play threads, epoch-fenced cancel,
              silence gap, "ready"/"done" stdout protocol
"""
