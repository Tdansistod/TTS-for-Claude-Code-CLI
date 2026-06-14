# kiwi_tts — modular TTS core

Cross-platform TTS library. All Windows-specific code lives in
`tts-server.py` (the named-pipe server) and `piper_worker.py` (the
stdin-protocol shell). Everything in here is plain Python + numpy +
scipy + sounddevice.

## Module map

| Module | Single responsibility | Touch it when you want to… |
|---|---|---|
| `config.py` | `VoiceConfig` dataclass + env↔argv mapping + SET validation/clamping | add a new tunable |
| `voice.py` | Piper model loader + `synthesize()` → float32 @ 22050 Hz | swap TTS engines (Kokoro, XTTS, …) |
| `effects.py` | ringmod, reverb, bitcrush, `apply_chain()` | add a voice effect |
| `resample.py` | `scipy.signal.resample_poly` wrappers (+ pitch variant) | change sample-rate math |
| `audio.py` | `sounddevice` wrapper: `list_output_devices`, `resolve_device`, `open_output_stream` (WASAPI preference lives only here) | change audio device handling, add exclusive-mode opt-in |
| `pipeline.py` | `VoicePipeline`: synth/play threads, epoch-fenced cancel, silence gap, "ready"/"done" protocol | change playback timing or concurrency model |
| `tests/` | unit tests for the above (no Piper, no audio device, no named pipe needed) | verify a change is safe |

## How to add a tunable (e.g. `KIWI_CHORUS_MIX`)

Three small touches, nothing else. The rest of the system picks it up
via the existing `SET\tKEY=VALUE` workflow.

1. **`config.py`** — add a field to `VoiceConfig`, an entry in `ENV_KEYS`,
   and a clamp range in `update()`. The test `TestVoiceConfigUpdate`
   covers the "bad value gets rejected" path.
2. **`effects.py`** — add a `chorus(samples, sr, mix)` function and one
   branch in `apply_chain()`. The test `test_effects.py` covers
   pass-through + non-trivial mix.
3. That's it. The server reads the env var, the worker reads argv, and
   `SET\tKIWI_CHORUS_MIX=0.3` works.

The "don't break things" safety net:
- Every change to `config.py` is exercised by `test_config.py`.
- Every change to `effects.py` is exercised by `test_effects.py`.
- Every change to the sample-rate math is exercised by `test_resample.py`.
- Every change to the threading/cancel-fence logic is exercised by
  `test_pipeline.py` (which uses stubs for voice and audio — no Piper
  required, runs in <1s).

## How to run the tests

From the TTS directory:

```bash
./venv/Scripts/python.exe -m unittest discover -s kiwi_tts/tests -v
```

You should see all tests pass in under a second. If a new test fails,
that's the signal your change broke something. Fix it before restarting
the server.

## What lives outside this folder (and why)

`tts-server.py` is Windows-specific (named pipe, msvcrt lock, PTT
listener integration, WATCH polling, sentence cleanup, WSL→Windows path
translation). It owns the live `VoiceConfig` and tells the worker to
respawn when SET changes it. Touch it when the *Windows plumbing*
changes, never for voice tweaking.

`piper_worker.py` is the stdin-protocol shell. It reads argv into a
`VoiceConfig`, constructs a `VoicePipeline`, and dispatches stdin
lines. Touch it only when the *wire protocol* changes.
