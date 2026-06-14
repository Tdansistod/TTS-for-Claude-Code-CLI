# Kiwi TTS

Windows-native TTS server. Named-pipe driven, no network. Synth via [Piper](https://github.com/rhasspy/piper). Hot-reloadable tunables. Designed to be driven by a coding assistant (Claude Code, etc.) over voice.

## Why this exists

Local TTS with no cloud, no model server per app, low-latency barge-in, and a way to make the TTS system speak the assistant's last reply from any tool that can write to a Windows named pipe. A process on the other side of the WSL boundary can fire text into the same server.

## Architecture

One Windows process (`tts-server.py`) listens on the Win32 named pipe `\\.\pipe\kiwi-tts`. When text arrives, it spawns a long-lived `piper_worker.py` (if one isn't already up) and forwards the line over stdin. The worker feeds a `VoicePipeline` that runs Piper + a chain of effects (ringmod, reverb, EQ, saturation, bitcrush, freqshift) + resample + a `sounddevice` WASAPI output stream.

```
client (any process)
    │  write "Hello\n"
    ▼
\\.\pipe\kiwi-tts  ──►  tts-server.py   (named-pipe server, no console)
                              │ spawns once
                              ▼
                          piper_worker.py   (stdin/stdout protocol shell)
                              │
                              ▼
                          VoicePipeline     (Piper → effects → resample)
                              │
                              ▼
                          sounddevice WASAPI  ──►  speakers
```

The server owns the live `VoiceConfig` and respawns the worker when a `SET` changes something that can't be hot-reloaded (e.g. voice or device). Effect knobs hot-reload in place via the same `SET` channel.

## Files

What ships in this repo:

- `tts-server.py` — the named-pipe server. Owns `VoiceConfig`, spawns/manages the worker, handles `WATCH` and `STOP`.
- `piper_worker.py` — stdin/stdout protocol shell. Reads argv into a `VoiceConfig`, builds a `VoicePipeline`, dispatches lines.
- `kiwi_tts/` — the cross-platform TTS core (config, voice, effects, resample, audio, pipeline, tests). See `kiwi_tts/ARCHITECTURE.md` for the module map.

What lives in the local working copy but is **not** in the public repo (operational helpers, kept private):

- `boot_tts.vbs` — Startup-folder launcher (runs `pythonw.exe` with no console).
- `speak.py` — minimal client. Writes a line to the named pipe and exits.
- `kiwi-msg.py` / `kiwi-msg.bat` — Windows-side helper for the WSL→Windows boundary (the 9p filesystem under `/mnt/c` does not support FIFOs).
- `voice-config.json` — persisted `VoiceConfig` snapshot. Survives a `SET` round-trip.
- `mic_worker.py`, `list_devs.py`, `list_voices.py`, `inspect_audio.py`, `_*.ps1` — diagnostic and one-off helpers.

## Install

```powershell
# From the repo root, in PowerShell:
python -m venv venv
.\venv\Scripts\pip install piper-tts sounddevice numpy scipy
```

Download a Piper voice and drop it where `kiwi_tts/voice.py` looks for it
(the `piper_voices/` subfolder next to the `kiwi_tts` package):

```powershell
mkdir piper_voices
# Example: en_US-amy-medium from https://github.com/rhasspy/piper/releases
# Place both en_US-amy-medium.onnx and en_US-amy-medium.onnx.json here.
```

For a Startup-folder auto-start at logon, drop a one-line VBS like this into
`%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\kiwi-voice.vbs`:

```vbs
CreateObject("WshShell").Run """C:\path\to\tts\venv\Scripts\pythonw.exe"" ""C:\path\to\tts\tts-server.py""", 0, False
```

(A more complete `boot_tts.vbs` that also supervises the STT listener lives in the local working copy but is not committed.)

## Run

```powershell
.\venv\Scripts\pythonw.exe .\tts-server.py
```

No console window (it uses `pythonw.exe`). It listens on `\\.\pipe\kiwi-tts` and writes diagnostics to `tts-server.log` and `worker-stderr.log` next to the script.

## Use from another app

Any process that can open a Windows named pipe can drive the server. The simplest client is one line of Python:

```python
with open(r"\\.\pipe\kiwi-tts", "w", encoding="utf-8") as f:
    f.write("Hello world\n")
```

`speak.py` in this repo is exactly that. The server buffers one utterance per write.

### `WATCH` mode

For "speak the newest assistant message in this transcript file":

```python
# speak once the file's last-modified UUID is past <baseline_uuid>
with open(r"\\.\pipe\kiwi-tts", "w", encoding="utf-8") as f:
    f.write("WATCH\tC:\\path\\to\\transcript.jsonl\t<baseline_uuid>\n")
```

The server polls the file at 20 Hz, runs your parser on each new record, and speaks the assistant's last reply. Barge-in (`\x00STOP`) cancels both the current utterance and anything queued after it.

### Barge-in

Write a single NUL byte followed by `STOP\n`:

```python
with open(r"\\.\pipe\kiwi-tts", "w", encoding="utf-8") as f:
    f.write("\x00STOP\n")
```

## Tunables (`SET` protocol)

The server accepts `SET\tKEY=VALUE` on the pipe (same channel as plain text). The worker hot-reloads most knobs; voice and device changes respawn the worker.

| Env var          | Field           | Range          | Effect                                      |
|------------------|-----------------|----------------|---------------------------------------------|
| `KIWI_VOICE`     | `voice`         | filename       | Piper voice (respawns worker)               |
| `KIWI_SPEED`     | `speed`         | 0.25..4.0      | Tempo multiplier                            |
| `KIWI_PITCH`     | `pitch`         | 0.25..4.0      | Pitch multiplier                            |
| `KIWI_VOL`       | `volume`        | 0.0..2.0       | Output gain                                 |
| `KIWI_REVERB`    | `reverb_mix`    | 0.0..1.0       | Schroeder reverb mix                        |
| `KIWI_RINGMOD`   | `ringmod_mix`   | 0.0..1.0       | Ringmodulator mix                           |

`SET` round-trips through `voice-config.json`, so a change survives a server restart. The full set of effect knobs (`KIWI_RINGMOD_FREQ`, `KIWI_BITCRUSH`, `KIWI_EQ`, `KIWI_SATURATION`, `KIWI_COMPRESS`, `KIWI_FREQSHIFT`, …) is defined in `kiwi_tts/config.py`; SETs with values out of range are rejected without crashing the worker.

## Reliability

- **`AUDCLNT_E_DEVICE_INVALIDATED` recovery.** When the active output device disappears (headphones unplugged, USB audio reset), the WASAPI stream raises an error the worker can't recover from inside the running process. The worker exits hard; the server respawns a fresh worker on the next `speak`. **One utterance may be lost at the moment of disconnect; subsequent speaks are clean.**
- **Logs.** `tts-server.log` is the server's log (named-pipe connections, worker lifecycle, SETs). `worker-stderr.log` is the worker's stderr (Piper output, audio stream errors). Both are first place to look when something stops working.
- **Single worker, single device.** The server is designed for one speaker and one voice at a time. Multi-stream output is not supported.

## Tests

```powershell
.\venv\Scripts\python.exe -m pytest kiwi_tts\tests -v
```

The test suite stubs out Piper and the audio device, so it runs in under a second with no model loaded. See `kiwi_tts/ARCHITECTURE.md` for which test covers which module.

## Module map

See `kiwi_tts/ARCHITECTURE.md` for the module-by-module breakdown, the "add a tunable" recipe, and the rationale for what lives where.

## Limitations

- **Windows only.** Win32 named pipe, `msvcrt` file locking, `pythonw.exe`, Task Scheduler integration.
- **One language per voice.** The default voice is `en_US-amy-medium`. Switch by `SET KIWI_VOICE=...` or by env var at startup.
- **Sound device resolution.** The worker resolves `device="headphones"` by name substring and prefers WASAPI. If you need a different device, set `KIWI_DEVICE` or change the default in `kiwi_tts/config.py`.
- **No streaming audio out.** Output goes to the local sound device only. No WebSocket, no file output, no second sink.

## License

TBD
