"""
kiwi_tts.audio — sounddevice wrapper for device resolution + output streams.

Three responsibilities:
  list_output_devices()    — enumerate playback devices
  resolve_device(name)     — find a device by name; prefers WASAPI hosts
  open_output_stream(...)  — context manager that opens an sd.OutputStream

WASAPI preference lives ONLY here. The motivation: WASAPI bypasses the Windows
audio mixer (which applies Waves / Realtek "enhancements" that can produce
low-frequency mirror artifacts on MME/DirectSound streams). Shared mode is the
default; exclusive mode is opt-in via a future `exclusive=True` parameter.
"""
import contextlib

import sounddevice as sd


def list_output_devices():
    """Return the full list of devices (output + input) for introspection."""
    return sd.query_devices()


def resolve_device(name, prefer_wasapi: bool = True):
    """Resolve a device identifier to a sounddevice device index.

    `name` can be:
      None or ""   → default output device
      an int (str) → that exact index
      a string     → partial-name match (case-insensitive); prefers WASAPI
                     hosts so we bypass the Windows audio mixer.

    Returns an int (device index) or None for the default device.
    """
    if name is None or name == "":
        return None
    try:
        return int(name)
    except (ValueError, TypeError):
        pass
    target = str(name).lower()
    hostapis = sd.query_hostapis() if prefer_wasapi else None
    fallback = None
    for i, dev in enumerate(sd.query_devices()):
        if target not in dev["name"].lower():
            continue
        if fallback is None:
            fallback = i
        if prefer_wasapi and hostapis is not None:
            if "WASAPI" in hostapis[dev["hostapi"]]["name"]:
                return i
    return fallback


def open_output_stream(device=None, samplerate: int = 48000, channels: int = 1,
                       dtype: str = "float32", **kwargs):
    """Context manager: opens an sd.OutputStream with the given parameters
    and returns it. WASAPI preference is enforced via resolve_device(); the
    caller never sees a hostapi object.

    Usage:
        with open_output_stream(device="headphones", samplerate=48000) as s:
            s.start()
            s.write(samples)
    """
    dev = resolve_device(device) if device is not None else None
    if dev is not None:
        # Sanity check the samplerate against the device's native rate so we
        # don't open a stream that Windows has to do non-integer SRC on.
        info = sd.query_devices(dev, kind="output")
        native = int(info["default_samplerate"])
        if samplerate != native:
            print(f"kiwi_tts.audio: requested {samplerate} Hz but device "
                  f"{info['name']!r} is native {native} Hz — using native",
                  file=__import__("sys").stderr)
            samplerate = native
    return _StreamCM(sd.OutputStream, device=dev, samplerate=samplerate,
                     channels=channels, dtype=dtype, latency='high', **kwargs)


class _StreamCM:
    """Tiny context manager so callers can `with open_output_stream(...) as s:`.
    Proxies all attribute access to the underlying sd.OutputStream so callers
    can use `s.write(samples)`, `s.stop()`, etc. directly."""
    def __init__(self, stream_cls, **kwargs):
        self._stream = stream_cls(**kwargs)
        self._started = False

    def __enter__(self):
        self._stream.start()
        self._started = True
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self._stream.stop()
        except Exception:
            pass
        try:
            self._stream.close()
        except Exception:
            pass
        return False

    def start(self):
        if not self._started:
            self._stream.start()
            self._started = True

    # Proxy everything else (write, stop, close, etc.) to the underlying stream.
    def __getattr__(self, name):
        return getattr(self._stream, name)
