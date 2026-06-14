"""
kiwi_tts.pipeline — VoicePipeline owns the threading, queues, cancel fencing,
silence gap, and "ready"/"done" protocol. The worker just feeds it text and
calls barge_in() on STOP.

The threading model:
  synth thread:   pulls (epoch, text) from synth_q, runs piper + effects + resample
                  and pushes (epoch, samples) or (epoch, _DONE) to play_q.
  play thread:    pulls (epoch, samples/_DONE) from play_q and writes to the
                  sounddevice OutputStream. Prints "speaking" and "done".

Cancel fencing (barge-in):
  A single boolean Event is unsafe: a STOP for turn A could re-set it AFTER
  turn B's first sentence cleared it, silently eating B's audio. Instead every
  utterance carries the `epoch` it was queued under, and a STOP raises
  `cancel_through` to the current epoch. An item is dropped ONLY if its epoch
  <= cancel_through, so a STOP can never reach forward and cancel a LATER
  turn. epoch_lock guards both counters across the three threads.
"""
import os
import queue
import sys
import threading

import numpy as np
import sounddevice as sd

from kiwi_tts import audio as _audio
from kiwi_tts import effects
from kiwi_tts import resample as _resample
from kiwi_tts import voice as _voice
from kiwi_tts.config import ENV_KEYS, VoiceConfig

SAMPLE_RATE = 22050          # Piper en_US-amy-medium native output rate
FRAME       = 4800           # ~0.2s write frames: half the syscall rate, still responsive barge-in
GAP_SECS    = 0.20           # lead-in silence before each utterance
STOP        = "\x00STOP"

_DONE = object()             # end of one utterance in the play queue
_END  = object()             # shutdown sentinel


class VoicePipeline:
    """A TTS pipeline: load Piper + warmup + decoupled synth/play threads.

    Public API:
      preload()              — load the model, open the audio stream, start threads.
                              Prints "ready" to stdout when warm.
      synthesize_and_play(text)
                            — queue one sentence for the next turn (advances epoch
                              so a STOP can't reach into it).
      barge_in()             — raise the cancel fence and drain the queues.
      close()                — graceful shutdown.
    """

    def __init__(self, voice_name: str = "en_US-amy-medium",
                 tempo: float = 1.05, pitch: float = 1.0,
                 device: str = None, volume: float = 0.7,
                 ringmod_mix: float = 0.0, ringmod_freq: float = 80.0,
                 ringmod_lfo: float = 0.0, ringmod_lfo_depth: float = 0.0,
                 reverb_mix: float = 0.0, reverb_size: float = 0.05,
                 bitcrush_bits: int = 16,
                 eq: float = 0.0, saturation: float = 0.0, compress: float = 0.0,
                 saturation_drive: float = 3.0,
                 freqshift_mix: float = 0.0, freqshift_freq: float = 500.0,
                 gap_secs: float = GAP_SECS):
        self.voice_name   = voice_name
        self.tempo        = float(tempo)
        self.pitch        = float(pitch) if pitch else 1.0
        self.device       = device
        self.volume       = float(volume)
        self.gap_secs     = float(gap_secs)
        # Fx config namespace (read by effects.apply_chain)
        class _FxCfg: pass
        self.fx = _FxCfg()
        self.fx.pitch         = self.pitch
        self.fx.ringmod_mix   = float(ringmod_mix)
        self.fx.ringmod_freq  = float(ringmod_freq)
        self.fx.ringmod_lfo   = float(ringmod_lfo)
        self.fx.ringmod_lfo_depth = float(ringmod_lfo_depth)
        self.fx.reverb_mix    = float(reverb_mix)
        self.fx.reverb_size   = float(reverb_size)
        self.fx.bitcrush_bits = int(bitcrush_bits)
        self.fx.eq            = float(eq)
        self.fx.saturation    = float(saturation)
        self.fx.compress      = float(compress)
        self.fx.saturation_drive = float(saturation_drive)
        self.fx.freqshift_mix  = float(freqshift_mix)
        self.fx.freqshift_freq = float(freqshift_freq)

        # Internals (set in preload)
        self._piper_voice  = None
        self._length_scale = None
        self._play_rate    = None
        self._stream       = None
        self._silence      = None
        self._synth_q      = None
        self._play_q       = None
        self._synth_t      = None
        self._play_t       = None
        self._state        = None
        self._epoch_lock   = None
        self._pending_new_turn = True

    # ── Public API ─────────────────────────────────────────────────────────────

    def preload(self) -> None:
        """Load the model, resolve the device, open the stream, start threads.
        Prints 'ready' on stdout once the warmup synth is done."""
        self._piper_voice  = _voice.load_voice(self._model_path())
        # Speech rate bumped +5%: tempo *= 1.05 raises synth_speed, which
        # lowers length_scale by the same factor.
        synth_speed = (self.tempo * 1.05) / self.pitch
        self._length_scale = 1.0 / synth_speed

        # Resolve device and use its native sample rate as the stream rate.
        dev = _audio.resolve_device(self.device)
        _out_info = sd.query_devices(dev, kind="output") if dev is not None \
                    else sd.query_devices(kind="output")
        self._play_rate = int(_out_info["default_samplerate"])

        # Warmup: three throwaway synths of different lengths to prime ONNX's
        # allocator pools and the CPU i-cache. The first synth of a session is
        # much slower than the 4th/5th; one throwaway isn't enough.
        for warmup_text in ("Ready.",
                            "Warming up the voice.",
                            "This is a longer warmup sentence to fill the allocator and cache."):
            try:
                self._synth_once(warmup_text)
            except Exception:
                pass

        self._silence = np.zeros(int(self.gap_secs * self._play_rate), dtype="float32")
        self._synth_q = queue.Queue()
        self._play_q  = queue.Queue()
        self._stream  = _audio.open_output_stream(device=self.device,
                                                  samplerate=self._play_rate,
                                                  channels=1, dtype="float32")
        self._stream.start()
        # Pre-roll: prime the device buffer with silence so the first real speak
        # doesn't underrun if Piper's first inference takes a moment. The synth/
        # play threads haven't started yet, so this just fills the device's
        # internal ring buffer.
        pre_roll_secs = 1.0
        pre_roll = np.zeros(int(pre_roll_secs * self._play_rate), dtype="float32")
        self._stream.write(pre_roll)
        self._state = {"epoch": 0, "cancel_through": -1}
        self._epoch_lock = threading.Lock()

        self._synth_t = threading.Thread(target=self._synth_loop, daemon=True)
        self._play_t  = threading.Thread(target=self._play_loop,  daemon=True)
        self._synth_t.start()
        self._play_t.start()

        print("ready", flush=True)

    def synthesize_and_play(self, text: str) -> None:
        """Queue one sentence. First call after barge_in() advances the epoch
        so the new turn's audio cannot be eaten by a stale cancel."""
        if not text or not text.strip():
            return
        with self._epoch_lock:
            if self._pending_new_turn:
                self._state["epoch"] += 1
                self._pending_new_turn = False
            ep = self._state["epoch"]
        self._synth_q.put((ep, text))

    def barge_in(self) -> None:
        """STOP: raise the cancel fence through the current epoch, drain the
        queues, and mark the next real line as a fresh turn. We do NOT touch
        a future epoch, so a sentence of the NEXT turn that arrives right
        after this STOP is never dropped."""
        with self._epoch_lock:
            self._state["cancel_through"] = self._state["epoch"]
        self._drain(self._synth_q)
        self._drain(self._play_q)
        self._pending_new_turn = True

    def update_fx(self, key: str, value: str) -> tuple[bool, str]:
        """Hot-reload a tunable on the running pipeline without reloading
        the Piper model. Validates via VoiceConfig.update() (same clamp
        rules the server uses), then mutates the right pipeline attribute.
        Returns (ok, msg). Does NOT call preload() — voice/device changes
        still require a worker respawn and are rejected here."""
        field = ENV_KEYS.get(key)
        if field is None:
            return False, f"unknown key {key!r}"
        # voice and device require a worker respawn; update_fx is in-place only.
        if field in ("voice", "device"):
            return False, f"{key} requires worker respawn (not hot-reloadable)"
        tmp = VoiceConfig()
        ok, msg = tmp.update(key, value)
        if not ok:
            return False, msg
        new_val = getattr(tmp, field)
        if field == "volume":
            self.volume = float(new_val)
        elif field == "pitch":
            self.pitch = float(new_val)
            self.fx.pitch = float(new_val)  # apply_chain divides ringmod/freqshift freq by pitch
        elif field == "speed":
            self.tempo = float(new_val)
            # Recompute length_scale so the next synth uses the new tempo.
            self._length_scale = 1.0 / ((self.tempo * 1.05) / self.pitch)
        else:
            setattr(self.fx, field, new_val)
        print(f"config updated: {key}={value}", file=sys.stderr, flush=True)
        return True, msg

    def close(self) -> None:
        """Drain the queues and join the threads."""
        if self._synth_q is None:
            return
        self._synth_q.put(_END)
        if self._synth_t:
            self._synth_t.join()
        if self._play_t:
            self._play_t.join()

    # ── Internals ──────────────────────────────────────────────────────────────

    def _model_path(self) -> str:
        """Resolve KIWI_TTS_MODEL → absolute path (or voices-dir-relative)."""
        voices_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "piper_voices")
        env = os.environ.get("KIWI_TTS_MODEL", "en_US-amy-medium.onnx")
        return env if os.path.isabs(env) else os.path.join(voices_dir, env)

    def _synth_once(self, text: str) -> np.ndarray:
        """One-shot synth: piper → effects → resample to play_rate."""
        raw = _voice.synthesize(self._piper_voice, text, length_scale=self._length_scale)
        if len(raw) == 0:
            return np.zeros(0, dtype="float32")
        out = effects.apply_chain(raw, SAMPLE_RATE, self.fx)
        out = _resample.pitch_resample(out, SAMPLE_RATE, self._play_rate, self.pitch)
        return out

    def _cancelled(self, ep: int) -> bool:
        with self._epoch_lock:
            return ep <= self._state["cancel_through"]

    def _drain(self, q: queue.Queue) -> None:
        try:
            while True:
                q.get_nowait()
        except queue.Empty:
            pass

    def _synth_loop(self) -> None:
        while True:
            item = self._synth_q.get()
            if item is _END:
                self._play_q.put(_END)
                return
            ep, text = item
            if self._cancelled(ep):
                continue
            try:
                samples = self._synth_once(text)
                self._play_q.put((ep, samples))
            except Exception:
                pass
            self._play_q.put((ep, _DONE))

    def _play_loop(self) -> None:
        while True:
            item = self._play_q.get()
            if item is _END:
                return
            ep, payload = item
            if payload is _DONE:
                print("done", flush=True)
                continue
            samples = payload
            if self._cancelled(ep):
                continue
            # WASAPI can invalidate the device mid-stream when the user
            # unplugs headphones. Once PortAudio hands us
            # AUDCLNT_E_DEVICE_INVALIDATED the stream is dead and in-place
            # recovery is racy, so we exit hard and let the server respawn
            # the worker. os._exit(1) is unconditional — sys.exit from a
            # daemon thread would be silently swallowed.
            try:
                # Lead-in silence before each utterance — primes the device
                # and doubles as a natural pause between sentences.
                self._stream.write(self._silence)
                print("speaking", flush=True)
                i, n = 0, len(samples)
                while i < n:
                    if self._cancelled(ep):
                        break
                    self._stream.write(samples[i:i + FRAME] * self.volume)
                    i += FRAME
            except Exception as e:
                print(f"WORKER_FATAL: audio device lost: {e!r}",
                      file=sys.stderr, flush=True)
                os._exit(1)
