#!/usr/bin/env python3
r"""
Kiwi TTS server — Windows-native, named-pipe-driven. No network sockets.

Architecture:
  tts-speak-hook.py (WSL) ──►  \\.\pipe\kiwi-tts  ──►  this server
                                                         │  spawns once
                                                         ▼
                                                     piper_worker.py (sounddevice WASAPI)

Why a Win32 named pipe and not a POSIX FIFO at /mnt/c/.../tts.fifo:
  the 9p filesystem shared between WSL and Windows (under /mnt/c) does not
  support mkfifo — it returns "Operation not supported". A Windows named pipe
  is functionally a FIFO (open → write → close, reader sees bytes atomically)
  and works across the WSL/Windows boundary when WSL pushes via the small
  Windows-side helper kiwi-msg.py.

Protocol (one line per command, newline-terminated):
  WATCH\t<transcript_path>\t<baseline_uuid>   speak the next record newer than baseline
  <plain text>                                  speak this text directly
  \x00STOP                                      cancel current speech + drop queue (barge-in)

Auto-start: launched at Windows logon by
  %APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\kiwi-voice.vbs
"""
import atexit
import ctypes
import json
import logging
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from ctypes import wintypes
from pathlib import Path

from kiwi_tts.config import ENV_KEYS, VoiceConfig
from kiwi_tts.persistence import load_persisted_config, save_persisted_config

log = logging.getLogger("kiwi_tts.persistence")

# ── Paths / config ─────────────────────────────────────────────────────────────
THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PYTHON_EXE  = os.path.join(THIS_DIR, "venv", "Scripts", "pythonw.exe")
WORKER      = os.path.join(THIS_DIR, "piper_worker.py")
PIPE_NAME   = r"\\.\pipe\kiwi-tts"
LOG_PATH    = os.path.join(THIS_DIR, "tts-server.log") if True else r"C:SERSautaro	tsworker-stderr.log"
LOCK_PATH   = os.path.join(THIS_DIR, "tts-server.lock")
# Mute flag: honored from EITHER the Windows-side or the WSL-side location so
# `tts off` from either side silences the speaker.
MUTE_FLAGS  = (Path(os.path.join(THIS_DIR, "tts-muted")),
               Path(r"C:\Users\Lautaro") / ".claude" / "scripts" / "tts-muted",
               Path("/home/lau/.claude/scripts/tts-muted"))
CONFIG_FILE = os.path.join(THIS_DIR, "voice-config.json")

VOICE       = os.environ.get("KIWI_VOICE", "en_US-amy-medium")
SPEED       = os.environ.get("KIWI_SPEED", "1.05")
PITCH       = os.environ.get("KIWI_PITCH", "1.0")
VOL         = os.environ.get("KIWI_VOL",   "0.7")
STOP        = "\x00STOP"
WATCH       = "WATCH"
MAX_CHARS   = 600
WATCH_TRIES = 120
WATCH_INTERVAL = 0.05

# ── Win32 named-pipe API ───────────────────────────────────────────────────────
_GENERIC_READ          = 0x80000000
_OPEN_EXISTING         = 3
_PIPE_ACCESS_INBOUND   = 0x00000001
_PIPE_TYPE_BYTE        = 0x00000000
_PIPE_READMODE_BYTE    = 0x00000000
_PIPE_WAIT             = 0x00000000
_ERROR_PIPE_CONNECTED  = 535
_ERROR_BROKEN_PIPE     = 109
_INVALID_HANDLE        = wintypes.HANDLE(-1).value

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_CreateNamedPipeW = _k32.CreateNamedPipeW
_CreateNamedPipeW.restype = wintypes.HANDLE
_CreateNamedPipeW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
    wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
]
_ConnectNamedPipe = _k32.ConnectNamedPipe
_ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
_ConnectNamedPipe.restype = wintypes.BOOL
_DisconnectNamedPipe = _k32.DisconnectNamedPipe
_DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
_DisconnectNamedPipe.restype = wintypes.BOOL
_CloseHandle = _k32.CloseHandle
_CloseHandle.argtypes = [wintypes.HANDLE]
_CloseHandle.restype = wintypes.BOOL
_ReadFile = _k32.ReadFile
_ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                      ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
_ReadFile.restype = wintypes.BOOL
_GetLastError = _k32.GetLastError
_GetLastError.restype = wintypes.DWORD


# ── Logging / helpers ──────────────────────────────────────────────────────────
def _log(msg):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")
    except Exception:
        pass


def _is_muted():
    return any(p.exists() for p in MUTE_FLAGS)


_ES_CHARS = set("ñáéíóúüÁÉÍÓÚÜ¿¡")
_ES_WORDS = {"que", "con", "para", "una", "pero", "como", "está", "esto", "son", "del",
             "las", "los", "por", "más", "también", "muy", "cuando", "porque", "donde",
             "todo", "puede", "tiene", "hacer", "bien", "ahora", "aquí", "hay", "ser"}


def _is_spanish(text):
    if any(c in _ES_CHARS for c in text):
        return True
    return len(set(re.findall(r"\b\w+\b", text.lower())) & _ES_WORDS) >= 2


def _strip(text):
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    text = re.sub(r"^[-*+]\s+", "", text, flags=re.M)
    text = re.sub(r"^\d+\.\s+", "", text, flags=re.M)
    text = re.sub(r"[_/\\|~^<>{}\[\]=&@#%+]", " ", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF\U00002702-\U000027B0\U000024C2-\U0001F251]", " ", text)
    text = re.sub(r"\s*(?:[—–]|-{2,})\s*|\s+-\s+", ", ", text)
    return re.sub(r"\s+", " ", text).strip()


def _last_para(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paras[-1] if paras else ""


def _truncate(text):
    if len(text) <= MAX_CHARS:
        return text
    chunk = text[:MAX_CHARS]
    for i in range(len(chunk) - 1, -1, -1):
        if chunk[i] in ".!?" and (i + 1 >= len(chunk) or chunk[i + 1] == " "):
            return chunk[: i + 1]
    sp = chunk.rfind(" ")
    return chunk[:sp] if sp > 0 else chunk


def _split_first_clause(sentence):
    if len(sentence.split()) <= 6:
        return [sentence]
    m = re.search(r"[,;:]\s+", sentence)
    if not m:
        return [sentence]
    head, tail = sentence[: m.start() + 1].strip(), sentence[m.end():].strip()
    if len(head.split()) < 2 or len(tail.split()) < 2:
        return [sentence]
    return [head, tail]


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    parts = [p.strip() for p in parts if p.strip()]
    if parts:
        parts = _split_first_clause(parts[0]) + parts[1:]
    return parts


def _wsl_path_to_windows(wsl_path):
    # Transcripts live in WSL's native filesystem (under /home/lau/...), not
    # in C:\Users\... (the symlinks there point the OTHER way). Windows
    # accesses WSL files via the UNC root \\wsl.localhost\<distro>\. The
    # distro here is "Ubuntu" — verify with `wsl --list --verbose` if a
    # different distro is in use.
    if not wsl_path.startswith("/"):
        return wsl_path
    return r"\\wsl.localhost\Ubuntu" + wsl_path.replace("/", "\\")


def _last_assistant(transcript_path):
    win_path = _wsl_path_to_windows(transcript_path) if transcript_path.startswith("/") else transcript_path
    last_uuid, last_text = "", ""
    try:
        with open(win_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("type") != "assistant":
                    continue
                content = rec.get("message", {}).get("content", [])
                if not isinstance(content, list):
                    continue
                parts = [b["text"] for b in content
                         if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
                if parts:
                    last_uuid = rec.get("uuid", "")
                    last_text = "\n\n".join(parts).strip()
    except Exception:
        return "", ""
    return last_uuid, last_text


# ── Speaker subprocess (piper_worker.py) ───────────────────────────────────────
class Speaker:
    def __init__(self):
        self._proc = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._start_lock = threading.Lock()
        self._lines = queue.Queue()

    def _reader(self, proc):
        stdout = proc.stdout
        while True:
            try:
                line = stdout.readline()
            except Exception as e:
                _log(f"reader read error: {e}")
                line = b""
            if line == b"":
                _log(f"worker stdout EOF (pid {getattr(proc, 'pid', '?')}) — rc={proc.poll()}")
                try:
                    self._lines.put((proc, None))
                except Exception:
                    pass
                return
            try:
                self._lines.put((proc, line))
            except Exception as e:
                _log(f"reader put error: {e}")

    def _start(self):
        with self._start_lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._ready.clear()
            try:
                errf = open(os.path.join(THIS_DIR, "worker-stderr.log"), "ab")
            except Exception:
                errf = subprocess.DEVNULL
            # Pass the current config as argv. The worker constructs its own
            # VoiceConfig.from_argv() so config is the single source of truth.
            argv = [PYTHON_EXE, WORKER] + _config.to_argv()
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf)
            _log(f"worker started (pid {self._proc.pid}, cfg={_config!r})")
            self._lines = queue.Queue()
            threading.Thread(target=self._reader, args=(self._proc,), daemon=True).start()
            while True:
                try:
                    src, line = self._lines.get(timeout=60)
                except queue.Empty:
                    _log("worker never printed 'ready' within 60s")
                    break
                if src is not self._proc:
                    continue
                if line is None:
                    _log("worker died before 'ready'")
                    break
                if line.strip() == b"ready":
                    break
            self._ready.set()

    def _send(self, line):
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        else:
            self._ready.wait()
        self._proc.stdin.write((line + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def close(self):
        p = self._proc
        if p is None:
            return
        try:
            p.terminate()
            p.wait(timeout=2)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    def stop(self):
        try:
            self._send(STOP)
        except Exception:
            self._proc = None

    def reconfigure(self):
        """Force-kill the current worker so the next _send() spawns a fresh
        one. Use this after updating env vars (SET command) — the polite
        stop() only asks the worker to cancel its current utterance, it
        doesn't terminate the process, so a fast-following text message
        would otherwise get routed to the old worker still using the
        pre-SET env."""
        p = self._proc
        if p is None:
            return
        try:
            p.stdin.write(b"\x00STOP\n")
            p.stdin.flush()
        except Exception:
            pass
        try:
            p.terminate()
            p.wait(timeout=1.5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        self._proc = None
        self._ready.set()

    def set(self, key: str, value: str) -> None:
        """Hot-reload a tunable on the running worker. Model-affecting keys
        (voice, device) still force a respawn; everything else is forwarded
        to the worker's stdin so the change takes effect instantly."""
        if key in ("KIWI_VOICE", "KIWI_DEVICE"):
            # These change the loaded model or audio device — can't hot-reload.
            self.reconfigure()
        else:
            # Hot-reload: forward SET to the running worker. _send() will spawn
            # one on-demand if there isn't one alive yet.
            self._send(f"SET\t{key}={value}")

    def _next_line(self, proc, timeout):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                src, line = self._lines.get(timeout=remaining)
            except queue.Empty:
                return None
            if src is not proc:
                continue
            return b"" if line is None else line

    def _drain_pending(self, proc, expected_dones):
        drained = 0
        dones_left = expected_dones
        deadline = time.monotonic() + 1.0
        while dones_left > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                src, line = self._lines.get(timeout=remaining)
            except queue.Empty:
                break
            if src is not proc:
                continue
            if line is None:
                self._proc = None
                break
            drained += 1
            if line.strip() == b"done":
                dones_left -= 1
        return drained

    def speak(self, text):
        with self._lock:
            if _is_muted():
                return
            sentences = _sentences(text)
            if not sentences:
                return
            _log(f"speak: {len(sentences)} sentence(s): {text[:80]!r}")
            try:
                for s in sentences:
                    self._send(s)
                proc = self._proc
                remaining = len(sentences)
                while remaining > 0:
                    line = self._next_line(proc, 12.0)
                    if line is None:
                        _log(f"speak watchdog fired with {remaining}/{len(sentences)} 'done' outstanding")
                        self._drain_pending(proc, remaining)
                        break
                    if line == b"":
                        _log("worker EOF during speak")
                        self._proc = None
                        break
                    if line.strip() == b"done":
                        remaining -= 1
            except Exception:
                _log("speak error:\n" + traceback.format_exc())
                self._proc = None


# Single source of truth for the live TTS configuration. Updated by SET
# commands; read by Speaker._start() when spawning a worker. The actual
# value is bound inside main() so we can layer persisted config on top of
# the live environment first.
_config = None


def _handle_watch(path, baseline, speaker):
    uuid_new, text = "", ""
    win_path = _wsl_path_to_windows(path) if path.startswith("/") else path
    _log(f"watch: path={path!r} win={win_path!r} baseline={baseline!r}")
    for i in range(WATCH_TRIES):
        uuid_new, text = _last_assistant(path)
        if uuid_new and uuid_new != baseline:
            _log(f"watch: found new record uuid={uuid_new!r} after {i+1} polls")
            break
        time.sleep(WATCH_INTERVAL)
    else:
        _log(f"watch: timeout — no new record in {WATCH_TRIES} polls")
        return
    spoken = _truncate(_strip(_last_para(text)))
    _log(f"watch: spoken={spoken!r} muted={_is_muted()} spanish={_is_spanish(spoken)}")
    if not spoken or _is_muted() or _is_spanish(spoken):
        return
    speaker.speak(spoken)


# ── Named-pipe server loop ─────────────────────────────────────────────────────
def _handle_connection(handle, speaker):
    """Read all lines the client sends, then disconnect. Returns list of lines."""
    buf = b""
    chunk = ctypes.create_string_buffer(4096)
    n = wintypes.DWORD(0)
    _log("client connected")
    # Loop until the client closes its end (ReadFile returns 0 / ERROR_BROKEN_PIPE).
    while True:
        ok = _ReadFile(handle, chunk, 4096, ctypes.byref(n), None)
        if not ok or n.value == 0:
            break
        buf += chunk.raw[:n.value]
    _log(f"client closed, got {len(buf)} bytes: {buf[:200]!r}")
    return buf.decode("utf-8", errors="replace").splitlines()


def _process_line(line, speaker):
    if not line:
        return
    if line == STOP:
        speaker.stop()
        return
    if line.startswith("SET\t"):
        # SET\tKEY=VALUE — update the live VoiceConfig, validate/clamp, and
        # forward to the worker. Most keys hot-reload on the running worker
        # (no Piper cold-start cost); voice/device still force a respawn.
        payload = line[len("SET\t"):]
        if "=" in payload:
            k, v = payload.split("=", 1)
            ok, msg = _config.update(k, v)
            if ok:
                _log(f"SET ok: {msg}")
                speaker.set(k, v)
                # Mirror the live env to the persistence file. save_persisted_config
                # filters to ENV_KEYS internally, so a future code path that
                # adds unrelated env vars won't leak into the file.
                save_persisted_config(CONFIG_FILE, dict(os.environ))
            else:
                _log(f"SET rejected: {msg}")
        return
    if line.startswith(WATCH + "\t"):
        parts = line.split("\t")
        path = parts[1] if len(parts) > 1 else ""
        baseline = parts[2] if len(parts) > 2 else ""
        if path:
            threading.Thread(target=_handle_watch,
                             args=(path, baseline, speaker),
                             daemon=True).start()
        return
    speaker.speak(line)


def _serve_pipe(speaker):
    """Accept clients on the named pipe in a loop. Re-creates the pipe after
    each client disconnects (same lifecycle model as a POSIX FIFO)."""
    while True:
        handle = _CreateNamedPipeW(
            PIPE_NAME,
            _PIPE_ACCESS_INBOUND | _PIPE_WAIT,
            _PIPE_TYPE_BYTE | _PIPE_READMODE_BYTE,
            1,            # max 1 instance (we serialize clients)
            65536, 65536, 0, None,
        )
        if handle == _INVALID_HANDLE:
            err = _GetLastError()
            _log(f"CreateNamedPipe failed err={err}")
            time.sleep(1)
            continue
        # ConnectNamedPipe returns immediately with ERROR_PIPE_CONNECTED if the
        # client is already connected; treat that as success.
        ok = _ConnectNamedPipe(handle, None)
        if not ok:
            err = _GetLastError()
            if err != _ERROR_PIPE_CONNECTED:
                _log(f"ConnectNamedPipe err={err}")
                _CloseHandle(handle)
                time.sleep(0.1)
                continue
        try:
            for line in _handle_connection(handle, speaker):
                try:
                    _process_line(line, speaker)
                except Exception as e:
                    _log(f"process_line error: {e}\n{traceback.format_exc()}")
        finally:
            try:
                _DisconnectNamedPipe(handle)
            except Exception:
                pass
            _CloseHandle(handle)


# ── Singleton lock ─────────────────────────────────────────────────────────────
def _acquire_singleton():
    import msvcrt
    fh = open(LOCK_PATH, "w")
    try:
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("tts-server already running — exiting", flush=True)
        sys.exit(0)
    fh.write(str(os.getpid()))
    fh.flush()
    return fh  # keep open for process lifetime


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    _acquire_singleton()
    # Layer persisted config onto os.environ BEFORE building _config, so
    # VoiceConfig.from_env() sees the persisted values. A corrupt or missing
    # file is non-fatal — load_persisted_config returns {} on any failure.
    global _config
    persisted = load_persisted_config(CONFIG_FILE)
    for k, v in persisted.items():
        os.environ[k] = v
    if persisted:
        log.warning(f"loaded {len(persisted)} persisted config keys from {CONFIG_FILE}")
    _config = VoiceConfig.from_env()
    speaker = Speaker()
    threading.Thread(target=speaker._start, daemon=True).start()  # warm up now

    atexit.register(speaker.close)
    def _bye(*_):
        speaker.close()
        os._exit(0)
    for _sig in (signal.SIGTERM, signal.SIGINT):  # SIGHUP is not defined on Windows
        try:
            signal.signal(_sig, _bye)
        except Exception:
            pass

    _log(f"server starting (pid {os.getpid()}, pipe {PIPE_NAME})")
    print(f"Kiwi TTS server ready — pipe {PIPE_NAME}", flush=True)
    try:
        _serve_pipe(speaker)
    except KeyboardInterrupt:
        _bye()


if __name__ == "__main__":
    main()
