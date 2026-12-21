#!/usr/bin/env python3
"""
Background daemon for push-to-talk voice transcription.
More Superwhisper-like UX: hold key to record, release to transcribe.
"""

import os
import math
import sys
import re
import json
import wave
import tempfile
import subprocess
import ctypes
import threading
import signal
import select
import logging
import collections
import fcntl
import shutil
from pathlib import Path
from typing import Optional
import platform
IS_MACOS = platform.system() == "Darwin"

from dotenv import load_dotenv
import time

# Load environment variables
load_dotenv()

# Setup logging - use user-private log file
RUNTIME_DIR = os.getenv("TMPDIR", "/tmp").rstrip('/') if IS_MACOS else os.getenv("XDG_RUNTIME_DIR", "/tmp")
LOG_FILE = os.path.join(RUNTIME_DIR, "whisper-hotkey.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_FILE)],
)
logger = logging.getLogger(__name__)
# Route uncaught exceptions through the logger so they land in the same file
# (previously they went to stderr and were swallowed by `2>/dev/null`).
sys.excepthook = lambda t, v, tb: logger.error("Uncaught exception", exc_info=(t, v, tb))

# Configuration
ENGINE = os.getenv("ENGINE", "parakeet")  # whisper or parakeet
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
PARAKEET_WEIGHTS = os.getenv("PARAKEET_WEIGHTS", "q8").lower()  # q8 or fp32 (CUDA only)
ENABLE_POLISHING = os.getenv("ENABLE_POLISHING", "false").lower() == "true"
AUTO_PASTE = os.getenv("AUTO_PASTE", "true").lower() == "true"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


_ENV_ERRORS: list = []


def _env_number(name: str, default, cast):
    """Parse a numeric .env value. A bad one is collected and reported by
    validate_config, which can notify; exiting here would die before any
    notification exists and the hotkey would silently do nothing."""
    raw = os.getenv(name, str(default))
    try:
        return cast(raw)
    except ValueError:
        _ENV_ERRORS.append(f"{name}='{raw}' is not a valid {cast.__name__}")
        return cast(default)


IDLE_TIMEOUT = _env_number("IDLE_TIMEOUT", 600, int)
SAMPLE_RATE = 16000
MAX_RECORDING_SECONDS = _env_number("MAX_RECORDING_SECONDS", 120, int)
TRAILING_SPEECH_DELAY = _env_number("TRAILING_SPEECH_DELAY", 0.5, float)
# apple-streaming: a cold mic needs ~250 ms after the press before it delivers
# sound, which cost the first word. After a dictation the mic stays open for
# MIC_WARM_SECONDS, keeping the last PREROLL_SECONDS in memory for the next press.
PREROLL_SECONDS = _env_number("PREROLL_SECONDS", 0.5, float)
MIC_WARM_SECONDS = _env_number("MIC_WARM_SECONDS", 900, int)
# Below -80 dBFS is a dead input (muted, unplugged, or another app holds it),
# well under any real mic's noise floor.
MIC_SILENCE_PEAK = 1e-4

# Feature configs
ENABLE_VAD = os.getenv("ENABLE_VAD", "true").lower() == "true"
VAD_THRESHOLD = _env_number("VAD_THRESHOLD", 0.5, float)
ENABLE_AUDIO_NORMALIZATION = os.getenv("ENABLE_AUDIO_NORMALIZATION", "true").lower() == "true"
ENABLE_SPOKEN_PUNCTUATION = os.getenv("ENABLE_SPOKEN_PUNCTUATION", "false").lower() == "true"
REPLACEMENTS_FILE = os.getenv("REPLACEMENTS_FILE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "replacements.json"))
VOCABULARY_FILE = os.getenv("VOCABULARY_FILE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocabulary.txt"))


def load_vocabulary() -> list:
    """VOCABULARY_HINTS (comma-separated) plus VOCABULARY_FILE (one term per line, # comments)."""
    hints = os.getenv("VOCABULARY_HINTS", "Claude,Anthropic").split(",")
    try:
        with open(VOCABULARY_FILE) as f:
            hints += [line.split("#", 1)[0] for line in f]
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning("Failed to read vocabulary file %s: %s", VOCABULARY_FILE, e)
    hints = list(dict.fromkeys(h.strip() for h in hints if h.strip()))
    logger.info("Loaded %d vocabulary hints", len(hints))
    return hints


# Proper nouns / jargon the recognizer should expect: Apple's contextualStrings
# and faster-whisper's hotwords. Parakeet has no equivalent.
VOCABULARY_HINTS = load_vocabulary()
_vocabulary_mtime = None


def refresh_vocabulary() -> None:
    """Re-read vocabulary.txt when it changed; called at each recording start."""
    global VOCABULARY_HINTS, _vocabulary_mtime
    mtime = _mtime(VOCABULARY_FILE)
    if _vocabulary_mtime is None:
        _vocabulary_mtime = mtime
    elif mtime != _vocabulary_mtime:
        _vocabulary_mtime = mtime
        VOCABULARY_HINTS = load_vocabulary()
PASTE_METHOD = os.getenv("PASTE_METHOD", "auto")
SUBMIT_DELAY = float(os.getenv("SUBMIT_DELAY")) if os.getenv("SUBMIT_DELAY") else None  # seconds between paste and shift-to-submit Enter
ENABLE_NOTIFICATIONS = os.getenv("ENABLE_NOTIFICATIONS", "true").lower() == "true"
# all | errors | none | auto (errors while the status pill is up, all otherwise)
NOTIFICATIONS = os.getenv("NOTIFICATIONS", "auto").lower()
_pill_alive = False
RESTORE_CLIPBOARD = os.getenv("RESTORE_CLIPBOARD", "false").lower() == "true"
# Trailing space so a second dictation into the same field doesn't run on ("freezeEveryone").
APPEND_SPACE = os.getenv("APPEND_SPACE", "true").lower() == "true"
ENABLE_OVERLAY = os.getenv("ENABLE_OVERLAY", "true").lower() == "true"
AUTO_UPDATE = os.getenv("AUTO_UPDATE", "true").lower() == "true"
AUTO_UPDATE_INTERVAL = _env_number("AUTO_UPDATE_INTERVAL", 86400, int)

# Sound file paths (optional - will skip if not found)
if IS_MACOS:
    SOUND_START = os.getenv("SOUND_START", "/System/Library/Sounds/Ping.aiff")
    _chime = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds", "loading-chime.wav")
    SOUND_LOADING = os.getenv("SOUND_LOADING", _chime)
    SOUND_PASTE = os.getenv("SOUND_PASTE", "/System/Library/Sounds/Glass.aiff")
    SOUND_ERROR = os.getenv("SOUND_ERROR", "/System/Library/Sounds/Basso.aiff")
else:
    SOUND_START = os.getenv("SOUND_START", "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga")
    SOUND_LOADING = os.getenv("SOUND_LOADING", "/usr/share/sounds/ubuntu/ringtones/Wind chime.ogg")
    SOUND_PASTE = os.getenv("SOUND_PASTE", "/usr/share/sounds/ubuntu/notifications/Positive.ogg")
    SOUND_ERROR = os.getenv("SOUND_ERROR", "/usr/share/sounds/freedesktop/stereo/dialog-error.oga")

# Recordings whose transcription failed are kept here instead of deleted.
FAILED_AUDIO_DIR = os.path.expanduser(os.getenv("FAILED_AUDIO_DIR", "~/.local/share/whisper-hotkey/failed"))

# Shared notification ID for replacing notifications
NOTIFICATION_ID = 999999

# Status file for waybar/polybar integration
STATUS_FILE = os.path.join(RUNTIME_DIR, "whisper-hotkey-status.json")

# Valid config values for validation
VALID_DEVICES = {"cpu", "cuda", "auto", "mps"}
VALID_COMPUTE_TYPES = {
    "int8", "int8_float16", "int8_float32", "int16",
    "float16", "float32", "bfloat16", "auto",
}


VALID_ENGINES = {"whisper", "parakeet", "apple-streaming"}


# Word tokenizer used by the apple-streaming subsumption check. Word-level
# comparison survives the minor punctuation changes Apple makes between
# transcription passes ("OK, nice" vs "OK nice.").
_SFS_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
def _sfs_norm_words(s: str) -> list:
    return _SFS_WORD_RE.findall(s.lower())


def _sfs_head_differs(shown: str, text: str) -> bool:
    """True when the transcript's first two words don't match the live text's.
    The last shown word may still be growing, so it only has to be a prefix."""
    head, words = _sfs_norm_words(shown)[:2], _sfs_norm_words(text)
    if not head:
        return False
    if words[:len(head) - 1] != head[:-1] or len(words) < len(head):
        return True
    return not words[len(head) - 1].startswith(head[-1])


def _default_input_name() -> str:
    """Name of the system default input, which AVAudioEngine records from."""
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio
        dev = AVCaptureDevice.defaultDeviceWithMediaType_(AVMediaTypeAudio)
        return str(dev.localizedName()) if dev else "no input device"
    except Exception:
        return "unknown input"


def _mic_live(samples, rate: float) -> bool:
    """True when the last 50 ms carry real input. A cold mic's warm-up decays to
    digital silence (< -100 dBFS), which no live mic's noise floor reaches."""
    w = max(1, int(rate / 100))
    tail = samples[-5 * w:]
    if len(tail) < w:
        return False
    for i in range(0, len(tail) - w + 1, w):
        seg = tail[i:i + w]
        if sum(v * v for v in seg) / len(seg) < 1e-10:
            return False
    return True


def _default_input_transport() -> bytes:
    """CoreAudio transport FourCC of the default input (b"bltn", b"usb ", b"blue"...)."""
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio
        dev = AVCaptureDevice.defaultDeviceWithMediaType_(AVMediaTypeAudio)
        return int(dev.transportType()).to_bytes(4, "big") if dev else b""
    except Exception:
        return b""


DIAG_FILE = (os.path.expanduser("~/Library/Logs/whisper-hotkey/diag.log") if IS_MACOS
             else os.path.join(RUNTIME_DIR, "whisper-hotkey-diag.log"))


def _input_devices() -> list:
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio
        return [str(d.localizedName()) for d in AVCaptureDevice.devicesWithMediaType_(AVMediaTypeAudio)]
    except Exception as exc:
        return [f"unavailable: {exc!r}"]


def _auth_states() -> str:
    """Mic and Speech Recognition grants as the daemon's own process sees them."""
    out = []
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio
        out.append(f"mic={AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio)}")
    except Exception as exc:
        out.append(f"mic=? ({exc!r})")
    try:
        from Speech import SFSpeechRecognizer
        out.append(f"speech={SFSpeechRecognizer.authorizationStatus()}")
    except Exception as exc:
        out.append(f"speech=? ({exc!r})")
    return " ".join(out) + "  (3=authorized)"


def _run_text(cmd: list, timeout: float = 5) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as exc:
        return f"{cmd[0]} failed: {exc!r}"


def write_diag(reason: str, summary: str) -> None:
    """Append a system snapshot for a failed recording to DIAG_FILE.

    Failures are intermittent and the evidence (who holds the mic, which
    inputs exist) is gone minutes later, so capture it at failure time. Runs
    on a thread because pmset/ps take a moment and the main loop must keep
    pumping SFSpeech callbacks.
    """
    log_tail = ""
    try:
        with open(LOG_FILE, "rb") as f:
            f.seek(max(0, os.path.getsize(LOG_FILE) - 6000))
            log_tail = f.read().decode("utf-8", "replace")
    except OSError:
        pass
    devices, auth = _input_devices(), _auth_states()

    def work():
        try:
            os.makedirs(os.path.dirname(DIAG_FILE), exist_ok=True)
            apps = _run_text(["pgrep", "-lfi", "zoom.us|Microsoft Teams|Google Chrome$|FaceTime|Slack|Webex|OBS"])
            body = [
                f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} {reason} =====",
                summary,
                f"input devices: {devices}",
                f"default input: {_default_input_name()}",
                f"auth: {auth}",
                f"mic-capable apps running:\n{apps}",
                "power assertions (coreaudiod 'audio-in' = something is recording):",
                _run_text(["pmset", "-g", "assertions"]),
                "last log lines:",
                "\n".join(log_tail.splitlines()[-40:]),
                "",
            ]
            with open(DIAG_FILE, "a") as f:
                f.write("\n".join(body) + "\n")
            logger.info(f"[diag] snapshot written to {DIAG_FILE}")
        except Exception as exc:
            logger.warning(f"[diag] could not write snapshot: {exc!r}")

    threading.Thread(target=work, daemon=True).start()


def _pump_run_loop(seconds: float) -> None:
    """Run the main CFRunLoop so SFSpeech callbacks are delivered."""
    try:
        import CoreFoundation as CF
    except ImportError:
        time.sleep(seconds)
        return
    CF.CFRunLoopRunInMode(CF.kCFRunLoopDefaultMode, seconds, False)


def validate_config() -> None:
    """Validate all config values at startup. Exit with clear error on invalid values."""
    errors = list(_ENV_ERRORS)

    if ENGINE not in VALID_ENGINES:
        errors.append(f"ENGINE='{ENGINE}' invalid. Valid: {sorted(VALID_ENGINES)}")

    if ENGINE == "whisper":
        # Ask faster-whisper itself so new names (large-v3-turbo, ...) pass;
        # a "/" means an HF repo id or local model dir, which it also loads.
        try:
            from faster_whisper import available_models
            known = set(available_models())
        except ImportError:
            known = None
            errors.append("ENGINE=whisper but faster-whisper is not installed")
        if known is not None and WHISPER_MODEL not in known and "/" not in WHISPER_MODEL:
            errors.append(f"WHISPER_MODEL='{WHISPER_MODEL}' not recognized. Valid: {sorted(known)}")

        if DEVICE not in VALID_DEVICES:
            errors.append(f"DEVICE='{DEVICE}' invalid. Valid: {sorted(VALID_DEVICES)}")

        if COMPUTE_TYPE not in VALID_COMPUTE_TYPES:
            errors.append(f"COMPUTE_TYPE='{COMPUTE_TYPE}' invalid. Valid: {sorted(VALID_COMPUTE_TYPES)}")

    if ENGINE == "parakeet" and PARAKEET_WEIGHTS not in ("q8", "fp32"):
        errors.append(f"PARAKEET_WEIGHTS='{PARAKEET_WEIGHTS}' invalid. Valid: ['fp32', 'q8']")

    if IDLE_TIMEOUT < 0:
        errors.append(f"IDLE_TIMEOUT={IDLE_TIMEOUT} must be >= 0")

    if errors:
        for err in errors:
            logger.error(f"Config error: {err}")
            print(f"Config error: {err}", file=sys.stderr)
        send_notification(f"❌ Config error: {errors[0]}" + (f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""))
        time.sleep(0.3)  # let the notifier process start before we exit
        sys.exit(1)

    logger.info("Config validation passed")

def set_pill_alive(alive: bool) -> None:
    global _pill_alive
    _pill_alive = alive


def _notification_allowed(error: bool) -> bool:
    if not ENABLE_NOTIFICATIONS or NOTIFICATIONS == "none":
        return False
    if error or NOTIFICATIONS == "all":
        return True
    return NOTIFICATIONS == "auto" and not _pill_alive


def send_notification(message: str, error: bool = False) -> None:
    """Send desktop notification that replaces previous ones, without
    blocking the caller on the notifier process. Messages starting with ❌
    are errors; the pill already shows routine progress, so those banners
    only appear when it isn't running (see NOTIFICATIONS)."""
    if not _notification_allowed(error or message.startswith("❌")):
        return
    if IS_MACOS:
        # Text goes in as an argument: interpolating it into the script broke
        # on any quote in the transcript and let dictated text run AppleScript.
        cmd = ['osascript',
               '-e', 'on run argv',
               '-e', 'display notification (item 1 of argv) with title "Voice Transcription"',
               '-e', 'end run',
               message]
    else:
        cmd = ['notify-send', '-t', '1500', '-r', str(NOTIFICATION_ID), 'Voice Transcription', message]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        pass  # notify tool not installed


def alert_failure(message: str, audio_path: str = None) -> None:
    """Loud failure: error sound, a notification that stays up, and the
    recording copied to FAILED_AUDIO_DIR so the dictation isn't lost.
    A plain send_notification() vanished after 1.5 s, so failed dictations
    looked like the hotkey silently dropping them."""
    saved = None
    if audio_path and os.path.exists(audio_path):
        try:
            import shutil
            os.makedirs(FAILED_AUDIO_DIR, exist_ok=True)
            saved = os.path.join(FAILED_AUDIO_DIR, time.strftime("%Y%m%d-%H%M%S") + os.path.splitext(audio_path)[1])
            shutil.copy2(audio_path, saved)
            logger.error(f"Failed recording saved to {saved}")
        except OSError as e:
            logger.error(f"Could not save failed recording: {e}")
    play_sound(SOUND_ERROR)
    body = message + (f"\nRecording saved: {saved}" if saved else "")
    if IS_MACOS:
        cmd = ['osascript', '-e', 'on run argv',
               '-e', 'display notification (item 1 of argv) with title "Transcription FAILED"',
               '-e', 'end run', body]
    else:
        cmd = ['notify-send', '-u', 'critical', '-r', str(NOTIFICATION_ID), 'Transcription FAILED', body]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        pass


def _preview(text: str, limit: int = 50) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def play_sound(sound_file: str) -> None:
    """Play a sound file (non-blocking, fails silently)."""
    if not sound_file or not os.path.exists(sound_file):
        return
    try:
        cmd = ['afplay', sound_file] if IS_MACOS else ['paplay', sound_file]
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        pass


def start_looping_sound(sound_file: str):
    """Replay sound_file until the returned stop() is called.

    Stops only our own player: a blanket `pkill afplay` also cut off any
    other audio the user had playing through afplay (e.g. TTS readouts).
    """
    if not sound_file or not os.path.exists(sound_file):
        return lambda: None
    player = 'afplay' if IS_MACOS else 'paplay'
    stopped = threading.Event()
    current: list = [None]

    def loop():
        while not stopped.is_set():
            try:
                proc = subprocess.Popen([player, sound_file],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                return
            current[0] = proc
            if stopped.is_set():  # stop() ran between the check and Popen
                proc.terminate()
            proc.wait()

    threading.Thread(target=loop, daemon=True, name="looping-sound").start()

    def stop():
        stopped.set()
        if current[0] is not None:
            current[0].terminate()

    return stop


# ---------------------------------------------------------------------------
# Feature 7: Waybar/Polybar status integration
# ---------------------------------------------------------------------------

_status: dict = {}
_status_lock = threading.Lock()


def update_status(state: str, **kwargs) -> None:
    """Write daemon state to the JSON status file read by the overlay and
    waybar/polybar.

    Fields: state (loading|recording|processing|transcribing|idle|error),
    timestamp (changes every write), and optional outcome (done|sent|copied|
    empty|no_signal|error), message, warning, live_text, level (0-1), input,
    started_at, last_text. A write replaces the previous one, except while
    recording, where partial updates keep the other fields. Results always end
    in idle or error so readers that only know those two keep working.
    """
    global _status
    with _status_lock:
        base = _status if (state == "recording" and _status.get("state") == "recording") else {}
        merged = {**base, "state": state, "timestamp": time.time(), **kwargs}
        _status = {k: v for k, v in merged.items() if v is not None}
        try:
            tmp_path = STATUS_FILE + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(_status, f)
            os.replace(tmp_path, STATUS_FILE)
        except OSError as e:
            logger.debug(f"Failed to write status file: {e}")


_SUCCESS_OUTCOMES = ("done", "sent", "copied")


def finish(outcome: str, message: str, quiet: bool = False, notify: Optional[str] = None, **extra) -> None:
    """The one exit for every dictation result: pill state, sound and banner.

    Results end in idle (done/sent/copied/empty) or error (no_signal/error).
    `quiet` is for accidental taps: back to idle with no message, sound or banner.
    """
    if quiet:
        update_status("idle")
        return
    ok = outcome in _SUCCESS_OUTCOMES
    update_status("idle" if outcome in _SUCCESS_OUTCOMES + ("empty",) else "error",
                  outcome=outcome, message=message, **extra)
    play_sound(SOUND_PASTE if ok else SOUND_ERROR)
    send_notification(notify if notify is not None else message, error=not ok and outcome != "empty")


def cleanup_status() -> None:
    """Remove status file on daemon shutdown."""
    try:
        os.remove(STATUS_FILE)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.debug(f"Failed to remove status file: {e}")


def _evdev_shift_keys():
    """Yield (device path, key code) for each Left/Right Shift that is down on a keyboard evdev node."""
    import fcntl
    import glob
    # EVIOCGKEY(len) = _IOC(_IOC_READ, 'E', 0x18, len): bitmask of keys currently down
    key_bytes = 96  # KEY_MAX (0x2ff) / 8, rounded up
    eviocgkey = (2 << 30) | (key_bytes << 16) | (ord('E') << 8) | 0x18
    links = glob.glob("/dev/input/by-id/*-event-kbd") + glob.glob("/dev/input/by-path/*-event-kbd")
    for path in sorted({os.path.realpath(p) for p in links}):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            state = fcntl.ioctl(fd, eviocgkey, bytes(key_bytes))
        except OSError:
            continue
        finally:
            os.close(fd)
        for code in (42, 54):  # KEY_LEFTSHIFT, KEY_RIGHTSHIFT
            if state[code // 8] & (1 << (code % 8)):
                yield path, code


def _evdev_shift_held() -> bool:
    """True if Left/Right Shift is down on any keyboard evdev node we can open."""
    return next(_evdev_shift_keys(), None) is not None


def _evdev_release_shift() -> bool:
    """Lift a Shift the user is still holding, so the next key arrives unshifted. True if one was lifted.

    A virtual keyboard (ydotool) can't release a key that is down on another keyboard: the
    compositor counts presses across the seat. Writing the key-up to the keyboard's own evdev
    node does (needs write access, same uaccess rule as reading). The real key-up later is a
    no-op, and Shift comes back with the keyboard's next report while it is still held.
    """
    import struct
    lifted = False
    for path, code in _evdev_shift_keys():
        try:
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as e:
            logger.info(f"Can't lift held Shift on {path}: {e}")
            continue
        try:
            # struct input_event {timeval; u16 type; u16 code; s32 value}: EV_KEY up, then EV_SYN
            os.write(fd, struct.pack("llHHi", 0, 0, 1, code, 0) + struct.pack("llHHi", 0, 0, 0, 0, 0))
            lifted = True
        except OSError as e:
            logger.info(f"Can't lift held Shift on {path}: {e}")
        finally:
            os.close(fd)
    return lifted


def _load_x11():
    x11 = ctypes.cdll.LoadLibrary('libX11.so.6')
    # Untyped, ctypes truncates the 64-bit Display* to a C int.
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    return x11


def is_shift_held() -> bool:
    """Check if Shift is currently held.

    macOS: CGEventSourceFlagsState reads physical modifier key state directly.
    Wayland: asks the keyboards' evdev nodes (EVIOCGKEY); needs read access to them.
    X11: reads X11 keymap directly.
    """
    if IS_MACOS:
        try:
            from Quartz import CGEventSourceFlagsState, kCGEventFlagMaskShift
            # kCGEventSourceStateHIDSystemState (1) = physical key state
            flags = CGEventSourceFlagsState(1)
            return bool(flags & kCGEventFlagMaskShift)
        except Exception:
            return False
    elif SESSION_TYPE == "wayland":
        # XQueryKeymap only sees keys while an XWayland window has focus, so it reads
        # "not held" almost everywhere. evdev reports the physical state regardless.
        return _evdev_shift_held()
    else:
        try:
            x11 = _load_x11()
            display = x11.XOpenDisplay(None)
            if not display:
                return False
            keymap = (ctypes.c_char * 32)()
            x11.XQueryKeymap(display, keymap)
            x11.XCloseDisplay(display)
            # Shift_L = keycode 50, Shift_R = keycode 62
            sl = ord(keymap[50 // 8]) & (1 << (50 % 8))
            sr = ord(keymap[62 // 8]) & (1 << (62 % 8))
            return bool(sl or sr)
        except Exception:
            return False


_shift_seen = threading.Event()
_shift_watch_done = threading.Event()


def start_shift_watch() -> None:
    """Note whether Shift goes down at any point from hotkey-stop until paste.

    Transcription can take seconds (cold start), so checking only at paste time misses a
    Shift that was pressed together with the stop hotkey and released before the paste.
    """
    global _shift_seen, _shift_watch_done
    _shift_watch_done.set()  # retire a watcher left running by a run that never pasted
    seen, done = _shift_seen, _shift_watch_done = threading.Event(), threading.Event()

    def watch():
        while not done.is_set():
            if is_shift_held():
                seen.set()
                return
            time.sleep(0.05)

    threading.Thread(target=watch, daemon=True).start()


def finish_shift_watch() -> bool:
    """Stop watching; True if Shift was seen since start_shift_watch()."""
    _shift_watch_done.set()
    return _shift_seen.is_set()


# Detect session type for clipboard/typing
def detect_session_type():
    """Detect the display server session type."""
    if IS_MACOS:
        return "macos"

    session_type = os.getenv("XDG_SESSION_TYPE", "").lower()
    wayland_display = os.getenv("WAYLAND_DISPLAY")
    x11_display = os.getenv("DISPLAY")

    if session_type == "wayland" or wayland_display:
        detected_session = "wayland"
    elif session_type == "x11" or x11_display:
        detected_session = "x11"
    else:
        logger.warning("Could not detect session type from environment, defaulting to X11")
        detected_session = "x11"

    if detected_session == "wayland":
        has_wl_copy = shutil.which("wl-copy") is not None
        has_ydotool = shutil.which("ydotool") is not None
        if not (has_wl_copy and has_ydotool):
            logger.warning("Wayland session detected but missing tools. Install: wl-clipboard ydotool")
    else:  # X11
        has_xclip = shutil.which("xclip") is not None
        has_xdotool = shutil.which("xdotool") is not None
        if not (has_xclip and has_xdotool):
            logger.warning("X11 session detected but missing tools. Install: xclip xdotool")

    return detected_session

SESSION_TYPE = detect_session_type()
logger.info(f"Using clipboard/typing mode: {SESSION_TYPE}")


# ---------------------------------------------------------------------------
# Feature 1: Silero VAD trimming
# ---------------------------------------------------------------------------

class SileroVad:
    """Silero VAD on onnxruntime CPU: one 512-sample window per call, each
    prefixed by the previous window's last 64 samples (OnnxWrapper's scheme)."""

    WINDOW = 512
    CONTEXT = 64

    def __init__(self):
        import importlib.util
        import numpy as np
        import onnxruntime as rt
        # find_spec() locates the package without running its __init__ (which imports torch).
        spec = importlib.util.find_spec("silero_vad")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("silero-vad package (bundled ONNX model) not installed")
        path = os.path.join(list(spec.submodule_search_locations)[0], "data", "silero_vad_16k_op15.onnx")
        opts = rt.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = rt.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=opts)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        import numpy as np
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT, dtype=np.float32)

    def feed(self, audio, pad_last: bool = False):
        """Speech probability per window of float32 audio, continuing the
        stream. A partial last window is zero-padded if pad_last, else
        left for the caller to resend with the next audio."""
        import numpy as np
        W, C = self.WINDOW, self.CONTEXT
        n_win = -(-len(audio) // W) if pad_last else len(audio) // W
        buf = np.zeros(C + n_win * W, dtype=np.float32)
        buf[:C] = self._context
        m = min(len(audio), n_win * W)
        buf[C:C + m] = audio[:m]
        probs = np.empty(n_win, dtype=np.float32)
        for i in range(n_win):
            out, self._state = self.session.run(
                None, {"input": buf[None, i * W:i * W + C + W], "state": self._state, "sr": self._sr})
            probs[i] = out[0, 0]
        if n_win:
            self._context = buf[-C:].copy()
        return probs

    def probs(self, audio):
        """Whole clip from a fresh state, last window zero-padded."""
        self.reset()
        return self.feed(audio, pad_last=True)


def speech_timestamps(probs, n_samples: int, threshold: float = 0.5) -> list:
    """silero_vad.get_speech_timestamps() segment logic at its defaults
    (min speech 250 ms, min silence 100 ms, pad 30 ms, no max length),
    on per-window probs. Returns [{'start', 'end'}] in samples."""
    import numpy as np
    W = SileroVad.WINDOW
    min_speech, min_silence, pad = SAMPLE_RATE * 0.25, SAMPLE_RATE * 0.1, SAMPLE_RATE * 0.03
    neg_threshold = max(threshold - 0.15, 0.01)
    triggered, speeches, current, temp_end = False, [], {}, 0
    # .tolist() gives Python floats like the package's .item(); comparing
    # np.float32 would round neg_threshold to float32 (0.35 -> 0.34999999).
    for i, p in enumerate(np.asarray(probs, dtype=np.float32).tolist()):
        cur = W * i
        if p >= threshold and temp_end:
            temp_end = 0
        if p >= threshold and not triggered:
            triggered = True
            current["start"] = cur
            continue
        if p < neg_threshold and triggered:
            if not temp_end:
                temp_end = cur
            if cur - temp_end < min_silence:
                continue
            current["end"] = temp_end
            if current["end"] - current["start"] > min_speech:
                speeches.append(current)
            current, temp_end, triggered = {}, 0, False
    if current and n_samples - current["start"] > min_speech:
        current["end"] = n_samples
        speeches.append(current)
    for i, s in enumerate(speeches):
        if i == 0:
            s["start"] = int(max(0, s["start"] - pad))
        if i != len(speeches) - 1:
            gap = speeches[i + 1]["start"] - s["end"]
            if gap < 2 * pad:
                s["end"] += int(gap // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - gap // 2))
            else:
                s["end"] = int(min(n_samples, s["end"] + pad))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - pad))
        else:
            s["end"] = int(min(n_samples, s["end"] + pad))
    return speeches


_vad_model = None


def _get_vad_model():
    """Lazy-load Silero VAD once (~30 ms); call at daemon start to keep it
    off the first dictation."""
    global _vad_model
    if _vad_model is None:
        _vad_model = SileroVad()
        logger.info("Silero VAD model loaded (onnxruntime CPU)")
    return _vad_model


def vad_trim_audio(audio_path: str, stream=None) -> Optional[str]:
    """Trim leading/trailing silence using Silero VAD. Returns None if no speech.
    With the recording's VadStream, only the windows it hasn't seen are run."""
    if not ENABLE_VAD:
        return audio_path

    try:
        import numpy as np
        model = _get_vad_model()
    except ImportError as e:
        logger.warning("Silero VAD unavailable (%s), skipping VAD", e)
        return audio_path

    try:
        with wave.open(audio_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        samples = np.frombuffer(raw, dtype=np.int16)
        if stream is not None and stream.start == 0 and not stream.failed:
            probs = stream.finish(samples)
        else:
            probs = model.probs(samples.astype(np.float32) / 32768.0)
        speech_timestamps_ = speech_timestamps(probs, len(samples), threshold=VAD_THRESHOLD)

        if not speech_timestamps_:
            logger.info("VAD: no speech detected, skipping transcription")
            finish("empty", "No speech detected")
            return None

        # Trim with 0.3s padding to preserve trailing consonants/words
        pad = int(0.3 * SAMPLE_RATE)
        start = max(0, speech_timestamps_[0]["start"] - pad)
        end = min(len(samples), speech_timestamps_[-1]["end"] + pad)

        trimmed = samples[start:end].tobytes()
        with wave.open(audio_path, "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(sampwidth)
            wf.setframerate(framerate)
            wf.writeframes(trimmed)

        duration_before = len(samples) / SAMPLE_RATE
        duration_after = (end - start) / SAMPLE_RATE
        logger.info(
            "VAD: trimmed %.2fs -> %.2fs (%.0f%% removed)",
            duration_before,
            duration_after,
            (1 - duration_after / duration_before) * 100 if duration_before > 0 else 0,
        )
        return audio_path

    except Exception as e:
        logger.error("VAD trimming failed, using original audio: %s", e)
        return audio_path


# Adaptive stop tail: parecord appends 30 ms chunks that reach the file
# ~40-90 ms after the sound and drops whatever is in flight at SIGINT, so the
# tail is decided from what is already in the file: with no ongoing speech
# in its newest STOP_TAIL_WINDOW, stop after STOP_TAIL_MIN; otherwise keep
# reading until STOP_TAIL_QUIET of non-speech has landed, at most
# TRAILING_SPEECH_DELAY. VadStream runs Silero during the recording too, so
# only the last few windows are left for vad_trim_audio() after the stop.
# The stop hotkey's own clicks (Space just before the stop signal, both
# releases 50-150 ms later) land in the tail and each one restarted the quiet
# wait, so after the press energy alone counts only while it continues the
# speech (a word still being said is contiguous, a key click comes after a
# gap) and only in the first STOP_TAIL_ENERGY_SPAN windows; the quiet wait
# still covers STOP_TAIL_QUIET of audio past the last counted window.

STOP_TAIL_MIN = _env_number("STOP_TAIL_MIN", 0.1, float)        # s after the press, at least
STOP_TAIL_QUIET = _env_number("STOP_TAIL_QUIET", 0.2, float)    # s of non-speech that ends speech
STOP_TAIL_WINDOW = 0.3   # s of newest audio checked for speech at the press
STOP_TAIL_PREROLL = 0.5  # s fed to the VAD before that window to settle its state
STOP_TAIL_ENERGY_DB = 15.0  # windows this far above the noise floor count as speech too
STOP_TAIL_ENERGY_GAP = 1    # ...after the press, only within this many windows of counted speech
STOP_TAIL_ENERGY_SPAN = 4   # ...and only in this many windows (128 ms) after the press


def _wav_data_offset(head: bytes) -> Optional[int]:
    """Offset of the 'data' payload in a WAV header (None if not written yet).
    parecord leaves the data size at 0 until it exits, so callers use the
    file size, not the header, for the amount of audio."""
    import struct
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    i = 12
    while i + 8 <= len(head):
        cid, size = head[i:i + 4], struct.unpack("<I", head[i + 4:i + 8])[0]
        if cid == b"data":
            return i + 8
        i += 8 + size + (size & 1)
    return None


def read_growing_wav(path: str, start: int = 0):
    """int16 mono samples [start:] of a WAV that may still be growing; a
    trailing partial sample is left for the next read."""
    import numpy as np
    try:
        with open(path, "rb") as f:
            off = _wav_data_offset(f.read(4096))
            if off is None:
                return np.zeros(0, dtype=np.int16)
            f.seek(off + 2 * start)
            raw = f.read()
    except OSError:
        return np.zeros(0, dtype=np.int16)
    return np.frombuffer(raw[:len(raw) // 2 * 2], dtype=np.int16)


def _window_db(samples):
    """dBFS energy of each 512-sample window (last one zero-padded)."""
    import numpy as np
    W = SileroVad.WINDOW
    n = -(-len(samples) // W)
    x = np.zeros(n * W, dtype=np.float32)
    x[:len(samples)] = samples
    x = x.reshape(n, W) / 32768.0
    return 10 * np.log10(np.mean(x * x, axis=1) + 1e-12)


def _noise_floor(samples) -> Optional[float]:
    """10th-percentile window energy of the last 30 s, ignoring digital
    silence (noise-gated mics, null sinks) and clamped to >= -70 dBFS so a
    near-silent floor can't turn every breath into speech."""
    import numpy as np
    db = _window_db(samples[-30 * SAMPLE_RATE:])
    db = db[db > -90]
    return max(float(np.percentile(db, 10)), -70.0) if len(db) >= 10 else None


class VadStream:
    """Silero over a WAV that parecord is still writing, from window-aligned
    sample `start`. update() feeds every whole window that has landed; with
    background=True a thread does that every STREAM_POLL s while recording.
    Same windows and state as one pass over the finished file."""

    STREAM_POLL = 0.1

    def __init__(self, path: str, start: int = 0, background: bool = False):
        import numpy as np
        self.path = path
        self.vad = _get_vad_model()
        self.vad.reset()
        self.start = self.pos = start
        self.probs = np.zeros(0, dtype=np.float32)
        self.db = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.failed = False
        if background:
            self._thread = threading.Thread(target=self._run, name="vad-stream", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.STREAM_POLL):
            try:
                self.update()
            except Exception as e:      # never break a recording over VAD
                logger.warning(f"VAD stream update failed: {e}")
                self.failed = True      # vad_trim_audio redoes the whole file
                return

    def _feed(self, samples, pad_last: bool = False) -> None:
        import numpy as np
        W = self.vad.WINDOW
        n = len(samples) if pad_last else len(samples) // W * W
        if n:
            chunk = samples[:n]
            self.probs = np.concatenate([self.probs, self.vad.feed(chunk.astype(np.float32) / 32768.0, pad_last)])
            self.db = np.concatenate([self.db, _window_db(chunk)])
            self.pos += n

    def update(self) -> None:
        with self._lock:
            self._feed(read_growing_wav(self.path, self.pos))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1)

    def finish(self, samples):
        """Probs of the whole finished recording (`samples`: all its int16
        audio; needs start=0), feeding what hasn't been seen yet."""
        self.stop()
        with self._lock:
            self._feed(samples[self.pos:], pad_last=True)
            return self.probs

    def _speech(self, first_window: int, press_window: int, floor: Optional[float]):
        """(speech, silero, energy) masks of the windows from first_window on.
        A window is speech if Silero >= VAD_THRESHOLD or its energy is >=
        floor + STOP_TAIL_ENERGY_DB, except that after press_window (the
        windows in the file at the press) energy alone counts only within
        STOP_TAIL_ENERGY_GAP windows of the previous speech window and the
        first STOP_TAIL_ENERGY_SPAN windows."""
        import numpy as np
        sil = self.probs >= VAD_THRESHOLD
        en = (self.db >= floor + STOP_TAIL_ENERGY_DB if floor is not None
              else np.zeros(len(sil), dtype=bool))
        speech = sil | en
        idx = np.nonzero(speech[:press_window])[0]
        last = idx[-1] if len(idx) else -len(sil) - 2
        for k in range(press_window, len(sil)):
            if sil[k] or (en[k] and k - last <= STOP_TAIL_ENERGY_GAP + 1
                          and k - press_window < STOP_TAIL_ENERGY_SPAN):
                last = k
            else:
                speech[k] = False
        return speech[first_window:], sil[first_window:], en[first_window:]

    def speech_ongoing(self, first_window: int, press_window: int, floor: Optional[float]) -> bool:
        """A speech window (see _speech) and less than STOP_TAIL_QUIET of
        windows under the off-threshold since the last one."""
        import numpy as np
        off = max(VAD_THRESHOLD - 0.15, 0.01)
        speech, _, _ = self._speech(first_window, press_window, floor)
        idx = np.nonzero(speech)[0]
        if not len(idx):
            return False
        after = self.probs[first_window + idx[-1] + 1:]
        quiet = np.nonzero(after < off)[0]
        ms_per_win = 1000 * self.vad.WINDOW / SAMPLE_RATE
        if not len(quiet):              # hovering between the thresholds
            return len(after) * ms_per_win < 1000 * STOP_TAIL_QUIET + 200
        return (len(after) - quiet[0]) * ms_per_win < 1000 * STOP_TAIL_QUIET

    def tail_summary(self, first_window: int, press_window: int, floor: Optional[float]) -> str:
        """Windows flagged by Silero and by energy alone, at the press and
        after it, and how many of them counted as speech, for the log."""
        import numpy as np
        speech, sil, en = self._speech(first_window, press_window, floor)
        split = max(0, press_window - first_window)
        energy_only = en & ~sil

        def part(a, b):
            return (f"silero {int(sil[a:b].sum())}/{int((sil & speech)[a:b].sum())}, "
                    f"energy-only {int(energy_only[a:b].sum())}/{int((energy_only & speech)[a:b].sum())} of {b - a}")
        def last(mask):
            idx = np.nonzero(mask)[0]
            if not len(idx):
                return "none"
            k = idx[-1]
            ms = (k + 1 - split) * 1000 * self.vad.WINDOW / SAMPLE_RATE
            return f"{ms:+.0f} ms by {'silero' if sil[k] else 'energy'}"
        floor_s = "none" if floor is None else f"{floor:.0f} dBFS"
        # The rule before key clicks were handled counted every flagged window.
        return (f"windows flagged/counted at press: {part(0, split)}; after: {part(split, len(sil))}; "
                f"last speech {last(speech)} (every flagged window: {last(sil | en)}); floor {floor_s}")


def _tail_stream(path: str, samples, window_s: float, stream: Optional[VadStream]):
    """(stream, first window to check) for the newest window_s of `samples`."""
    W = SileroVad.WINDOW
    if stream is None:
        start = max(0, len(samples) - int((window_s + STOP_TAIL_PREROLL) * SAMPLE_RATE)) // W * W
        stream = VadStream(path, start)
    else:
        stream.stop()                   # polled synchronously from here on
    stream.update()
    first = max(0, len(samples) - int(window_s * SAMPLE_RATE) - stream.start) // W
    return stream, first


def wait_for_speech_end(path: str, stream: Optional[VadStream] = None,
                        max_tail: float = None, poll: float = 0.01) -> None:
    """Block until the stop tail is done (see top comment). Falls back to
    the fixed TRAILING_SPEECH_DELAY if VAD is off or fails."""
    max_tail = TRAILING_SPEECH_DELAY if max_tail is None else max_tail
    if not ENABLE_VAD:
        time.sleep(max_tail)
        return
    t0 = time.monotonic()
    try:
        samples = read_growing_wav(path)
        floor = _noise_floor(samples)
        stream, first = _tail_stream(path, samples, STOP_TAIL_WINDOW, stream)
        press = len(stream.probs)       # windows in the file at the press
        ongoing = at_press = stream.speech_ongoing(first, press, floor)
        while time.monotonic() - t0 < max_tail and (ongoing or time.monotonic() - t0 < STOP_TAIL_MIN):
            time.sleep(poll)
            if ongoing:
                stream.update()
                ongoing = stream.speech_ongoing(first, press, floor)
        logger.info(f"Stop tail {1000 * (time.monotonic() - t0):.0f} ms "
                    f"(speech at press: {at_press}, still speaking at stop: {ongoing}; "
                    f"{stream.tail_summary(first, press, floor)})")
    except Exception as e:
        logger.warning(f"Adaptive stop tail failed ({e}); using fixed {max_tail}s")
        remaining = max_tail - (time.monotonic() - t0)
        if remaining > 0:
            time.sleep(remaining)


# ---------------------------------------------------------------------------
# Feature 5: Audio normalization
# ---------------------------------------------------------------------------

def normalize_audio(audio_path: str) -> str:
    """Normalize audio to 80% of max amplitude. Skips if near target."""
    if not ENABLE_AUDIO_NORMALIZATION:
        return audio_path

    try:
        with wave.open(audio_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        import numpy as np

        target = int(32767 * 0.8)
        samples = np.frombuffer(raw, dtype=np.int16)
        peak = int(np.max(np.abs(samples.astype(np.int32)))) if samples.size else 0

        if peak == 0:
            logger.info("Normalization: silent audio, skipping")
            return audio_path

        scale = target / peak

        if 0.9 <= scale <= 1.1:
            logger.debug("Normalization: already near target (scale=%.3f), skipping", scale)
            return audio_path

        raw_out = np.clip(samples * scale, -32768, 32767).astype(np.int16).tobytes()

        with wave.open(audio_path, "wb") as wf:
            wf.setnchannels(n_channels)
            wf.setsampwidth(sampwidth)
            wf.setframerate(framerate)
            wf.writeframes(raw_out)

        logger.info("Normalization: scale=%.3f, peak %d -> %d", scale, peak, target)
        return audio_path

    except Exception as e:
        logger.error("Audio normalization failed, using original: %s", e)
        return audio_path


# ---------------------------------------------------------------------------
# Feature 3: Spoken punctuation conversion
# ---------------------------------------------------------------------------

# Multi-word phrases must come before single-word components
SPOKEN_PUNCTUATION = [
    ("new paragraph", "\n\n"),
    ("new line", "\n"),
    ("exclamation mark", "!"),
    ("exclamation point", "!"),
    ("question mark", "?"),
    ("open paren", "("),
    ("close paren", ")"),
    ("semicolon", ";"),
    ("colon", ":"),
    ("comma", ","),
    ("period", "."),
    ("en dash", "\u2013"),
    ("em dash", "\u2014"),
    ("dash", "\u2014"),
    ("hyphen", "-"),
    ("open quote", '"'),
    ("close quote", '"'),
    ("end quote", '"'),
    ("quote", '"'),
]

_SPOKEN_PUNCT_COMPILED = [
    (re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE), replacement)
    for phrase, replacement in SPOKEN_PUNCTUATION
]


def apply_spoken_punctuation(text: str) -> str:
    """Convert spoken punctuation words to their symbol equivalents."""
    if not ENABLE_SPOKEN_PUNCTUATION:
        return text

    for pattern, replacement in _SPOKEN_PUNCT_COMPILED:
        text = pattern.sub(replacement, text)

    # Clean up spacing around punctuation
    text = re.sub(r'\s+([.,!?;:)])', r'\1', text)
    text = re.sub(r'([(])\s+', r'\1', text)
    text = re.sub(r'(^|\s)"(\s+)', r'\1"', text)
    text = re.sub(r'\s+"(\s|$|[.,!?;:)])', r'"\1', text)
    text = re.sub(r' *\n *', '\n', text)

    return text


# ---------------------------------------------------------------------------
# Feature 6: Word replacement dictionary
# ---------------------------------------------------------------------------

def load_replacements() -> Optional[list]:
    """Load word replacement dictionary from JSON file. None means the file is
    unreadable or malformed (callers keep what they had); a missing file is []."""
    try:
        with open(REPLACEMENTS_FILE, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        logger.debug("Replacements file not found: %s", REPLACEMENTS_FILE)
        return []
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to load replacements file %s: %s", REPLACEMENTS_FILE, e)
        return None

    if not isinstance(data, dict):
        logger.warning("Replacements file must contain a JSON object, got %s", type(data).__name__)
        return None

    result = []
    for word, replacement in data.items():
        if not isinstance(replacement, str):
            logger.warning("Replacement for %r must be a string, got %r; skipping", word, replacement)
            continue
        # Lookarounds instead of \b so words that start or end with
        # punctuation ("C++", ".NET") still match.
        compiled = re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.IGNORECASE)
        result.append((compiled, replacement))

    if result:
        logger.info(f"Loaded {len(result)} word replacements from {REPLACEMENTS_FILE}")
    return result


def _mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


_WORD_REPLACEMENTS = load_replacements() or []
_replacements_mtime = _mtime(REPLACEMENTS_FILE)


def apply_word_replacements(text: str) -> str:
    """Apply user-defined word replacements from replacements.json, picking up
    edits without a restart (the daemon can stay up for hours)."""
    global _WORD_REPLACEMENTS, _replacements_mtime
    mtime = _mtime(REPLACEMENTS_FILE)
    if mtime != _replacements_mtime:
        _replacements_mtime = mtime
        loaded = load_replacements()
        if loaded is not None:  # a half-saved file keeps the previous list
            _WORD_REPLACEMENTS = loaded
    for pattern, replacement in _WORD_REPLACEMENTS:
        # Callable so backslashes in the replacement are literal, not group refs.
        text = pattern.sub(lambda _m, r=replacement: r, text)
    return text


# ---------------------------------------------------------------------------
# Feature 2: Clipboard save/restore
# ---------------------------------------------------------------------------

def save_clipboard() -> Optional[bytes]:
    """Save current clipboard contents before overwriting."""
    try:
        if IS_MACOS:
            cmd = ["pbpaste"]
        elif SESSION_TYPE == "wayland":
            cmd = ["wl-paste", "--no-newline"]
        else:
            cmd = ["xclip", "-selection", "clipboard", "-o"]

        result = subprocess.run(cmd, capture_output=True, timeout=2)
        if result.returncode != 0 or not result.stdout:
            return None
        return result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as e:
        logger.debug(f"Could not save clipboard: {e}")
        return None


def restore_clipboard(content: Optional[bytes]) -> None:
    """Restore previously saved clipboard contents."""
    if content is None:
        return

    try:
        if IS_MACOS:
            cmd = ["pbcopy"]
        elif SESSION_TYPE == "wayland":
            cmd = ["wl-copy"]
        else:
            cmd = ["xclip", "-selection", "clipboard"]

        subprocess.run(cmd, input=content, timeout=2, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as e:
        logger.debug(f"Could not restore clipboard: {e}")


# ---------------------------------------------------------------------------
# Feature 4: Paste fallback chain
# ---------------------------------------------------------------------------

def _build_paste_chain() -> list:
    """Build ordered list of paste methods based on session type and available tools."""
    chain = []

    if IS_MACOS:
        chain.append("macos-cgevent")
    elif SESSION_TYPE == "wayland":
        if shutil.which("wtype"):
            chain.append("wtype")
        if shutil.which("ydotool"):
            chain.append("ydotool-clipboard")
    else:
        if shutil.which("xdotool"):
            chain.append("xdotool-type")
            chain.append("xdotool-clipboard")

    return chain


PASTE_CHAIN = _build_paste_chain()
logger.info(f"Paste chain: {PASTE_CHAIN}")


def _log_x_exhaustion_hint(stderr: str) -> None:
    """If stderr shows X11 client exhaustion, log an actionable root-cause hint."""
    if "Maximum number of clients reached" in stderr:
        logger.error(
            "X server is out of client connection slots — another app is likely leaking "
            "X11 connections. Diagnose: lsof -U | grep -c 'X1 ' (256 = maxed). "
            "Fix: restart the offending app (commonly an Electron app like Discord/Slack)."
        )


def _post_event_access() -> Optional[bool]:
    """Whether macOS lets this process post key events (None: can't tell)."""
    try:
        from Quartz import CGPreflightPostEventAccess
        return bool(CGPreflightPostEventAccess())
    except Exception:
        return None


def _copy_to_clipboard(text: str, primary: bool = False) -> bool:
    """Copy text to the system clipboard. False if nothing was copied, so the
    caller never pastes whatever was on the clipboard before.

    primary=True targets the Wayland PRIMARY selection instead (what VTE pastes on Shift+Insert).
    """
    if IS_MACOS:
        # In-process write takes ~1ms; spawning pbcopy took ~50ms.
        try:
            from AppKit import NSPasteboard, NSPasteboardTypeString
            pb = NSPasteboard.generalPasteboard()
            pb.clearContents()
            if pb.setString_forType_(text, NSPasteboardTypeString):
                return True
            logger.warning("NSPasteboard write failed, falling back to pbcopy")
        except ImportError:
            pass
        cmds = [["pbcopy"]]
    elif SESSION_TYPE == "wayland":
        cmds = [["wl-copy", "--primary"] if primary else ["wl-copy"]]
        # On GNOME, wl-copy has to take keyboard focus to set CLIPBOARD (no data-control
        # protocol): the target window lost focus for ~300 ms before every paste. An XWayland
        # owner needs no focus, and mutter hands both selections to Wayland apps.
        if os.environ.get("DISPLAY") and shutil.which("xclip"):
            cmds.insert(0, ["xclip", "-selection", "primary" if primary else "clipboard"])
    else:
        cmds = [["xclip", "-selection", "clipboard"]]
    # xclip/wl-copy fork and keep serving the selection, holding any inherited pipe open —
    # capture_output would block run() until the timeout. Send stderr to a temp file (a file
    # fd never blocks run()) so errors are still captured without hanging on success.
    for cmd in cmds:
        try:
            with tempfile.TemporaryFile() as errf:
                result = subprocess.run(cmd, input=text.encode(), timeout=2,
                                        stdout=subprocess.DEVNULL, stderr=errf, check=False)
                errf.seek(0)
                stderr = errf.read().decode(errors="replace").strip()
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            logger.warning(f"Clipboard copy ({cmd[0]}) failed: {e}")
            continue
        if result.returncode != 0:
            logger.warning(f"Clipboard copy ({cmd[0]}) failed (rc={result.returncode})"
                           + (f": {stderr}" if stderr else ""))
            _log_x_exhaustion_hint(stderr)
            continue
        return True
    return False


def _run_paste_cmd(cmd: list) -> bool:
    """Run a paste subprocess; on failure log its stderr and flag X11 exhaustion. Returns True on success."""
    result = subprocess.run(cmd, timeout=5, capture_output=True, check=False)
    if result.returncode != 0:
        stderr = result.stderr.decode(errors="replace").strip()
        logger.warning(f"Paste command '{cmd[0]}' failed (rc={result.returncode}): {stderr}")
        _log_x_exhaustion_hint(stderr)
    return result.returncode == 0


# Some event around the stop hotkey can take focus off the target window for a few hundred
# ms (seen on GNOME Wayland, mostly on the first dictation after a pause), so a paste sent
# then is lost. Wayland has no API to ask who has focus; AT-SPI does. A helper is started
# when recording stops, keeps the active window cached until "go", then waits until an app
# window is active, printing its name, or "timeout".
# One hung app on the accessibility bus used to stall every paste by 2.5 s (2026-11-02:
# nm-applet and evolution-alarm-notify spinning at 100% CPU): libatspi waits up to 15 s for
# an app's first reply, then 0.8 s per call. Calls are capped at 100 ms and an app that
# times out is skipped. Headless browsers report their windows as active, so they are skipped too.
_FOCUS_WAITER = """
import select, sys, time
import gi; gi.require_version('Atspi', '2.0'); from gi.repository import Atspi
Atspi.set_timeout(100, -1)
skip = set()
def headless(pid):
    try:
        return b'--headless' in open(f'/proc/{pid}/cmdline', 'rb').read()
    except OSError:
        return False
def scan():
    d = Atspi.get_desktop(0)
    for i in range(d.get_child_count()):
        a = d.get_child_at_index(i)
        if a is None:
            continue
        try:
            pid = a.get_process_id()
        except Exception:
            continue
        if pid in skip:
            continue
        if headless(pid):
            skip.add(pid)
            continue
        try:
            for j in range(min(a.get_child_count(), 30)):
                w = a.get_child_at_index(j)
                if w.get_state_set().contains(Atspi.StateType.ACTIVE):
                    return w, f"{a.get_name()} | {w.get_name()[:60]}"
        except Exception:
            skip.add(pid)
    return None, None
def is_active(w):
    try:
        return w is not None and w.get_state_set().contains(Atspi.StateType.ACTIVE)
    except Exception:
        return False
win, name = scan()
born = time.time()
while not select.select([sys.stdin], [], [], 0.1)[0]:
    if time.time() - born > 20:
        sys.exit()
    if not is_active(win):
        win, name = scan()
if not sys.stdin.readline():
    sys.exit()
start = time.time()
while not is_active(win):
    if time.time() - start > 1.5:
        print("timeout", flush=True)
        sys.exit()
    time.sleep(0.03)
    win, name = scan()
print(f"{name} (waited {time.time() - start:.2f}s)", flush=True)
"""
_focus_waiter = None


def start_focus_waiter() -> None:
    """Spawn the focus helper early (Wayland only); see _FOCUS_WAITER."""
    global _focus_waiter
    if SESSION_TYPE != "wayland":
        return
    if _focus_waiter and _focus_waiter.poll() is None:
        _focus_waiter.kill()
        threading.Thread(target=_focus_waiter.wait, daemon=True).start()
    try:
        _focus_waiter = subprocess.Popen(["/usr/bin/python3", "-c", _FOCUS_WAITER],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True)
    except OSError as e:
        logger.debug(f"Focus waiter unavailable: {e}")
        _focus_waiter = None


def wait_for_focus() -> None:
    """Block (max ~2s) until an app window has keyboard focus, so the paste key isn't lost."""
    global _focus_waiter
    proc, _focus_waiter = _focus_waiter, None
    if not proc or proc.poll() is not None:
        return
    # Read just the answer line: waiting for the helper to exit (gi teardown) cost ~60 ms.
    out = None
    try:
        proc.stdin.write("go\n")
        proc.stdin.flush()
        if select.select([proc.stdout], [], [], 2.0)[0]:
            out = proc.stdout.readline()
    except (OSError, ValueError):
        pass
    if out is None:
        proc.kill()
        logger.info("Focus before paste: helper timed out")
    else:
        logger.info(f"Focus before paste: {out.strip() or 'unknown'}")
    threading.Thread(target=proc.wait, daemon=True).start()


def _execute_paste(method: str, text: str) -> bool:
    """Execute a single paste method. Returns True on success.

    Clipboard-based methods expect `text` already on the clipboard."""
    if method == "macos-cgevent":
        try:
            from Quartz import (CGEventCreateKeyboardEvent, CGEventSetFlags,
                                CGEventPost, kCGEventFlagMaskCommand, kCGHIDEventTap)
            if _post_event_access() is False:
                logger.warning("macOS reports no permission to post key events (Accessibility); paste may not land")
            # Cmd+V: keycode 9 = V. CGEvent ignores physical modifiers (e.g. Shift)
            ev = CGEventCreateKeyboardEvent(None, 9, True)
            CGEventSetFlags(ev, kCGEventFlagMaskCommand)
            CGEventPost(kCGHIDEventTap, ev)
            time.sleep(0.05)
            ev = CGEventCreateKeyboardEvent(None, 9, False)
            CGEventSetFlags(ev, kCGEventFlagMaskCommand)
            CGEventPost(kCGHIDEventTap, ev)
            return True
        except Exception as e:
            logger.warning(f"CGEvent Cmd+V failed ({e}), trying osascript fallback")
            result = subprocess.run(
                ['osascript', '-e',
                 'tell application "System Events" to keystroke "v" using {command down}'],
                timeout=5, capture_output=True, check=False)
            if result.returncode == 0:
                logger.info("Pasted via osascript fallback (install pyobjc-framework-Quartz for native path)")
            return result.returncode == 0

    if method == "wtype":
        return _run_paste_cmd(["wtype", "--", text])

    elif method == "ydotool-clipboard":
        # Wayland gives no way to ask which app is focused, so use the one key that pastes
        # everywhere: Shift+Insert. GTK/Chrome/Electron paste CLIPBOARD (set by the caller);
        # VTE terminals (Ptyxis, gnome-terminal) paste PRIMARY, where Ctrl+V would just send ^V.
        _copy_to_clipboard(text, primary=True)
        wait_for_focus()
        return _run_paste_cmd(["ydotool", "key", "42:1", "110:1", "110:0", "42:0"])

    elif method == "xdotool-type":
        return _run_paste_cmd(["xdotool", "type", "--clearmodifiers", "--delay", "0", text])

    elif method == "xdotool-clipboard":
        return _run_paste_cmd(["xdotool", "key", "--clearmodifiers", "ctrl+v"])

    else:
        logger.warning(f"Unknown paste method: {method}")
        return False


def paste_text(text: str) -> tuple:
    """Paste text using fallback chain. Returns (success, method_used).

    Caller must copy `text` to the clipboard first."""
    if PASTE_METHOD != "auto":
        chain = [PASTE_METHOD]
    else:
        chain = PASTE_CHAIN

    if not chain:
        logger.warning(f"No paste methods available for {SESSION_TYPE}")
        return (False, "")

    for method in chain:
        try:
            success = _execute_paste(method, text)
            if success:
                logger.info(f"Pasted with method: {method}")
                return (True, method)
            logger.debug(f"Paste method {method} failed, trying next")
        except Exception as e:
            logger.warning(f"Paste method {method} raised {type(e).__name__}: {e}")

    logger.warning("All paste methods exhausted")
    return (False, "")


# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------

class AudioRecorderDaemon:
    """Non-blocking audio recorder. AVAudioRecorder on macOS, parecord on Linux."""

    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.is_recording = False
        self.recording_start_time: Optional[float] = None
        self.process: Optional[subprocess.Popen] = None
        self.output_file: Optional[str] = None
        self.vad_stream: Optional[VadStream] = None   # Silero over the WAV being recorded (Linux)
        self._av_recorder = None
        # Apple streaming state
        self._av_engine = None
        self._sfs_request = None
        self._sfs_task = None
        self._sfs_recognizer = None
        self._sfs_handler = None
        self._mic_device = "unknown input"
        self._stopping = False             # stop pressed; pill shows Processing
        self._start_error: Optional[str] = None
        self._start_requested = 0.0
        # Warm mic: the engine outlives a dictation; the tap fills the pre-roll ring
        # while not capturing. _tap_lock orders ring flush against live buffers.
        self._tap_lock = threading.Lock()
        self._capturing = False
        self._preroll = collections.deque()   # (buffer, capture host seconds, frames)
        self._preroll_frames = 0
        self._tap_rate = 48000.0
        self._engine_device = None
        self._engine_stale = False         # config change seen; rebuild before reuse
        self._last_tap = 0.0
        self._warm_until = 0.0
        self._chime_pending = False        # cold start: chime once the mic delivers sound
        self._level_enabled = False
        self._level_peak = 0.0             # peak since the last publish
        self._next_publish = 0.0
        self.empty_message = "No speech detected"
        self._reset_sfs_state()

    def _reset_sfs_state(self) -> None:
        self._sfs_stopped = False          # guard against late handler calls
        self._sfs_ending = False           # endAudio sent; don't chain new tasks
        self._sfs_task_done = False        # current task delivered its final/error
        self._sfs_segments: list = []      # finalized per-segment texts
        self._sfs_current_partial: str = ""
        self.live_text: str = ""
        self._mic_buffers = 0
        self._mic_peak = 0.0
        self._mic_t0 = 0.0                 # monotonic time the engine started
        self._mic_first_buf: Optional[float] = None   # s from start to first buffer
        self._capture_lag: Optional[float] = None     # s from start request to the first captured sample
        self._preroll_used = 0.0           # s of pre-press audio handed to the recognizer
        self._mic_sec_peaks: list = []     # peak per second of recording
        self._first_result: Optional[float] = None    # s to first recognizer callback
        self._sfs_errors = 0
        self._engine_events: list = []     # config changes seen while recording
        self._mic_changed = False
        self.silent_input: Optional[str] = None  # device name when the mic delivered no signal

    def start_recording(self) -> bool:
        """Start recording. Returns True on success; a failure shows in the pill."""
        if self.is_recording:
            logger.warning("Already recording, ignoring start request")
            return False
        self._stopping = False
        self._level_enabled = False
        self._start_error = None
        self._start_requested = time.monotonic()  # same clock as AVAudioTime host seconds
        refresh_vocabulary()
        if IS_MACOS:
            self._mic_device = _default_input_name()
            ok = (self._start_recording_apple_streaming() if ENGINE == "apple-streaming"
                  else self._start_recording_macos())
        else:
            ok = self._start_recording_linux()
        if not ok:
            finish("error", self._start_error or "Recording failed to start")
        return ok

    def _publish(self) -> None:
        """Write the recording snapshot (text, input, level, warning). Only the
        main thread calls this: the audio tap and config observer just set
        attributes, so the status file has a single writer."""
        now = time.monotonic()
        self._next_publish = now + 0.2
        state = "processing" if (self._stopping or not self.is_recording) else "recording"
        fields = {"live_text": self.live_text, "started_at": self.recording_start_time}
        if self._mic_device != "unknown input":
            fields["input"] = self._mic_device
        if state == "recording" and self._level_enabled:
            peak, self._level_peak = self._level_peak, 0.0
            fields["level"] = round(max(0.0, min(1.0, (20 * math.log10(peak) + 60) / 60)), 2) if peak > 0 else 0.0
            fields["warning"] = self._warning(now)
        update_status(state, **fields)

    def _warning(self, now: float) -> Optional[str]:
        """What is wrong with the input right now, or None. Visual only: a
        sound here would false-alarm on a healthy but quiet start."""
        if self._mic_changed:
            return "Mic changed, stop and retry"
        elapsed = now - self._mic_t0
        if elapsed < 1.5:
            return None
        if self._mic_buffers == 0:
            return f"No audio from {self._mic_device}"
        if self._mic_peak < MIC_SILENCE_PEAK:
            return f"{self._mic_device} is silent, muted?"
        # Healthy recordings got their first callback up to ~2.75 s in.
        if self._first_result is None and elapsed > 4 and self._mic_peak > 0.02:
            return "Hearing you, no words yet"
        return None

    def tick(self) -> None:
        """Called by the main loop; keeps the level meter and warnings live,
        and closes the warm mic once its window is over."""
        if self._av_engine is not None and not self.is_recording and (
                self._engine_stale or time.monotonic() >= self._warm_until):
            logger.info("[engine] closing warm mic" + (" (input changed)" if self._engine_stale else ""))
            self._close_engine()
        if self._level_enabled and self.is_recording and not self._stopping \
                and time.monotonic() >= self._next_publish:
            self._publish()

    def _start_recording_macos(self) -> bool:
        """Record audio via AVAudioRecorder (native macOS; sidesteps
        PortAudio, whose abort()/stop() path can hang indefinitely on
        CoreAudio HAL state transitions)."""
        try:
            from AVFoundation import AVAudioRecorder
            from Foundation import NSURL
        except ImportError:
            logger.error("AVFoundation not available. Run: pip install pyobjc-framework-AVFoundation")
            send_notification("❌ AVFoundation missing")
            return False

        temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        self.output_file = temp_file.name
        temp_file.close()
        # AVAudioRecorder refuses to overwrite an existing file via this init.
        try:
            os.unlink(self.output_file)
        except OSError:
            pass
        logger.info(f"Created temp audio file: {self.output_file}")

        # kAudioFormatLinearPCM = 'lpcm' FourCC as big-endian uint32
        settings = {
            "AVFormatIDKey": 0x6C70636D,
            "AVSampleRateKey": float(self.sample_rate),
            "AVNumberOfChannelsKey": 1,
            "AVLinearPCMBitDepthKey": 16,
            "AVLinearPCMIsFloatKey": False,
            "AVLinearPCMIsBigEndianKey": False,
        }
        url = NSURL.fileURLWithPath_(self.output_file)
        recorder, err = AVAudioRecorder.alloc().initWithURL_settings_error_(url, settings, None)
        if recorder is None:
            logger.error(f"AVAudioRecorder init failed: {err}")
            self._start_error = "Recording init failed"
            self._cleanup_temp_files()
            return False
        if not recorder.prepareToRecord():
            logger.error("AVAudioRecorder prepareToRecord returned False (mic permission?)")
            self._start_error = "Mic permission needed for skhd in System Settings"
            self._cleanup_temp_files()
            return False
        if not recorder.record():
            logger.error("AVAudioRecorder record returned False")
            self._start_error = "Recording failed to start"
            self._cleanup_temp_files()
            return False

        self._av_recorder = recorder
        self.is_recording = True
        self.recording_start_time = time.time()
        logger.info("Recording started (AVAudioRecorder)")
        play_sound(SOUND_START)
        send_notification("🎤 Recording...")
        self._publish()
        return True

    def _start_recording_linux(self) -> bool:
        """Record audio using parecord (Linux/PulseAudio)."""
        temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        self.output_file = temp_file.name
        temp_file.close()
        logger.info(f"Created temp audio file: {self.output_file}")

        logger.info(f"Starting parecord (rate={self.sample_rate})")
        try:
            self.process = subprocess.Popen(
                [
                    'parecord',
                    '--file-format=wav',
                    '--format=s16le',
                    f'--rate={self.sample_rate}',
                    '--channels=1',
                    '--latency-msec=30',
                    self.output_file
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            # Verify process actually started (short wait to detect immediate failure)
            time.sleep(0.005)
            if self.process.poll() is not None:
                logger.error(f"parecord exited immediately with code {self.process.returncode}")
                send_notification("Recording failed (parecord error)")
                self._cleanup_temp_files()
                return False
        except FileNotFoundError:
            logger.error("parecord not found. Install pulseaudio-utils.")
            self._start_error = "parecord not found"
            self._cleanup_temp_files()
            return False
        except Exception as e:
            logger.error(f"Failed to start parecord: {e}")
            self._start_error = f"Recording failed: {str(e)[:30]}"
            self._cleanup_temp_files()
            return False

        self.is_recording = True
        self.recording_start_time = time.time()
        logger.info(f"Recording started, parecord PID: {self.process.pid}")
        if self.vad_stream is not None:
            self.vad_stream.stop()
        self.vad_stream = None
        if ENABLE_VAD:
            try:
                self.vad_stream = VadStream(self.output_file, background=True)
            except Exception as e:
                logger.warning(f"VAD stream not started: {e}")
        play_sound(SOUND_START)
        send_notification("Recording...")
        self._publish()
        return True

    def _start_recording_apple_streaming(self) -> bool:
        """Start live streaming via SFSpeechRecognizer.

        Pipes the AVAudioEngine input tap directly into
        SFSpeechAudioBufferRecognitionRequest and updates self.live_text
        from the result handler. On stop we return the final text;
        stop_and_process treats this engine as "already transcribed" and
        skips the batch pipeline (VAD → normalize → parakeet/whisper).
        """
        try:
            from Speech import (
                SFSpeechRecognizer,
                SFSpeechRecognizerAuthorizationStatusAuthorized,
                SFSpeechRecognizerAuthorizationStatusNotDetermined,
                SFSpeechRecognizerAuthorizationStatusDenied,
                SFSpeechRecognizerAuthorizationStatusRestricted,
            )
            from AVFoundation import AVAudioEngine
        except ImportError as exc:
            logger.error(f"Apple Speech framework unavailable: {exc}")
            self._start_error = "pyobjc-framework-Speech not installed"
            return False

        status = SFSpeechRecognizer.authorizationStatus()
        if status == SFSpeechRecognizerAuthorizationStatusNotDetermined:
            # First use: actually ask macOS to prompt the user. Wait a few
            # seconds for them to click Allow/Deny; if we never resolve, we
            # abort this recording but the TCC entry is now registered so
            # they can grant it manually next time.
            logger.info("Speech Recognition permission not yet requested; prompting...")
            send_notification("Grant Speech Recognition permission in the prompt")
            done = threading.Event()
            got = [status]

            def _auth_cb(new_status):
                got[0] = new_status
                done.set()

            SFSpeechRecognizer.requestAuthorization_(_auth_cb)
            deadline = time.monotonic() + 15
            while not done.is_set() and time.monotonic() < deadline:
                _pump_run_loop(0.1)
            status = got[0]
            if status != SFSpeechRecognizerAuthorizationStatusAuthorized:
                logger.error(f"Speech Recognition not authorized after prompt (status={status})")
                self._start_error = "Speech Recognition permission required, try again"
                return False
            logger.info("Speech Recognition granted")
        elif status == SFSpeechRecognizerAuthorizationStatusDenied:
            logger.error("Speech Recognition denied by user")
            self._start_error = "Enable Speech Recognition in System Settings > Privacy"
            return False
        elif status == SFSpeechRecognizerAuthorizationStatusRestricted:
            logger.error("Speech Recognition restricted (parental controls / MDM)")
            self._start_error = "Speech Recognition restricted on this Mac"
            return False

        recog = SFSpeechRecognizer.alloc().init()
        if recog is None or not recog.isAvailable():
            logger.error("SFSpeechRecognizer unavailable (Dictation enabled in System Settings?)")
            write_diag("recognizer unavailable", f"recog={recog!r}")
            self._start_error = "Enable Dictation in System Settings > Keyboard"
            return False

        self._reset_sfs_state()
        self._sfs_recognizer = recog

        # SFSpeechRecognizer finalizes its task on extended silence
        # (~1-2 s pause) and on its internal ~60 s limit. When that
        # happens the task stops delivering partials, which the user
        # sees as "my text disappeared when I paused." We handle this by
        # chaining tasks: on isFinal we append the segment's text to
        # self._sfs_segments and immediately start a fresh request+task.
        # The audio tap continues flowing into whichever request is
        # currently installed.
        def handler(result, err):
            # All callback work is wrapped so an unexpected exception
            # doesn't kill the recognizer and leave the daemon in a
            # half-broken state that looks like "nothing happens."
            try:
                self._sfs_handle(result, err)
            except Exception as exc:
                logger.error(f"[sfs] handler crashed: {exc!r}", exc_info=True)

        self._sfs_handler = handler

        self._mic_t0 = time.monotonic()
        engine = self._reuse_warm_engine()
        warm = engine is not None
        self._chime_pending = not warm
        if engine is None:
            engine = self._open_engine()
            if engine is None:
                return False
        self._begin_capture()

        self.is_recording = True
        self.recording_start_time = time.time()
        fmt = engine.inputNode().outputFormatForBus_(0)
        logger.info(f"Recording started (Apple streaming, input: {self._mic_device}, "
                    f"{fmt.sampleRate():.0f} Hz, {fmt.channelCount()} ch, "
                    + (f"warm mic, {self._preroll_used:.2f}s pre-roll)" if warm else "cold mic)"))
        # The chime means "speak now": a cold mic is still silent for ~170 ms, so
        # the tap plays it once real input arrives.
        if warm:
            play_sound(SOUND_START)
        send_notification("🎤 Streaming...")
        self._level_enabled = True
        self._publish()
        return True

    def _open_engine(self):
        """Start AVAudioEngine with the routing tap. Returns it, or None on failure."""
        from AVFoundation import AVAudioEngine, AVAudioTime
        engine = AVAudioEngine.alloc().init()
        inp = engine.inputNode()
        fmt = inp.outputFormatForBus_(0)
        self._tap_rate = fmt.sampleRate() or 48000.0
        self._engine_device = self._mic_device

        def tap(buf, when):
            try:
                host_s = AVAudioTime.secondsForHostTime_(when.hostTime()) if when.isHostTimeValid() else None
            except Exception:
                host_s = None
            self._on_tap(buf, host_s)

        inp.installTapOnBus_bufferSize_format_block_(0, 1024, fmt, tap)

        # A device change (headset connect, call ending, USB hiccup) stops the
        # engine silently; the tap then delivers nothing. Log it when it happens.
        def on_config_change(note):
            ev = f"+{time.monotonic() - self._mic_t0:.1f}s engine running={engine.isRunning()} input={_default_input_name()}"
            self._engine_stale = True
            if self.is_recording:
                self._engine_events.append(ev)
                self._mic_changed = True
            logger.warning(f"[engine] configuration change: {ev}")

        try:
            from Foundation import NSNotificationCenter
            self._engine_observer = NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
                "AVAudioEngineConfigurationChangeNotification", engine, None, on_config_change)
        except Exception as exc:
            self._engine_observer = None
            logger.warning(f"[engine] could not observe config changes: {exc!r}")

        with self._tap_lock:
            self._capturing = False
            self._preroll.clear()
            self._preroll_frames = 0
        self._engine_stale = False
        self._av_engine = engine
        ok, err = engine.startAndReturnError_(None)
        if not ok:
            logger.error(f"AVAudioEngine start failed: {err}")
            write_diag("engine start failed", f"error: {err}")
            self._close_engine()
            self._start_error = "Microphone failed to start"
            return None
        self._last_tap = time.monotonic()
        return engine

    def _reuse_warm_engine(self):
        """The still-running engine from the last dictation, or None (closing a
        stale one) when the input changed or buffers stopped flowing (sleep)."""
        engine = self._av_engine
        if engine is None:
            return None
        why = ("input changed" if self._engine_stale or self._mic_device != self._engine_device
               else "engine stopped" if not engine.isRunning()
               else "no audio for 1s" if time.monotonic() - self._last_tap > 1.0 else None)
        if why is None:
            return engine
        logger.info(f"[engine] warm mic unusable ({why}); restarting it")
        self._close_engine()
        return None

    def _close_engine(self) -> None:
        engine, self._av_engine = self._av_engine, None
        self._remove_engine_observer()
        if engine is not None:
            try:
                engine.stop()
                engine.inputNode().removeTapOnBus_(0)
            except Exception as exc:
                logger.warning(f"AVAudioEngine stop raised: {exc}")
        with self._tap_lock:
            self._capturing = False
            self._preroll.clear()
            self._preroll_frames = 0
        self._engine_stale = False

    def _keep_mic_warm(self, engine_running) -> bool:
        if MIC_WARM_SECONDS <= 0 or not engine_running or self._engine_stale or self._mic_changed:
            return False
        # An open mic drops Bluetooth headsets into low-quality call audio.
        return _default_input_transport() not in (b"blue", b"blea")

    def _begin_capture(self) -> None:
        """Open a recognition request seeded with the pre-roll, then route live audio to it."""
        with self._tap_lock:
            self._new_sfs_task()
            req = self._sfs_request
            for buf, _host_s, _n in self._preroll:
                req.appendAudioPCMBuffer_(buf)
            if self._preroll and self._preroll[0][1] is not None:
                self._capture_lag = self._preroll[0][1] - self._start_requested
            self._preroll_used = self._preroll_frames / self._tap_rate
            self._preroll.clear()
            self._preroll_frames = 0
            self._capturing = True

    def _end_capture(self) -> None:
        with self._tap_lock:
            self._capturing = False

    def _on_tap(self, buf, host_s) -> None:
        """Route one input buffer: into the live request while capturing, else
        into the pre-roll ring. Runs on the engine's tap thread."""
        with self._tap_lock:
            self._last_tap = time.monotonic()
            if not self._capturing:
                n = buf.frameLength()
                self._preroll.append((buf, host_s, n))
                self._preroll_frames += n
                keep = PREROLL_SECONDS * self._tap_rate
                while self._preroll and self._preroll_frames - self._preroll[0][2] >= keep:
                    self._preroll_frames -= self._preroll.popleft()[2]
                return
            r = self._sfs_request
            if r is not None and not self._sfs_stopped:
                r.appendAudioPCMBuffer_(buf)
        # Peak level tells "mic delivered silence" apart from "Apple heard
        # audio but no words" when a recording comes back empty.
        try:
            self._mic_buffers += 1
            now = time.monotonic() - self._mic_t0
            if self._mic_first_buf is None:
                self._mic_first_buf = now
                if self._capture_lag is None and host_s is not None:
                    self._capture_lag = host_s - self._start_requested
            n = buf.frameLength()
            if n:
                samples = buf.floatChannelData()[0][:n]
                if self._chime_pending and _mic_live(samples, self._tap_rate):
                    self._chime_pending = False
                    play_sound(SOUND_START)
                    logger.info(f"[engine] mic live {now:.2f}s after start; start chime")
                peak = max(map(abs, samples))
                if peak > self._mic_peak:
                    self._mic_peak = peak
                if peak > self._level_peak:
                    self._level_peak = peak
                sec = int(now)
                while len(self._mic_sec_peaks) <= sec:
                    self._mic_sec_peaks.append(0.0)
                self._mic_sec_peaks[sec] = max(self._mic_sec_peaks[sec], peak)
        except Exception:
            pass

    def _sfs_handle(self, result, err) -> None:
        """Process one SFSpeechRecognizer callback (partial or final).

        Key invariants this function maintains:
        - ``self._sfs_segments`` holds the finalized, deduplicated
          history of what the user has said so far.
        - ``self._sfs_current_partial`` holds the most recent partial
          transcription from the CURRENT task only.
        - ``self.live_text`` is always segments joined + current_partial,
          and is the thing the overlay shows.

        Two classes of edge case live here:

        1. Apple silently restarts an utterance without firing isFinal.
           Symptom: the next partial is much shorter than the previous
           (or has a different head). We promote the previous partial
           into segments so it isn't lost.

        2. Apple later re-transcribes and delivers a partial/final that
           already contains earlier segments. Symptom: the new word
           tokens start with the concatenation of one or more segments.
           We drop those leading segments so we don't double-count.

        And one more: Apple sometimes fires isFinal with EMPTY text
        (happens when a chained task gets finalized before receiving
        any audio). If we blindly cleared current_partial on every
        final, we'd lose the user's speech. So on empty finals, we
        promote the existing partial into segments instead of clobbering.
        """
        if self._sfs_stopped:
            return
        if self._first_result is None and self._mic_t0:
            self._first_result = time.monotonic() - self._mic_t0
        if err is not None:
            self._sfs_errors += 1
            msg = str(err)
            # 1110 = "No speech detected" — expected when there's a long
            # silence. Log at info so it's findable but not alarming.
            logger.info(f"[sfs] handler err: {msg[:120]}")
            self._sfs_task_done = True
            self._start_next_sfs_segment()
            return
        if result is None:
            return

        text = str(result.bestTranscription().formattedString())
        is_final = bool(result.isFinal())
        prev = self._sfs_current_partial

        # --- 1. Detect utterance restart (Apple silently began a new
        #        utterance; previous partial must be promoted).
        #
        # Refinement guard: head_changed/shrank_a_lot also fire when
        # Apple keeps refining the SAME utterance (e.g.
        # "More smoke smoke test" → "Writing more smoke test"). Distinguish
        # by word-set overlap — refinements share most words, true
        # restarts share few. Without this guard each refinement gets
        # promoted and the final transcript repeats the same idea N times.
        if prev and _sfs_norm_words(prev)[:1] != _sfs_norm_words(text)[:1]:
            logger.info(f"[sfs] {'final' if is_final else 'partial'} changed the first word: {prev!r} → {text!r}")
        if prev and not is_final:
            shrank_a_lot = len(text) < max(3, len(prev) // 2)
            head_changed = len(prev) > 15 and text[:10].lower() != prev[:10].lower()
            if shrank_a_lot or head_changed:
                prev_words = set(_sfs_norm_words(prev))
                new_words_set = set(_sfs_norm_words(text))
                smaller = min(len(prev_words), len(new_words_set))
                overlap = len(prev_words & new_words_set) / smaller if smaller else 0.0
                is_refinement = smaller >= 2 and overlap >= 0.5
                if is_refinement:
                    logger.info(f"[sfs] refinement (overlap={overlap:.2f}); dropping prev partial: {prev!r} → {text!r}")
                    prev = ""
                else:
                    logger.info(f"[sfs] utterance restart; promoting partial to segment: {prev!r}")
                    self._sfs_segments.append(prev)
                    prev = ""

        # --- 2. Detect subsumption (new text contains leading segments)
        new_words = _sfs_norm_words(text)
        accum_len = 0
        n_drop = 0
        for i, seg in enumerate(self._sfs_segments):
            sw = _sfs_norm_words(seg)
            if not sw:
                continue
            if new_words[accum_len:accum_len + len(sw)] == sw:
                accum_len += len(sw)
                n_drop = i + 1
            else:
                break
        if n_drop > 0:
            logger.info(f"[sfs] new text subsumes {n_drop} prior segment(s); dropping")
            self._sfs_segments = self._sfs_segments[n_drop:]

        # --- 3. Finalize or update partial
        if is_final:
            # An empty final means the current task wrapped up without
            # hearing speech. Promote `prev` (if any) instead of
            # overwriting with "" and losing what the user said.
            content = text if text else prev
            if prev and text and _sfs_norm_words(prev) != _sfs_norm_words(text):
                logger.info(f"[sfs] final rewrote the live partial: {prev!r} → {text!r}")
            if content:
                logger.info(f"[sfs] segment final ({len(content)} chars): {content!r}")
                self._sfs_segments.append(content)
            else:
                logger.info("[sfs] empty final (no prev either); nothing promoted")
            self._sfs_current_partial = ""
            self._sfs_task_done = True
            full = " ".join(self._sfs_segments).strip()
            self.live_text = full
            self._publish()
            self._start_next_sfs_segment()
            return

        # Non-final partial path: update partial + live text
        self._sfs_current_partial = text
        full = (" ".join(self._sfs_segments) + " " + text).strip()
        self.live_text = full
        self._publish()

    def _start_next_sfs_segment(self) -> None:
        """Start a fresh SFSpeech request+task after the previous one
        finalized on silence, so recording continues seamlessly."""
        if self._sfs_stopped or self._sfs_ending or self._sfs_recognizer is None:
            return
        self._new_sfs_task()
        logger.info(f"[sfs] started new segment (segments so far: {len(self._sfs_segments)})")

    def _new_sfs_task(self) -> None:
        from Speech import SFSpeechAudioBufferRecognitionRequest, SFSpeechRecognitionTaskHintDictation
        req = SFSpeechAudioBufferRecognitionRequest.alloc().init()
        req.setShouldReportPartialResults_(True)
        # Hint dictation so Apple segments on natural pauses.
        if hasattr(req, "setTaskHint_"):
            req.setTaskHint_(SFSpeechRecognitionTaskHintDictation)
        if hasattr(req, "setRequiresOnDeviceRecognition_"):
            req.setRequiresOnDeviceRecognition_(True)
        if hasattr(req, "setAddsPunctuation_"):
            req.setAddsPunctuation_(True)
        if VOCABULARY_HINTS and hasattr(req, "setContextualStrings_"):
            req.setContextualStrings_(VOCABULARY_HINTS)
        self._sfs_task_done = False
        self._sfs_request = req
        self._sfs_task = self._sfs_recognizer.recognitionTaskWithRequest_resultHandler_(
            req, self._sfs_handler)

    def _remove_engine_observer(self) -> None:
        obs = getattr(self, "_engine_observer", None)
        if obs is not None:
            from Foundation import NSNotificationCenter
            NSNotificationCenter.defaultCenter().removeObserver_(obs)
            self._engine_observer = None

    def _stop_recording_apple_streaming(self) -> Optional[str]:
        """Finalize the streaming recognition and return the text.

        Unlike the batch recorders this doesn't return a file path — it
        returns the transcript directly and stop_and_process knows to
        skip the pipeline.

        Important ordering: DO NOT set _sfs_stopped before endAudio's
        final arrives, or the handler drops the final that carries the
        last word and we paste the previous partial.
        """
        logger.info("Stopping recording (Apple streaming)...")
        self.is_recording = False
        shown_at_stop = self.live_text

        # Give the user a brief tail so the last word reaches the tap. Pump
        # rather than sleep so a silence-final in this window still chains
        # and the tail audio lands in a live request.
        _pump_run_loop(min(TRAILING_SPEECH_DELAY, 0.3))

        engine_running = None
        if self._av_engine is not None:
            try:
                engine_running = bool(self._av_engine.isRunning())
            except Exception as exc:
                logger.warning(f"AVAudioEngine isRunning raised: {exc}")
            if self._keep_mic_warm(engine_running):
                self._end_capture()
                self._warm_until = time.monotonic() + MIC_WARM_SECONDS
            else:
                self._close_engine()
        else:
            self._end_capture()

        self._sfs_ending = True
        if self._sfs_request is not None:
            try:
                self._sfs_request.endAudio()
            except Exception as exc:
                logger.warning(f"endAudio raised: {exc}")

        # isFinal (or an error) is the task's last callback, so stop waiting
        # the moment it lands; the deadline covers a task that never reports.
        t0 = time.monotonic()
        while not self._sfs_task_done and time.monotonic() - t0 < 1.0:
            _pump_run_loop(0.02)
        if not self._sfs_task_done:
            logger.warning("[sfs] no final within 1s of endAudio; using last partial")

        # NOW block any further late callbacks from writing status JSON.
        self._sfs_stopped = True

        # Assemble final text. Prefer finalized segments; fall back to
        # the most recent partial if the last segment didn't finalize
        # in time.
        pieces = list(self._sfs_segments)
        if self._sfs_current_partial and (not pieces or pieces[-1] != self._sfs_current_partial):
            pieces.append(self._sfs_current_partial)
        text = " ".join(pieces).strip()
        # Only the head matters here: the final routinely completes the last word.
        if _sfs_head_differs(shown_at_stop, text):
            logger.warning(f"[sfs] transcript starts differently from the live text shown at the stop press: "
                           f"shown={shown_at_stop!r} transcript={text!r}")

        peak = self._mic_peak
        dbfs = 20 * math.log10(peak) if peak > 0 else float("-inf")
        secs = " ".join(f"{20 * math.log10(p):.0f}" if p > 0 else "-inf" for p in self._mic_sec_peaks)
        duration = time.time() - (self.recording_start_time or time.time())
        fmt_s = lambda v: "never" if v is None else f"{v:.2f}s"
        summary = (f"input={self._mic_device!r} dur={duration:.1f}s buffers={self._mic_buffers} "
                   f"peak={dbfs:.0f}dBFS first_buffer={fmt_s(self._mic_first_buf)} "
                   f"capture_lag={fmt_s(self._capture_lag)} preroll={self._preroll_used:.2f}s "
                   f"first_recognizer_callback={fmt_s(self._first_result)} engine_running_at_stop={engine_running} "
                   f"recognizer_errors={self._sfs_errors} segments={len(self._sfs_segments)} "
                   f"chars={len(text)} config_changes={self._engine_events or 0}")
        logger.info(f"[sfs] summary: {summary}")
        logger.info(f"[sfs] peak dBFS per second: {secs or '(no audio)'}")
        self.silent_input = None
        if not text and peak < MIC_SILENCE_PEAK:
            self.silent_input = self._mic_device
            logger.warning(f"[sfs] no signal from input {self._mic_device!r}; "
                           "mic muted, unplugged, or held by another app?")
        self.empty_message = (f"Heard sound, no words (peak {dbfs:.0f} dB)"
                              if not text and peak >= MIC_SILENCE_PEAK else "No speech detected")
        if not text and duration >= 0.5:
            write_diag("empty recording" + (" (no mic signal)" if self.silent_input else " (mic had signal)"),
                       summary + f"\npeak dBFS per second: {secs or '(no audio)'}")

        # Cleanup
        if self._sfs_task is not None:
            try:
                self._sfs_task.cancel()
            except Exception:
                pass
            self._sfs_task = None
        self._sfs_request = None
        self._sfs_recognizer = None
        self._sfs_handler = None
        self._sfs_segments = []
        self._sfs_current_partial = ""

        logger.info(f"Apple streaming transcript: {len(text)} chars")
        return text or None

    def _cleanup_temp_files(self) -> None:
        """Clean up any temp files created during recording."""
        if self.output_file and os.path.exists(self.output_file):
            try:
                os.unlink(self.output_file)
            except OSError:
                pass
            self.output_file = None

    def stop_recording(self) -> Optional[str]:
        """Stop recording. Returns a WAV path for batch engines, or the
        transcribed text directly for streaming engines."""
        if not self.is_recording:
            logger.warning("Not recording, ignoring stop request")
            return None
        if IS_MACOS:
            if ENGINE == "apple-streaming":
                return self._stop_recording_apple_streaming()
            return self._stop_recording_macos()
        return self._stop_recording_linux()

    def _stop_recording_macos(self) -> Optional[str]:
        """Stop AVAudioRecorder and return the written WAV path.

        AVAudioRecorder.stop() is documented as synchronous and finalizes
        the file on return — typically < 10 ms. No watchdog needed.
        """
        logger.info("Stopping recording (AVAudioRecorder)...")
        self.is_recording = False

        time.sleep(TRAILING_SPEECH_DELAY)

        if self._av_recorder is not None:
            t0 = time.monotonic()
            try:
                self._av_recorder.stop()
            except Exception as exc:
                logger.warning(f"AVAudioRecorder.stop() raised: {exc}")
            logger.info(f"AVAudioRecorder stopped in {time.monotonic()-t0:.3f}s")
            self._av_recorder = None

        if not self.output_file or not os.path.exists(self.output_file):
            logger.error(f"Recording file missing: {self.output_file}")
            return None

        file_size = os.path.getsize(self.output_file)
        if file_size == 0:
            logger.error("Recording file is empty")
            return None

        logger.info(f"Final audio file: {self.output_file} ({file_size} bytes)")
        return self.output_file

    def _stop_recording_linux(self) -> Optional[str]:
        """Stop parecord recording."""
        logger.info("Stopping recording (parecord)...")
        self.is_recording = False

        if self.process:
            wait_for_speech_end(self.output_file, self.vad_stream)
            logger.info(f"Stopping parecord process {self.process.pid}")
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                logger.warning("parecord didn't stop on SIGINT, sending SIGTERM...")
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    logger.warning("parecord didn't terminate, killing...")
                    self.process.kill()
                    self.process.wait()
            logger.info("parecord stopped")
            self.process = None

        if self.output_file and os.path.exists(self.output_file):
            file_size = os.path.getsize(self.output_file)
            logger.info(f"Final audio file: {self.output_file} ({file_size} bytes)")
        else:
            logger.error(f"Audio file not found: {self.output_file}")

        update_status("processing")
        return self.output_file

    def cleanup(self) -> None:
        """Cleanup audio resources."""
        self._close_engine()
        if self._av_recorder is not None:
            try:
                self._av_recorder.stop()
            except Exception:
                pass
            self._av_recorder = None
        if self.vad_stream is not None:
            self.vad_stream.stop()
        if self.process and self.process.poll() is None:
            self.process.terminate()


PARAKEET_MODEL = "nemo-parakeet-tdt-0.6b-v3"


def _parakeet_q8_dir() -> Optional[Path]:
    """Return the 8-bit-weight encoder dir, building it on first use (~10 s once the fp32 model is cached)."""
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    out = cache / "whisper-hotkey" / "parakeet-tdt-0.6b-v3-q8"
    if (out / "encoder-model.q8.onnx").exists():
        return out
    script = Path(__file__).resolve().parent / "scripts" / "quantize-parakeet.py"
    logger.info(f"Building 8-bit Parakeet weights in {out} (one-time)...")
    try:
        r = subprocess.run([sys.executable, str(script), str(out)],
                           capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning(f"8-bit weight build failed: {e}")
        return None
    if r.returncode != 0:
        logger.warning(f"8-bit weight build failed (exit {r.returncode}): {r.stderr.strip()[-800:]}")
        return None
    return out


def _use_cuda_graph_decoder(model, rt, sess_options) -> None:
    """Replay Parakeet's decoder_joint step as a CUDA graph.

    onnx-asr runs decoder_joint once per TDT step (15-100 per dictation) with
    numpy in/out: ~0.5 ms of ORT launch, copy and sync overhead around ~0.1 ms
    of GPU work. With fixed device buffers and two captured graphs (one per
    LSTM state buffer, swapped when a token is emitted) a step takes ~0.27 ms.
    Same tokens, same VRAM. Also sets model.wake_gpu, one ~0.3 ms step.
    """
    import numpy as np

    asr = model.asr
    path = asr._decoder_joint._model_path
    asr._decoder_joint = None  # free the plain session before building its replacement
    sess = rt.InferenceSession(path, sess_options, providers=[
        ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "enable_cuda_graph": "1"})])
    shapes = {i.name: i.shape for i in sess.get_inputs()}
    frame_shape = (1, shapes["encoder_outputs"][1], 1)
    zero_state = np.zeros((shapes["input_states_1"][0], 1, shapes["input_states_1"][2]), np.float32)
    dev = lambda a: rt.OrtValue.ortvalue_from_numpy(a, "cuda", 0)
    frame = dev(np.zeros(frame_shape, np.float32))
    target = dev(np.full((1, 1), asr._blank_idx, np.int32))
    logits = dev(np.zeros((1, 1, 1, sess.get_outputs()[0].shape[-1]), np.float32))
    inputs = {"encoder_outputs": frame, "targets": target, "target_length": dev(np.ones(1, np.int32))}
    outputs = {"outputs": logits, "prednet_lengths": dev(np.ones(1, np.int32))}
    states = [(dev(zero_state), dev(zero_state)) for _ in range(2)]
    graphs = []
    for i in range(2):  # graph i reads state buffer i and writes the other one
        io = sess.io_binding()
        for name, v in {**inputs, "input_states_1": states[i][0], "input_states_2": states[i][1]}.items():
            io.bind_ortvalue_input(name, v)
        for name, v in {**outputs, "output_states_1": states[1 - i][0], "output_states_2": states[1 - i][1]}.items():
            io.bind_ortvalue_output(name, v)
        ro = rt.RunOptions()
        ro.add_run_config_entry("gpu_graph_id", str(i + 1))
        for _ in range(3):  # a regular run, the capture, a replay
            sess.run_with_iobinding(io, ro)
        graphs.append((io, ro))
    blank, vocab, max_tokens = asr._blank_idx, asr._vocab_size, asr._max_tokens_per_step

    def decoding(encoder_out, encoder_out_lens, **kwargs):
        # onnx-asr's _AsrWithTransducerDecoding._decoding without logprobs (unused here)
        for encodings, n in zip(encoder_out, encoder_out_lens):
            enc = np.ascontiguousarray(encodings[:n])
            for s in states:
                s[0].update_inplace(zero_state)
                s[1].update_inplace(zero_state)
            last = np.full((1, 1), blank, np.int32)
            target.update_inplace(last)
            cur, tokens, timestamps = 0, [], []
            t = emitted = 0
            while t < n:
                frame.update_inplace(enc[t].reshape(frame_shape))
                sess.run_with_iobinding(*graphs[cur])
                out = logits.numpy().reshape(-1)
                token = int(out[:vocab].argmax())
                step = int(out[vocab:].argmax())
                if token != blank:
                    cur = 1 - cur
                    tokens.append(token)
                    timestamps.append(t)
                    emitted += 1
                    if token != last[0, 0]:
                        last[0, 0] = token
                        target.update_inplace(last)
                if step > 0:
                    t += step
                    emitted = 0
                elif token == blank or emitted == max_tokens:
                    t += 1
                    emitted = 0
            yield tokens, timestamps, None

    asr._decoder_joint = sess
    asr._decoding = decoding
    model.wake_gpu = lambda: sess.run_with_iobinding(*graphs[0])


def _load_parakeet_cuda(onnx_asr, rt):
    """Load Parakeet on CUDA with the smallest VRAM footprint that keeps speed.

    The fp32 model held ~3.5 GB of a 6 GB card, enough to starve Chrome of GPU
    buffers (black canvases). Measured on a GTX 1660 Super: 8-bit weights plus
    exact-size arena growth and post-run arena shrinkage sit at ~1.2 GB
    steady and ~1.6 GB peak on short clips, with identical transcripts.
    """
    providers = [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
                 "CPUExecutionProvider"]
    logger.info(f"onnxruntime providers: {providers}, weights={PARAKEET_WEIGHTS}")
    # One intra-op thread per session: the heavy ops run on the GPU, and idle
    # pool threads spinning between steps slowed the decode loop (-15 ms on
    # short clips). The 7 resamplers onnx-asr builds go on the CPU: input is
    # always 16 kHz, so they never run, but on CUDA they held 74 MiB of VRAM.
    so = rt.SessionOptions()
    so.intra_op_num_threads = 1
    options = {"providers": providers, "sess_options": so,
               "resampler_config": {"providers": ["CPUExecutionProvider"], "sess_options": so}}
    model = None
    if PARAKEET_WEIGHTS == "q8":
        q8_dir = _parakeet_q8_dir()
        if q8_dir is not None:
            try:
                model = onnx_asr.load_model(PARAKEET_MODEL, q8_dir, quantization="q8", **options)
            except Exception as e:
                logger.warning(f"8-bit weights failed to load ({e}), using fp32")
    if model is None:
        model = onnx_asr.load_model(PARAKEET_MODEL, **options)

    # Attention memory grows with clip length (a 120 s dictation adds ~1 GB),
    # and ORT's arena keeps whatever it grew to. Shrinking the encoder's arena
    # after each run hands that back to the driver; no measurable latency cost.
    encoder = getattr(getattr(model, "asr", None), "_encoder", None)
    if encoder is None:
        logger.warning("onnx-asr encoder session not found; GPU arena will not shrink after runs")
    else:
        shrink = rt.RunOptions()
        shrink.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        run = encoder.run
        encoder.run = lambda output_names, input_feed, run_options=None: run(
            output_names, input_feed, run_options or shrink)
    decoder_path = getattr(getattr(getattr(model, "asr", None), "_decoder_joint", None), "_model_path", None)
    # The graph decoder replaces onnx-asr's private _decoding, so only on the version it was checked against.
    from importlib.metadata import version
    try:
        onnx_asr_version = version("onnx-asr")
    except Exception:
        onnx_asr_version = None
    if decoder_path and onnx_asr_version != "0.10.2":
        logger.info(f"onnx-asr {onnx_asr_version} (not 0.10.2): using its own decode loop")
    elif decoder_path:
        try:
            _use_cuda_graph_decoder(model, rt, so)
        except Exception as e:
            logger.warning(f"CUDA-graph decoder unavailable ({e}); using onnx-asr's decode loop")
        if model.asr._decoder_joint is None:  # rebuilt here, once the failed session is gone
            model.asr._decoder_joint = rt.InferenceSession(decoder_path, so, providers=providers)
    return model


class TranscriptionPipeline:
    """Handles transcription and polishing pipeline."""

    def __init__(self):
        logger.info(f"Initializing TranscriptionPipeline (engine={ENGINE}, model={WHISPER_MODEL}, device={DEVICE}, polishing={ENABLE_POLISHING})")
        self.engine = ENGINE
        self.gpu_used = 0.0  # time.monotonic() of the last GPU call, see wake_gpu()
        self.cuda = False    # Parakeet on CUDA, see warm_up()

        if self.engine == "apple-streaming":
            # No model to load — SFSpeechRecognizer runs inside AudioRecorderDaemon.
            # Pipeline exists only to reuse post_transcribe() for clipboard + paste.
            logger.info("Apple streaming engine — no batch model to load")
        elif self.engine == "parakeet":
            logger.info("Loading Parakeet TDT model via onnx-asr...")
            import onnx_asr
            import onnxruntime as rt
            # CoreMLExecutionProvider crashes on parakeet because the encoder
            # uses external-data (.onnx.data) and CoreML's initializer loses
            # the path: "model_path must not be empty" (reproduced on
            # onnxruntime 1.24.x and 1.25.0). Exclude CoreML but keep every
            # other provider; on macOS it falls back to CPU (~107ms inference
            # on Apple Silicon, so still plenty fast). TensorRT is dropped
            # too: onnxruntime-gpu lists it without its libs installed, and
            # its failed init makes ORT fall back to CUDA without our options.
            available = rt.get_available_providers()
            if "CUDAExecutionProvider" in available:
                self.model = _load_parakeet_cuda(onnx_asr, rt)
                self.cuda = True
            else:
                providers = [p for p in available
                             if p not in ("CoreMLExecutionProvider", "TensorrtExecutionProvider")]
                logger.info(f"onnxruntime providers: {providers}")
                self.model = onnx_asr.load_model(PARAKEET_MODEL, providers=providers)
            logger.info("Parakeet model loaded successfully")
        else:
            from faster_whisper import WhisperModel
            logger.info("Loading Whisper model...")
            try:
                self.whisper = WhisperModel(WHISPER_MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
            except Exception as e:
                if DEVICE != "cpu":
                    logger.warning(f"Failed to load model on {DEVICE}: {e}")
                    logger.warning("Falling back to CPU with int8 compute type")
                    send_notification(f"{DEVICE} failed, falling back to CPU")
                    self.whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
                else:
                    raise
            logger.info("Whisper model loaded successfully")

        if ENABLE_POLISHING:
            logger.info("Initializing OpenAI client...")
            from openai import OpenAI
            self.openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            self.openai = None

        logger.info("TranscriptionPipeline initialized")

    def wake_gpu(self) -> None:
        """Keep the GPU at full clocks while the user is talking.

        After ~16 s without work the GPU drops to its idle clocks (P8, memory
        at 405 instead of 7000 MHz on a GTX 1660 Super) and the next CUDA call
        takes ~15 ms to bring it back. One decoder step when recording starts,
        and every 5 s while it runs, moves that wake-up out of the transcription.
        """
        wake = getattr(getattr(self, "model", None), "wake_gpu", None)
        if wake is None or time.monotonic() - self.gpu_used < 5:
            return
        try:
            wake()
        except Exception as e:
            logger.warning(f"GPU wake-up failed: {e}")
        self.gpu_used = time.monotonic()

    def warm_up(self) -> None:
        """Transcribe silence while the user speaks the first dictation after load.

        CUDA loads kernels lazily, so the first transcription took ~300 ms
        instead of ~90. Two dummy runs (3 s and 9 s of audio, ~0.3 s in total)
        load what typical lengths need.
        """
        if not self.cuda:
            return  # CUDA loads kernels lazily; CPU and CoreML don't need this
        import numpy as np
        started = time.monotonic()
        try:
            for seconds in (3, 9):
                self.model.recognize(np.zeros(SAMPLE_RATE * seconds, np.float32))
        except Exception as e:
            logger.warning(f"Warm-up failed: {e}")
        self.gpu_used = time.monotonic()
        logger.info(f"Warm-up took {self.gpu_used - started:.2f}s")

    def process(self, audio_path: str) -> str:
        """Full pipeline: transcribe + post-process + paste."""
        logger.info(f"Processing audio file: {audio_path}")

        send_notification("Transcribing...")
        update_status("transcribing")
        logger.info(f"Starting transcription (engine={self.engine})...")

        try:
            if self.engine == "parakeet":
                try:
                    raw_text = self.model.recognize(audio_path)
                except Exception as e:
                    # Long clips need ~1 GB more VRAM (attention grows with length);
                    # with Chrome holding ~2 GB of the 6 GB card that can run out.
                    if not (self.cuda and "Failed to allocate memory" in str(e)):
                        raise
                    logger.warning(f"GPU out of memory, retrying on CPU: {e}")
                    send_notification("GPU out of memory, transcribing on CPU...")
                    started = time.monotonic()
                    raw_text = self.cpu_model().recognize(audio_path)
                    logger.info(f"CPU fallback transcription took {time.monotonic() - started:.2f}s")
                self.gpu_used = time.monotonic()
                logger.info(f"Transcription complete ({len(raw_text)} chars)")
            else:
                segments, _ = self.whisper.transcribe(
                    audio_path,
                    beam_size=5,
                    vad_filter=False,  # Disabled - process entire audio without cutting
                    hotwords=", ".join(VOCABULARY_HINTS) or None,
                )
                raw_text = " ".join([seg.text.strip() for seg in segments])
                logger.info(f"Transcription complete ({len(raw_text)} chars)")
        except ValueError as e:
            # Empty audio or no detectable language
            logger.warning(f"ValueError during transcription: {e}")
            finish("empty", "No speech detected")
            return ""
        except Exception as e:
            logger.error(f"Transcription error: {e}", exc_info=True)
            msg = f"Transcription error: {str(e)[:120]}"
            alert_failure(msg, audio_path)
            update_status("error", outcome="error", message=msg[:70], error=str(e)[:100])
            return ""

        return self.post_transcribe(raw_text)

    def cpu_model(self):
        """Parakeet on the CPU, loaded on first use: the fallback when the GPU
        runs out of memory. Same weights as the CUDA model."""
        if getattr(self, "_cpu_model", None) is None:
            import onnx_asr
            logger.info("Loading Parakeet on CPU for GPU-OOM fallback...")
            q8_dir = _parakeet_q8_dir() if PARAKEET_WEIGHTS == "q8" else None
            if q8_dir is not None:
                self._cpu_model = onnx_asr.load_model(PARAKEET_MODEL, q8_dir, quantization="q8",
                                                      providers=["CPUExecutionProvider"])
            else:
                self._cpu_model = onnx_asr.load_model(PARAKEET_MODEL, providers=["CPUExecutionProvider"])
        return self._cpu_model

    def post_transcribe(self, raw_text: str, quiet_empty: bool = False,
                        empty_message: str = "No speech detected") -> str:
        """Everything that happens after we have transcribed text:
        empty-check, spoken-punctuation, GPT polish, word replacements,
        clipboard, auto-paste, shift-to-submit. Called by process() after
        batch transcription; called directly by stop_and_process for
        streaming engines that produce text without a WAV file."""
        if not raw_text or not raw_text.strip():
            logger.warning("Transcription returned empty text")
            finish("empty", empty_message, quiet=quiet_empty)
            return ""

        # Spoken punctuation conversion (before polishing so GPT gets cleaner input)
        transcript = raw_text
        raw_text = apply_spoken_punctuation(raw_text)

        # Polish if enabled
        if ENABLE_POLISHING and self.openai:
            logger.info("Polishing with GPT...")
            try:
                response = self.openai.chat.completions.create(
                    model=OPENAI_MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": "Fix grammar, punctuation, formatting. Return only corrected text."
                        },
                        {"role": "user", "content": raw_text}
                    ],
                    temperature=0.3
                )
                content = response.choices[0].message.content
                final_text = content.strip() if content else raw_text
                logger.info(f"Polished text ({len(final_text)} chars)")
            except Exception as e:
                logger.error(f"GPT polishing error: {e}", exc_info=True)
                final_text = raw_text
        else:
            final_text = raw_text
            logger.info("Skipping polishing (disabled)")

        # Word replacements (after polishing — user's final override)
        final_text = apply_word_replacements(final_text)

        if final_text != transcript:
            logger.info(f"Post-processing changed the text: {transcript!r} → {final_text!r}")

        # Save clipboard before we overwrite it (only when auto-pasting with restore enabled)
        saved_clipboard = save_clipboard() if (AUTO_PASTE and RESTORE_CLIPBOARD) else None

        output_text = final_text + " " if APPEND_SPACE else final_text

        # Copy to clipboard
        logger.info("Copying to clipboard...")
        if not _copy_to_clipboard(output_text):
            logger.warning("Clipboard copy failed, nothing pasted")
            finish("error", "Copy failed, nothing pasted", last_text=final_text[:100])
            return final_text
        logger.info("Copied to clipboard")

        # Auto-paste if enabled
        if AUTO_PASTE:
            # Shift seen since the stop hotkey, or held now (paste itself clears physical
            # modifiers on some platforms, so read it before pasting)
            submit_after_paste = finish_shift_watch() or is_shift_held()
            success, method_used = paste_text(output_text)

            # A failed paste must not press Enter: the field may hold a half-written message.
            if not success:
                finish("error", "Paste failed. The text is on the clipboard", last_text=final_text[:100])
                return final_text

            # If Shift is held during paste, press Enter to submit
            submitted = submit_after_paste or (not IS_MACOS and is_shift_held())
            if submitted:
                logger.info("Shift-to-submit: pressing Enter")
                # Wait for the app to take the paste. On Wayland the app fetches the selection
                # asynchronously, so an Enter sent at once could land before the text. 0.6s was
                # a safe guess that felt slow; raise SUBMIT_DELAY if messages go out empty.
                time.sleep(SUBMIT_DELAY if SUBMIT_DELAY is not None
                           else (0.25 if SESSION_TYPE == "wayland" else 0.2))
                if IS_MACOS:
                    try:
                        from Quartz import (CGEventCreateKeyboardEvent, CGEventSetFlags,
                                            CGEventPost, kCGHIDEventTap)
                        ev = CGEventCreateKeyboardEvent(None, 36, True)
                        CGEventSetFlags(ev, 0)
                        CGEventPost(kCGHIDEventTap, ev)
                        time.sleep(0.05)
                        ev = CGEventCreateKeyboardEvent(None, 36, False)
                        CGEventSetFlags(ev, 0)
                        CGEventPost(kCGHIDEventTap, ev)
                    except Exception:
                        subprocess.run(
                            ['osascript', '-e',
                             'tell application "System Events" to key code 36'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                elif SESSION_TYPE == "wayland":
                    # Still holding Shift would make this Shift+Enter (a new line in chat apps),
                    # so the message only went out once the user had let go in time.
                    if _evdev_release_shift():
                        logger.info("Shift still held: lifted it for the Enter")
                        time.sleep(0.03)
                    subprocess.run(['ydotool', 'key', '28:1', '28:0'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    subprocess.run(['xdotool', 'key', '--clearmodifiers', 'Return'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # xdotool --clearmodifiers re-presses any modifier held when it started (Shift for
            # shift-to-submit, Super from the hotkey). If the user let go meanwhile, that key
            # stays logically down and breaks later shortcuts, so always release them all.
            if not IS_MACOS and SESSION_TYPE != "wayland":
                subprocess.run(['xdotool', 'keyup', 'Shift_L', 'Shift_R', 'Control_L', 'Control_R',
                                'Alt_L', 'Alt_R', 'Super_L', 'Super_R'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # Restore clipboard (only for direct-type methods that don't need clipboard)
            if saved_clipboard is not None and method_used in ("xdotool-type", "wtype"):
                time.sleep(0.1)
                restore_clipboard(saved_clipboard)
            finish("sent" if submitted else "done", "Pasted and sent" if submitted else "Pasted",
                   notify=f"Pasted: {_preview(final_text)}", last_text=final_text[:100])
        else:
            logger.info("Auto-paste disabled")
            paste_key = "Cmd+V" if IS_MACOS else "Ctrl+V"
            finish("copied", f"Copied, press {paste_key}", notify=f"Copied: {_preview(final_text)}",
                   last_text=final_text[:100])

        logger.info("Processing complete")
        return final_text


class TranscriptionDaemon:
    """Background daemon handling recording and transcription."""

    def __init__(self):
        self.recorder = AudioRecorderDaemon()
        self.pipeline = TranscriptionPipeline()
        if ENABLE_VAD:
            try:
                _get_vad_model()
            except Exception as e:
                logger.warning(f"Silero VAD unavailable: {e}")
        self.last_activity_time = time.time()
        self.idle_timeout = IDLE_TIMEOUT

    def _process_audio(self, audio_file: str) -> None:
        """Process recorded audio: VAD -> normalize -> transcribe."""
        try:
            # VAD trimming — skip transcription if no speech. Both steps rewrite the file in place.
            if vad_trim_audio(audio_file, self.recorder.vad_stream) is None:
                return

            # Audio normalization
            normalize_audio(audio_file)

            self.pipeline.process(audio_file)
        finally:
            if self.recorder.vad_stream is not None:
                self.recorder.vad_stream.stop()
                self.recorder.vad_stream = None
            # Cleanup temp file (also when VAD found no speech, which used to leak it)
            if audio_file and os.path.exists(audio_file):
                try:
                    os.unlink(audio_file)
                except OSError:
                    pass

    def start_recording(self) -> bool:
        """Start recording. Returns True on success."""
        started = self.recorder.start_recording()
        if started:
            self.pipeline.wake_gpu()
        return started

    def stop_and_process(self) -> None:
        """Stop recording and process."""
        logger.info("stop_and_process called")
        start_shift_watch()
        start_focus_waiter()
        self.last_activity_time = time.time()  # Update activity time
        if not self.recorder.is_recording:
            # Stale state file (e.g. a failed start); nothing to transcribe.
            logger.warning("Stop requested while not recording; ignoring")
            if _status.get("state") != "error":  # keep a start failure visible
                update_status("idle")
            return
        # Acknowledge the press now: stopping takes up to a second and the
        # pill would otherwise keep showing Recording.
        quiet = time.time() - (self.recorder.recording_start_time or time.time()) < 0.5
        self.recorder._stopping = True
        self.recorder._publish()
        try:
            result = self.recorder.stop_recording()
        except Exception as exc:
            logger.error(f"stop_recording crashed: {exc!r}", exc_info=True)
            finish("error", "Recording stop failed, see log")
            return

        if ENGINE == "apple-streaming":
            # `result` is the text (or None) for streaming engines, not
            # a WAV path. ALWAYS call post_transcribe — it handles empty
            # text correctly (notifies + updates status to idle). The
            # earlier early-return on falsy result was the reason the
            # pill would get stuck on "Recording" when Apple heard
            # nothing.
            if self.recorder.silent_input is not None:
                finish("no_signal", f"No signal from {self.recorder.silent_input}", quiet=quiet)
                logger.info("Processing complete (streaming)")
                return
            try:
                self.pipeline.post_transcribe(result or "", quiet_empty=quiet,
                                              empty_message=self.recorder.empty_message)
            except Exception as exc:
                logger.error(f"post_transcribe crashed: {exc!r}", exc_info=True)
                finish("error", "Transcription failed, see log")
            logger.info("Processing complete (streaming)")
            return

        # Batch engines: result is a WAV path, empty means nothing to do.
        if not result:
            self.recorder._cleanup_temp_files()  # e.g. an empty recording
            finish("empty", "No speech detected", quiet=quiet)
            return
        logger.info("Processing audio synchronously...")
        try:
            self._process_audio(result)
        except Exception as exc:
            logger.error(f"_process_audio crashed: {exc!r}", exc_info=True)
            finish("error", "Transcription failed, see log")
        logger.info("Processing complete")

    def is_idle_timeout_exceeded(self) -> bool:
        """Check if daemon has been idle too long."""
        if self.idle_timeout == 0:
            return False  # Never timeout if set to 0
        idle_time = time.time() - self.last_activity_time
        return idle_time > self.idle_timeout

    def cleanup(self) -> None:
        """Cleanup resources."""
        self.recorder.cleanup()


class SignalWaker:
    """Sleeps the main loop until a signal arrives or the timeout passes.

    signal.set_wakeup_fd makes the C-level handler write each signal number to
    a pipe; on macOS that pipe is a CFRunLoop source, so waiting also delivers
    SFSpeech callbacks. `received` keeps those numbers in arrival order: Python
    runs pending handlers by signal number, so after a long C call a
    start+stop pair would otherwise replay as stop+start.
    """

    def __init__(self):
        self.received = collections.deque()
        self._r, w = os.pipe()
        os.set_blocking(self._r, False)
        os.set_blocking(w, False)
        signal.set_wakeup_fd(w)
        self._cf = None
        if IS_MACOS:
            try:
                import CoreFoundation as CF
            except ImportError:
                return

            def on_readable(fdref, _types, _info):
                self._drain()
                CF.CFFileDescriptorEnableCallBacks(fdref, CF.kCFFileDescriptorReadCallBack)

            fdref = CF.CFFileDescriptorCreate(None, self._r, False, on_readable, None)
            CF.CFFileDescriptorEnableCallBacks(fdref, CF.kCFFileDescriptorReadCallBack)
            src = CF.CFFileDescriptorCreateRunLoopSource(None, fdref, 0)
            CF.CFRunLoopAddSource(CF.CFRunLoopGetCurrent(), src, CF.kCFRunLoopDefaultMode)
            self._cf = (CF, fdref, src, on_readable)  # CF holds no Python refs

    def _drain(self) -> None:
        try:
            while data := os.read(self._r, 512):
                self.received.extend(data)
        except BlockingIOError:
            pass

    def drain(self) -> None:
        self._drain()
        self._rearm()

    def _rearm(self) -> None:
        # CF read callbacks are one-shot. Draining the pipe ourselves can eat
        # the byte CF already signaled for, and it then never calls on_readable
        # (the only place that re-enabled it), so presses waited out the timeout.
        if self._cf is not None:
            CF, fdref = self._cf[0], self._cf[1]
            CF.CFFileDescriptorEnableCallBacks(fdref, CF.kCFFileDescriptorReadCallBack)

    def wait(self, timeout: float) -> None:
        if self._cf is not None:
            self._rearm()
            CF = self._cf[0]
            CF.CFRunLoopRunInMode(CF.kCFRunLoopDefaultMode, timeout, True)
        else:
            select.select([self._r], [], [], timeout)
            self._drain()


def is_replayed_press(sig, pending, recording: bool) -> bool:
    """A start already followed by a queued stop, while idle, is a replayed or
    double press (seen 6-8 ms apart), never intent: it would only record nothing."""
    return sig == signal.SIGUSR2 and not recording and bool(pending) and pending[0] == signal.SIGUSR1


def acquire_daemon_lock(lock_file: str) -> Optional[int]:
    """
    Try to acquire exclusive lock on daemon file.
    Returns file descriptor on success, None if another daemon holds the lock.
    """
    try:
        fd = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # We got the lock - write our PID
            os.ftruncate(fd, 0)
            os.write(fd, str(os.getpid()).encode())
            return fd
        except BlockingIOError:
            # Another process holds the lock
            os.close(fd)
            return None
    except OSError:
        return None


def read_daemon_pid(lock_file: str) -> Optional[int]:
    """Read PID from daemon lock file."""
    try:
        with open(lock_file, 'r') as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError, OSError):
        return None


def spawn_updater() -> None:
    """Run scripts/update.sh in the background; it SIGHUPs us if it pulled an update."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "update.sh")
    try:
        with open(LOG_FILE, "a") as log:
            subprocess.Popen(["bash", script, str(os.getpid())], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=log, start_new_session=True)
    except OSError as e:
        logger.warning(f"Auto-update check failed to start: {e}")


def main():
    """Run daemon in toggle mode (for hotkey integration)."""
    logger.info("=== Daemon started ===")
    logger.info(f"PID: {os.getpid()}")
    os_ver = f"macOS {platform.mac_ver()[0]}" if IS_MACOS else platform.platform()
    logger.info(f"Build: {_run_text(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'log', '-1', '--format=%h %s'])}"
                f" | python {platform.python_version()} | {os_ver}")
    if IS_MACOS:
        logger.info(f"Audio: default input {_default_input_name()!r}, inputs {_input_devices()}, "
                    f"{_auth_states()}, post_events={_post_event_access()}")
    logger.info(f"Config: ENGINE={ENGINE}, ENABLE_POLISHING={ENABLE_POLISHING}, AUTO_PASTE={AUTO_PASTE}, MODEL={WHISPER_MODEL}")

    validate_config()

    # SFSpeechRecognizer callbacks only fire when there is a pumped
    # NSRunLoop backed by an NSApplication. Initialize early so the
    # streaming engine works out of the box. Harmless for other engines.
    if IS_MACOS:
        try:
            from AppKit import NSApplication, NSApplicationActivationPolicyAccessory
            _app = NSApplication.sharedApplication()
            _app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
        except ImportError:
            pass

    if ENABLE_POLISHING and not os.getenv("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY not set but polishing is enabled")
        print("Error: OPENAI_API_KEY not set (required when ENABLE_POLISHING=true)", file=sys.stderr)
        sys.exit(1)

    state_file = os.path.join(RUNTIME_DIR, "whisper-hotkey-state")
    daemon_lock_file = os.path.join(RUNTIME_DIR, "whisper-hotkey-daemon.lock")

    # Install handlers before the lock publishes our PID: the hotkey wrapper
    # signals that PID directly, and an unhandled SIGUSR1/2 terminates us.
    # SIGUSR2 = start, SIGUSR1 = stop. Their handlers do nothing: installing
    # one is what makes Python write the signal to SignalWaker's pipe, which
    # the main loop reads in arrival order.
    shutdown_event = threading.Event()
    signal.signal(signal.SIGUSR2, lambda *_: None)
    signal.signal(signal.SIGUSR1, lambda *_: None)
    signal.signal(signal.SIGHUP, lambda *_: None)  # update.sh pulled new code
    signal.signal(signal.SIGTERM, lambda *_: shutdown_event.set())
    signal.signal(signal.SIGINT, lambda *_: shutdown_event.set())

    # Try to acquire the daemon lock
    lock_fd = acquire_daemon_lock(daemon_lock_file)

    if lock_fd is None:
        # Another daemon is running, send it a signal
        daemon_pid = read_daemon_pid(daemon_lock_file)
        if daemon_pid:
            try:
                # Verify it's still alive
                os.kill(daemon_pid, 0)

                # Daemon is alive, check if we're starting or stopping recording
                if os.path.exists(state_file):
                    # Currently recording, send stop signal
                    logger.info(f"Sending stop signal to daemon PID {daemon_pid}")
                    os.kill(daemon_pid, signal.SIGUSR1)
                    try:
                        os.unlink(state_file)
                    except OSError:
                        pass
                else:
                    # Start new recording
                    logger.info(f"Sending start signal to daemon PID {daemon_pid}")
                    Path(state_file).touch()
                    os.kill(daemon_pid, signal.SIGUSR2)
                sys.exit(0)

            except ProcessLookupError:
                # Daemon died but still holds lock (shouldn't happen with flock)
                logger.warning("Daemon PID exists but process is dead")
                # Try again to acquire lock
                lock_fd = acquire_daemon_lock(daemon_lock_file)
                if lock_fd is None:
                    logger.error("Could not acquire daemon lock")
                    sys.exit(1)
            except OSError as e:
                logger.error(f"Failed to signal daemon: {e}")
                sys.exit(1)
        else:
            logger.error("Could not read daemon PID")
            sys.exit(1)

    # We now hold the lock
    logger.info(f"Acquired daemon lock, PID written to {daemon_lock_file}")

    # Launch status overlay — GTK on Linux, native AppKit on macOS.
    # macOS needs the venv's pyobjc; Linux needs the system python3, since
    # GTK bindings (python3-gi) are a distro package the venv can't see.
    overlay_python = sys.executable if IS_MACOS else (shutil.which("python3") or sys.executable)
    overlay_script = None
    if ENABLE_OVERLAY:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(
            script_dir,
            "whisper-status-macos.py" if IS_MACOS else "whisper-status.py",
        )
        if os.path.exists(candidate):
            overlay_script = candidate

    def spawn_overlay():
        if overlay_script is None:
            return None
        try:
            p = subprocess.Popen(
                [overlay_python, overlay_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            logger.info(f"Started status overlay (PID {p.pid}) from {os.path.basename(overlay_script)}")
            return p
        except Exception as e:
            logger.warning(f"Failed to start status overlay: {e}")
            return None

    waker = SignalWaker()
    overlay_proc = None
    overlay_started = 0.0
    overlay_crashes = 0  # consecutive exits within 5s of launch
    daemon = None
    # Everything after the lock sits inside try/finally so a model-load
    # failure still kills the overlay and releases the lock and state file.
    try:
        overlay_proc, overlay_started = spawn_overlay(), time.monotonic()
        set_pill_alive(overlay_proc is not None)

        # Create state file immediately so extra presses during load send STOP (not START)
        Path(state_file).touch()

        # apple-streaming has no model to load, so its chime would be a ~50ms blip.
        stop_chime = start_looping_sound(SOUND_LOADING) if ENGINE != "apple-streaming" else (lambda: None)
        if ENGINE == "apple-streaming":
            update_status("loading", message="Starting")
            logger.info("Starting apple-streaming engine (no model to load)")
        else:
            update_status("loading", message=f"Loading {ENGINE.capitalize()}")
            send_notification(f"Loading {ENGINE} model…")
            logger.info(f"Loading {ENGINE} model... (this may take a few seconds on first start)")
        try:
            daemon = TranscriptionDaemon()
        finally:
            stop_chime()

        # Drop presses made while the model was loading (impatient extra presses)
        waker.drain()
        waker.received.clear()
        # Re-create state file in case a press during loading deleted it
        Path(state_file).touch()

        def start_recording():
            # A failed start must clear the state file, or the next press
            # would send STOP to an idle daemon instead of retrying.
            if not daemon.start_recording() and not daemon.recorder.is_recording:
                try:
                    os.unlink(state_file)
                except OSError:
                    pass
            daemon.last_activity_time = time.time()

        # Auto-start recording on first launch (the user pressed the hotkey to get here)
        logger.info("Daemon ready, auto-starting first recording...")
        start_recording()
        daemon.pipeline.warm_up()  # runs while the user is talking

        logger.info("Daemon loop started, model loaded and ready")
        next_update_check = 0.0
        update_pending = False

        while not shutdown_event.is_set():
            waker.drain()
            while waker.received and not shutdown_event.is_set():
                sig = waker.received.popleft()
                if is_replayed_press(sig, waker.received, daemon.recorder.is_recording):
                    waker.received.popleft()
                    logger.warning("Dropped a start+stop pair queued in the same pass (replayed press)")
                    continue
                if sig == signal.SIGUSR2:
                    logger.info("Received start recording signal")
                    start_recording()
                elif sig == signal.SIGUSR1:
                    logger.info("Received stop recording signal")
                    daemon.stop_and_process()
                elif sig == signal.SIGHUP:
                    update_pending = True

            if AUTO_UPDATE and time.monotonic() >= next_update_check:
                next_update_check = time.monotonic() + max(AUTO_UPDATE_INTERVAL, 60)
                spawn_updater()

            # Exit rather than re-exec: the next press cold-starts the new code
            # through skhd, which holds the Mic/Speech/Accessibility grants.
            if update_pending and not daemon.recorder.is_recording:
                logger.info("Update installed; exiting so the next press runs it")
                send_notification("Updated. The next press starts the new version")
                break

            if daemon.recorder.is_recording:
                daemon.pipeline.wake_gpu()

            # Check for max recording duration
            if (MAX_RECORDING_SECONDS > 0
                    and daemon.recorder.is_recording
                    and daemon.recorder.recording_start_time
                    and time.time() - daemon.recorder.recording_start_time >= MAX_RECORDING_SECONDS):
                logger.info(f"Max recording duration reached ({MAX_RECORDING_SECONDS}s), auto-stopping")
                send_notification(f"Recording auto-stopped ({MAX_RECORDING_SECONDS}s limit)", error=True)
                try:
                    os.unlink(state_file)
                except OSError:
                    pass
                daemon.stop_and_process()

            # Keep the overlay alive if the user/test killed it, but don't
            # respawn one that crashes on launch every 0.5s forever.
            if overlay_proc is not None and overlay_proc.poll() is not None:
                overlay_crashes = overlay_crashes + 1 if time.monotonic() - overlay_started < 5 else 0
                logger.warning(f"Status overlay exited (code {overlay_proc.returncode})")
                overlay_proc = None
                if overlay_crashes < 3:
                    overlay_proc, overlay_started = spawn_overlay(), time.monotonic()
                else:
                    logger.error("Status overlay keeps crashing on launch; not respawning")
                set_pill_alive(overlay_proc is not None)

            # Check for idle timeout
            if not daemon.recorder.is_recording and daemon.is_idle_timeout_exceeded():
                logger.info(f"Idle timeout exceeded ({daemon.idle_timeout}s), shutting down daemon")
                break

            # Returns early on any signal; the timeout paces the max-duration,
            # overlay and idle checks above, and the level meter while recording.
            daemon.recorder.tick()
            waker.wait(0.2 if daemon.recorder.is_recording else 0.5)

        logger.info("Daemon loop exiting")

    except Exception as e:
        logger.error(f"Unexpected error in main: {e}", exc_info=True)
        send_notification(f"❌ Daemon crashed: {str(e)[:60]}")
    finally:
        logger.info("Cleaning up...")
        if overlay_proc and overlay_proc.poll() is None:
            overlay_proc.terminate()
            logger.info("Terminated status overlay")
        if daemon is not None:
            daemon.cleanup()
        cleanup_status()
        try:
            if os.path.exists(state_file):
                os.unlink(state_file)
                logger.info("Removed state file")
        except OSError:
            pass
        # Unlink while still holding the lock: unlinking after close lets a
        # starting daemon lock the old inode and then lose its lock file.
        try:
            os.unlink(daemon_lock_file)
            logger.info("Removed daemon lock file")
        except OSError:
            pass
        if lock_fd is not None:
            try:
                os.close(lock_fd)
                logger.info("Released daemon lock")
            except OSError:
                pass
        logger.info("=== Daemon exiting ===")


if __name__ == "__main__":
    main()
