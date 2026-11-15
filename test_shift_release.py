"""Shift-to-submit on Wayland while Shift is still held: the daemon lifts the held Shift
(a key-up written to the keyboard's own evdev node) before pressing Enter, so the app gets
Enter and not Shift+Enter.

The kernel test builds a private uinput keyboard and grabs it (EVIOCGRAB), so none of its
events reach the desktop session. Linux only; skipped without access to /dev/uinput and the
test keyboard's event node (udev gives virtual keyboards no user ACL, so run it with sudo).

    sudo venv/bin/python -B test_shift_release.py
"""
import atexit
import fcntl
import glob
import importlib.util
import os
import select
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

_RT = tempfile.mkdtemp(prefix="whisper-hotkey-test-")
atexit.register(shutil.rmtree, _RT, ignore_errors=True)
os.environ["TMPDIR"] = _RT + "/"
os.environ["XDG_RUNTIME_DIR"] = _RT  # Linux runtime dir: keep off the live daemon's log and status
os.environ.update(ENGINE="apple-streaming", AUTO_PASTE="true", ENABLE_POLISHING="false",
                  ENABLE_NOTIFICATIONS="false", ENABLE_OVERLAY="false")

DAEMON = os.getenv("DAEMON_PATH", str(Path(__file__).parent / "transcribe-daemon.py"))
spec = importlib.util.spec_from_file_location("transcribe_daemon_shift", DAEMON)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.excepthook = sys.__excepthook__  # the daemon's hook only logs, hiding test failures

EV_SYN, EV_KEY, KEY_LEFTSHIFT = 0, 1, 42
EVENT = struct.Struct("llHHi")  # struct input_event
UI_SET_EVBIT, UI_SET_KEYBIT, UI_DEV_SETUP = 0x40045564, 0x40045565, 0x405C5503
UI_DEV_CREATE, UI_DEV_DESTROY, EVIOCGRAB = 0x5501, 0x5502, 0x40044590


def _key(code, value):
    return EVENT.pack(0, 0, EV_KEY, code, value) + EVENT.pack(0, 0, EV_SYN, 0, 0)


def _key_events(fd):
    """EV_KEY (code, value) pairs waiting on fd."""
    out = []
    while select.select([fd], [], [], 0.2)[0]:
        data = os.read(fd, EVENT.size * 16)
        for i in range(0, len(data), EVENT.size):
            _, _, etype, code, value = EVENT.unpack_from(data, i)
            if etype == EV_KEY:
                out.append((code, value))
    return out


def test_enter_is_sent_after_lifting_held_shift():
    calls = []
    saved = {n: getattr(mod, n) for n in ("SESSION_TYPE", "IS_MACOS", "_copy_to_clipboard", "paste_text",
                                          "is_shift_held", "finish_shift_watch", "_evdev_release_shift",
                                          "play_sound")}
    saved_run, saved_sleep = mod.subprocess.run, mod.time.sleep
    try:
        mod.SESSION_TYPE, mod.IS_MACOS = "wayland", False
        mod._copy_to_clipboard = lambda text: True
        mod.paste_text = lambda text: (calls.append("paste"), (True, "test"))[1]
        mod.is_shift_held = lambda: True
        mod.finish_shift_watch = lambda: True
        mod._evdev_release_shift = lambda: (calls.append("lift shift"), True)[1]
        mod.subprocess.run = lambda cmd, *a, **k: calls.append(" ".join(cmd))
        mod.play_sound = lambda *a, **k: None
        mod.time.sleep = lambda s: None
        mod.TranscriptionPipeline().post_transcribe("send this")
    finally:
        for n, v in saved.items():
            setattr(mod, n, v)
        mod.subprocess.run, mod.time.sleep = saved_run, saved_sleep
    assert calls == ["paste", "lift shift", "ydotool key 28:1 28:0"], calls


def test_kernel_lifts_a_held_shift():
    if not sys.platform.startswith("linux") or not os.access("/dev/uinput", os.W_OK):
        print("  (skipped: no /dev/uinput access)")
        return
    ui = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
    real_glob = glob.glob
    ev = None
    try:
        fcntl.ioctl(ui, UI_SET_EVBIT, EV_KEY)
        fcntl.ioctl(ui, UI_SET_KEYBIT, KEY_LEFTSHIFT)
        fcntl.ioctl(ui, UI_DEV_SETUP, struct.pack("HHHH80sI", 0x06, 0x1234, 0x5678, 1, b"whisper-hotkey-test", 0))
        fcntl.ioctl(ui, UI_DEV_CREATE)
        sysname = fcntl.ioctl(ui, (2 << 30) | (64 << 16) | (0x55 << 8) | 44, bytes(64)).split(b"\0")[0].decode()
        node = None
        for _ in range(50):  # udev creates the node and its ACL a moment later
            found = real_glob(f"/sys/devices/virtual/input/{sysname}/event*")
            if found and os.access("/dev/input/" + os.path.basename(found[0]), os.R_OK | os.W_OK):
                node = "/dev/input/" + os.path.basename(found[0])
                break
            time.sleep(0.1)
        if node is None:
            print("  (skipped: no access to the test keyboard's event node)")
            return
        ev = os.open(node, os.O_RDONLY | os.O_NONBLOCK)
        fcntl.ioctl(ev, EVIOCGRAB, 1)  # from here on only this test sees the device's events
        glob.glob = lambda pattern: [node] if "by-id" in pattern else []

        os.write(ui, _key(KEY_LEFTSHIFT, 1))  # the user holds Shift
        assert _key_events(ev) == [(KEY_LEFTSHIFT, 1)]
        assert mod._evdev_shift_held()

        assert mod._evdev_release_shift()
        assert _key_events(ev) == [(KEY_LEFTSHIFT, 0)], "the keyboard itself must report Shift up"
        assert not mod._evdev_shift_held()
        assert not mod._evdev_release_shift(), "nothing left to lift"

        os.write(ui, _key(KEY_LEFTSHIFT, 0))  # the user lets go: nothing new to report
        assert _key_events(ev) == []
    finally:
        glob.glob = real_glob
        if ev is not None:
            os.close(ev)
        try:
            fcntl.ioctl(ui, UI_DEV_DESTROY)
        except OSError:
            pass
        os.close(ui)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
