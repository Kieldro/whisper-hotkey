"""Pre-roll routing of the warm apple-streaming mic, with fake buffers (no mic).

The input device needs ~250 ms after a cold start before it delivers sound, which
cost the first word of every dictation; a warm engine keeps the last
PREROLL_SECONDS in a ring and hands it to the recognizer at the press.

    venv/bin/python test_preroll.py
"""
import atexit
import importlib.util
import os
import shutil
import tempfile
from pathlib import Path

_RT = tempfile.mkdtemp(prefix="whisper-hotkey-test-")
atexit.register(shutil.rmtree, _RT, ignore_errors=True)
os.environ["TMPDIR"] = _RT + "/"
os.environ["PREROLL_SECONDS"] = "0.5"


def _load_daemon_module():
    spec = importlib.util.spec_from_file_location(
        "transcribe_daemon_preroll", Path(__file__).parent / "transcribe-daemon.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeBuf:
    def __init__(self, tag, frames=10):
        self.tag, self.n = tag, frames

    def frameLength(self):
        return self.n

    def floatChannelData(self):
        return [[0.1] * self.n]


class FakeRequest:
    def __init__(self):
        self.got = []

    def appendAudioPCMBuffer_(self, buf):
        self.got.append(buf.tag)


def _recorder(mod):
    rec = mod.AudioRecorderDaemon()
    rec._tap_rate = 100.0          # 10-frame buffers = 0.1 s each
    rec._new_sfs_task = lambda: setattr(rec, "_sfs_request", FakeRequest())
    return rec


def test_preroll_reaches_recognizer_before_live_audio():
    mod = _load_daemon_module()
    rec = _recorder(mod)
    for i in range(8):                          # 0.8 s of audio before the press
        rec._on_tap(FakeBuf(f"pre{i}"), 100.0 + i * 0.1)
    rec._start_requested = 100.8
    rec._begin_capture()
    rec._on_tap(FakeBuf("live0"), 100.8)
    got = rec._sfs_request.got
    assert got == ["pre3", "pre4", "pre5", "pre6", "pre7", "live0"], got
    assert abs(rec._preroll_used - 0.5) < 1e-9, rec._preroll_used
    assert abs(rec._capture_lag + 0.5) < 1e-6, rec._capture_lag   # captured 0.5 s before the press


def test_idle_audio_never_reaches_finished_request():
    mod = _load_daemon_module()
    rec = _recorder(mod)
    rec._begin_capture()
    rec._on_tap(FakeBuf("live"), 1.0)
    rec._end_capture()
    rec._on_tap(FakeBuf("after-stop"), 1.1)
    assert rec._sfs_request.got == ["live"], rec._sfs_request.got
    assert [b.tag for b, *_ in rec._preroll] == ["after-stop"]


def test_preroll_disabled():
    mod = _load_daemon_module()
    mod.PREROLL_SECONDS = 0.0
    rec = _recorder(mod)
    rec._on_tap(FakeBuf("pre"), 1.0)
    rec._begin_capture()
    assert rec._sfs_request.got == [] and rec._preroll_used == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("All pre-roll tests passed")
