"""Test the SFSpeechRecognizer event handler logic for utterance
restart detection. Reproduces the duplicate-words bug observed in
production logs (2026-05-11 16:21:24 session).
"""
import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Keep the module's log/status files away from a live daemon's: the handler
# writes the status file, which would pop the live overlay.
_RT = tempfile.mkdtemp(prefix="whisper-hotkey-test-")
atexit.register(shutil.rmtree, _RT, ignore_errors=True)
os.environ["TMPDIR"] = _RT + "/"


def _load_daemon_module():
    spec = importlib.util.spec_from_file_location(
        "transcribe_daemon", Path(__file__).parent / "transcribe-daemon.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["transcribe_daemon"] = mod
    spec.loader.exec_module(mod)
    mod.DIAG_FILE = os.path.join(_RT, "diag.log")  # never the real ~/Library/Logs
    return mod


class FakeTranscription:
    def __init__(self, text):
        self._t = text

    def formattedString(self):
        return self._t


class FakeResult:
    def __init__(self, text, is_final=False):
        self._b = FakeTranscription(text)
        self._final = is_final

    def bestTranscription(self):
        return self._b

    def isFinal(self):
        return self._final


def _new_recorder(mod):
    rec = mod.AudioRecorderDaemon()
    rec._sfs_recognizer = None  # _start_next_sfs_segment will early-return
    return rec


def feed(rec, events):
    for text, is_final in events:
        rec._sfs_handle(FakeResult(text, is_final), None)


def assemble(rec):
    pieces = list(rec._sfs_segments)
    if rec._sfs_current_partial and (not pieces or pieces[-1] != rec._sfs_current_partial):
        pieces.append(rec._sfs_current_partial)
    return " ".join(pieces).strip()


def test_refinement_not_promoted_to_segments():
    """Apple refining the same utterance must not create duplicate segments.

    Real log sequence from 2026-05-11 16:21:24 — Apple converged on
    'Have the tester run these in integration now' but went through
    intermediate hypotheses that the head_changed heuristic
    misinterpreted as fresh utterances.
    """
    mod = _load_daemon_module()
    rec = _new_recorder(mod)

    events = [
        ("Have", False),
        ("Have the test", False),
        ("Have the test tester", False),
        ("I have the tester", False),
        ("Have the tester run these in integration now", False),
        ("Have the tester run these in integration now", True),
        ("I'm not sure if the flag is on or off", True),
    ]
    feed(rec, events)
    final = assemble(rec)
    print("FINAL:", repr(final))
    assert "Have the test tester" not in final, f"intermediate refinement leaked: {final!r}"
    assert "I have the tester " not in final, f"intermediate refinement leaked: {final!r}"
    assert final == "Have the tester run these in integration now I'm not sure if the flag is on or off", final


def test_real_utterance_restart_still_caught():
    """Don't regress the 87eefe7 case: silent restart after speech pause.

    Apple shrinks the partial drastically when it silently begins a
    new utterance. We must promote the prior partial so it isn't lost.
    """
    mod = _load_daemon_module()
    rec = _new_recorder(mod)

    events = [
        ("The first phrase goes here now", False),
        ("The", False),
        ("The second phrase comes after silence", False),
        ("The second phrase comes after silence", True),
    ]
    feed(rec, events)
    final = assemble(rec)
    print("FINAL:", repr(final))
    assert final == "The first phrase goes here now The second phrase comes after silence", final


def test_unrelated_silent_restart_caught():
    """Head changes AND words are mostly disjoint: still treat as restart."""
    mod = _load_daemon_module()
    rec = _new_recorder(mod)

    events = [
        ("The quick brown fox jumps", False),
        ("Hello world today is great", False),
        ("Hello world today is great", True),
    ]
    feed(rec, events)
    final = assemble(rec)
    print("FINAL:", repr(final))
    assert "The quick brown fox jumps" in final, final
    assert "Hello world today is great" in final, final


def _stop_with(mod, events, peak):
    rec = _new_recorder(mod)
    rec._mic_device = "TONOR TC30"
    rec._mic_buffers = 300
    rec._mic_peak = peak
    rec.recording_start_time = __import__("time").time() - 3  # a real dictation, not a tap
    feed(rec, events)
    rec._sfs_task_done = True  # skip the endAudio wait
    return rec, rec._stop_recording_apple_streaming()


def test_dead_mic_flagged():
    """No words and no signal: blame the input, not the recognizer."""
    mod = _load_daemon_module()
    rec, text = _stop_with(mod, [], 0.0)
    assert not text and rec.silent_input == "TONOR TC30", (text, rec.silent_input)


def test_empty_recording_writes_diag_snapshot():
    """Intermittent failures need the system state captured when they happen."""
    import time
    mod = _load_daemon_module()
    rec, _ = _stop_with(mod, [], 0.0)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and "last log lines" not in (
            open(mod.DIAG_FILE).read() if os.path.exists(mod.DIAG_FILE) else ""):
        time.sleep(0.1)
    diag = open(mod.DIAG_FILE).read()
    for needle in ("empty recording (no mic signal)", "input='TONOR TC30'", "buffers=300",
                   "input devices:", "auth: mic=", "power assertions", "last log lines"):
        assert needle in diag, (needle, diag[:2000])


def test_quiet_room_not_flagged():
    """Room noise but no words is a recognizer 'no speech', not a dead mic."""
    mod = _load_daemon_module()
    rec, text = _stop_with(mod, [], 0.003)
    assert not text and rec.silent_input is None, (text, rec.silent_input)


def test_words_never_flagged():
    mod = _load_daemon_module()
    rec, text = _stop_with(mod, [("OK", True)], 0.0)
    assert text == "OK" and rec.silent_input is None, (text, rec.silent_input)


def test_head_differs():
    mod = _load_daemon_module()
    same = [("What", "What is going on?"), ("Fix", "Fix the numb"), ("de", "deflect it"),
            ("What is that key", "What is the key for?"), ("", "Anything"), ("OK go", "Okay go")]
    for shown, text in same[:-1]:
        assert not mod._sfs_head_differs(shown, text), (shown, text)
    for shown, text in [("Now do it", "Do it"), ("Now", "Do it"), ("Now do", ""), same[-1]]:
        assert mod._sfs_head_differs(shown, text), (shown, text)


if __name__ == "__main__":
    test_head_differs()
    test_refinement_not_promoted_to_segments()
    test_real_utterance_restart_still_caught()
    test_unrelated_silent_restart_caught()
    test_dead_mic_flagged()
    test_quiet_room_not_flagged()
    test_empty_recording_writes_diag_snapshot()
    test_words_never_flagged()
    print("All tests passed")
