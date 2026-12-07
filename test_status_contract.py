"""Status-file contract, result outcomes, stop acknowledgement, input warnings,
replayed presses, paste failure and live reload. No mic, no paste, no overlay."""
import json
import os
import signal
import sys
import time
import types
from collections import deque

from test_sfs_handle import _load_daemon_module, _RT  # sets TMPDIR to a temp dir first


def fresh():
    mod = _load_daemon_module()
    mod.sounds, mod.banners = [], []
    mod.play_sound = lambda f: mod.sounds.append(f)
    mod.send_notification = lambda m, error=False: mod.banners.append((m, error))
    return mod


def status(mod):
    with open(mod.STATUS_FILE) as f:
        return json.load(f)


def test_recording_updates_merge_everything_else_replaces():
    mod = fresh()
    mod.update_status("recording", live_text="a", level=0.5, input="TONOR")
    mod.update_status("recording", live_text="ab")
    s = status(mod)
    assert s["live_text"] == "ab" and s["level"] == 0.5 and s["input"] == "TONOR", s
    mod.update_status("processing")
    assert set(status(mod)) == {"state", "timestamp"}, status(mod)
    mod.update_status("recording", warning="x")
    mod.update_status("recording", warning=None)
    assert "warning" not in status(mod)


def test_finish_outcomes():
    mod = fresh()
    cases = [("done", "idle", mod.SOUND_PASTE), ("sent", "idle", mod.SOUND_PASTE),
             ("copied", "idle", mod.SOUND_PASTE), ("empty", "idle", mod.SOUND_ERROR),
             ("no_signal", "error", mod.SOUND_ERROR), ("error", "error", mod.SOUND_ERROR)]
    for outcome, state, sound in cases:
        mod.sounds.clear()
        mod.finish(outcome, f"msg {outcome}")
        s = status(mod)
        assert (s["state"], s["outcome"], s["message"]) == (state, outcome, f"msg {outcome}"), s
        assert mod.sounds == [sound], (outcome, mod.sounds)


def test_quiet_finish_is_silent_and_has_no_message():
    mod = fresh()
    mod.finish("empty", "No speech detected", quiet=True)
    s = status(mod)
    assert s["state"] == "idle" and "message" not in s and not mod.sounds and not mod.banners, s


def _daemon(mod, rec):
    d = mod.TranscriptionDaemon.__new__(mod.TranscriptionDaemon)
    d.recorder, d.last_activity_time = rec, time.time()
    return d


def test_stop_press_shows_processing_before_stopping():
    mod = fresh()
    mod.ENGINE = "apple-streaming"
    rec = mod.AudioRecorderDaemon()
    rec.is_recording, rec.recording_start_time = True, time.time() - 3
    rec.live_text = "hello there"
    seen = {}

    def slow_stop():
        seen.update(status(mod))
        rec.is_recording = False
        return "hello there"

    rec.stop_recording = slow_stop
    d = _daemon(mod, rec)
    d.pipeline = types.SimpleNamespace(post_transcribe=lambda *a, **k: mod.finish("done", "Pasted"))
    d.stop_and_process()
    assert seen["state"] == "processing" and seen["live_text"] == "hello there", seen
    assert status(mod)["outcome"] == "done"


def test_tap_under_half_a_second_is_quiet():
    mod = fresh()
    mod.ENGINE = "apple-streaming"
    rec = mod.AudioRecorderDaemon()
    rec.is_recording, rec.recording_start_time = True, time.time() - 0.2
    rec.stop_recording = lambda: (setattr(rec, "is_recording", False), None)[1]
    d = _daemon(mod, rec)
    pipe = mod.TranscriptionPipeline.__new__(mod.TranscriptionPipeline)
    d.pipeline = pipe
    d.stop_and_process()
    s = status(mod)
    assert s["state"] == "idle" and "outcome" not in s and not mod.sounds and not mod.banners, s


def test_empty_result_names_what_happened():
    mod = fresh()
    mod.ENGINE = "apple-streaming"
    rec = mod.AudioRecorderDaemon()
    rec.is_recording, rec.recording_start_time = True, time.time() - 3
    rec.stop_recording = lambda: (setattr(rec, "is_recording", False), None)[1]
    rec.empty_message = "Heard sound, no words (peak -22 dB)"
    d = _daemon(mod, rec)
    d.pipeline = mod.TranscriptionPipeline.__new__(mod.TranscriptionPipeline)
    d.stop_and_process()
    assert status(mod)["message"] == "Heard sound, no words (peak -22 dB)", status(mod)
    rec.is_recording, rec.silent_input = True, "TONOR"
    d.stop_and_process()
    s = status(mod)
    assert (s["state"], s["outcome"], s["message"]) == ("error", "no_signal", "No signal from TONOR"), s


def _paste_fixture(mod, paste_ok, shift):
    enters = []
    quartz = types.ModuleType("Quartz")
    quartz.CGEventCreateKeyboardEvent = lambda *a: a
    quartz.CGEventSetFlags = lambda *a: None
    quartz.CGEventPost = lambda tap, ev: enters.append(ev)
    quartz.kCGHIDEventTap = 0
    sys.modules["Quartz"] = quartz
    mod.IS_MACOS = True
    mod.AUTO_PASTE, mod.APPEND_SPACE, mod.ENABLE_POLISHING = True, False, False
    mod._copy_to_clipboard = lambda t: True
    mod.paste_text = lambda t: (paste_ok, "macos-cgevent" if paste_ok else "")
    mod.is_shift_held = lambda: shift
    mod.time.sleep = lambda s: None
    pipe = mod.TranscriptionPipeline.__new__(mod.TranscriptionPipeline)
    pipe.openai = None
    return pipe, enters


def test_failed_paste_never_presses_enter():
    mod = fresh()
    pipe, enters = _paste_fixture(mod, paste_ok=False, shift=True)
    pipe.post_transcribe("hello world")
    s = status(mod)
    assert (s["state"], s["outcome"]) == ("error", "error") and "clipboard" in s["message"], s
    assert enters == [] and mod.sounds == [mod.SOUND_ERROR], (enters, mod.sounds)


def test_paste_with_shift_submits_and_says_so():
    mod = fresh()
    pipe, enters = _paste_fixture(mod, paste_ok=True, shift=True)
    pipe.post_transcribe("hello world")
    s = status(mod)
    assert (s["outcome"], s["message"]) == ("sent", "Pasted and sent") and len(enters) == 2, (s, enters)
    pipe, enters = _paste_fixture(mod, paste_ok=True, shift=False)
    pipe.post_transcribe("hello world")
    assert status(mod)["outcome"] == "done" and enters == []


def test_failed_copy_does_not_paste_old_clipboard():
    mod = fresh()
    pipe, enters = _paste_fixture(mod, paste_ok=True, shift=False)
    mod._copy_to_clipboard = lambda t: False
    pasted = []
    mod.paste_text = lambda t: pasted.append(t) or (True, "x")
    pipe.post_transcribe("hello")
    assert pasted == [] and status(mod)["outcome"] == "error"


def test_input_warnings():
    mod = fresh()
    rec = mod.AudioRecorderDaemon()
    rec._mic_device = "TONOR"
    now = time.monotonic()
    rec._mic_t0 = now - 1.0
    assert rec._warning(now) is None, "too early to judge"
    rec._mic_t0 = now - 2.0
    assert rec._warning(now) == "No audio from TONOR"
    rec._mic_buffers = 90
    assert rec._warning(now) == "TONOR is silent, muted?"
    rec._mic_peak = 0.001
    assert rec._warning(now) is None, "room noise is not a dead mic"
    rec._mic_t0, rec._mic_peak = now - 5.0, 0.1
    assert rec._warning(now) == "Hearing you, no words yet"
    rec._first_result = 2.0
    assert rec._warning(now) is None
    rec._mic_changed = True
    assert rec._warning(now) == "Mic changed, stop and retry"


def test_publish_reports_level_and_input():
    mod = fresh()
    rec = mod.AudioRecorderDaemon()
    rec.is_recording, rec._level_enabled, rec._mic_device = True, True, "TONOR"
    rec.recording_start_time, rec._mic_t0 = time.time(), time.monotonic()
    rec._level_peak = 0.1  # -20 dBFS -> (60-20)/60
    rec._publish()
    s = status(mod)
    assert s["state"] == "recording" and s["input"] == "TONOR" and abs(s["level"] - 0.67) < 0.01, s
    assert rec._level_peak == 0.0, "peak resets per publish so the meter falls"
    rec._publish()
    assert status(mod)["level"] == 0.0


def test_replayed_press_detection():
    mod = fresh()
    S, E = signal.SIGUSR2, signal.SIGUSR1
    assert mod.is_replayed_press(S, deque([E]), recording=False)
    assert not mod.is_replayed_press(S, deque([E]), recording=True), "a real stop while recording"
    assert not mod.is_replayed_press(S, deque(), recording=False)
    assert not mod.is_replayed_press(E, deque([E]), recording=False)
    assert not mod.is_replayed_press(S, deque([S]), recording=False)


def test_notification_modes():
    mod = fresh()
    import importlib
    allowed = lambda mode, alive, error: (setattr(mod, "NOTIFICATIONS", mode), mod.set_pill_alive(alive),
                                          mod.ENABLE_NOTIFICATIONS and mod._notification_allowed(error))[2]
    mod.ENABLE_NOTIFICATIONS = True
    assert allowed("auto", True, False) is False and allowed("auto", True, True) is True
    assert allowed("auto", False, False) is True, "no pill: banners are the only feedback"
    assert allowed("errors", False, False) is False and allowed("all", True, False) is True
    assert allowed("none", False, True) is False
    mod.ENABLE_NOTIFICATIONS = False
    assert mod._notification_allowed(True) is False


def test_replacements_reload_and_survive_a_bad_save():
    mod = fresh()
    path = os.path.join(_RT, "repl.json")
    mod.REPLACEMENTS_FILE = path

    def write(text, bump):
        with open(path, "w") as f:
            f.write(text)
        os.utime(path, (time.time() + bump, time.time() + bump))

    write('{"foo": "bar"}', 1)
    assert mod.apply_word_replacements("a foo b") == "a bar b"
    write('{"foo": "baz"}', 2)
    assert mod.apply_word_replacements("a foo b") == "a baz b", "edit applies without a restart"
    write('{"foo": ', 3)
    assert mod.apply_word_replacements("a foo b") == "a baz b", "half-saved file keeps the old list"


def test_bad_env_number_is_collected_not_fatal():
    os.environ["IDLE_TIMEOUT"] = "soon"
    try:
        mod = fresh()
    finally:
        del os.environ["IDLE_TIMEOUT"]
    assert mod.IDLE_TIMEOUT == 600 and any("IDLE_TIMEOUT" in e for e in mod._ENV_ERRORS), mod._ENV_ERRORS


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok {name}")
            except Exception:
                import traceback
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    print("All tests passed" if not failed else f"{failed} failed")
    sys.exit(1 if failed else 0)
