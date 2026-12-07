#!/usr/bin/env python3
"""macOS status pill: display rules, a driven in-process overlay, and a launch smoke test.

Run: venv/bin/python test_overlay_states.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PILL = os.path.join(HERE, "whisper-status-macos.py")
TMP = tempfile.mkdtemp(prefix="pill-test-")
# Set before import: the pill resolves its status file path at import time.
os.environ["TMPDIR"] = TMP
os.environ["XDG_RUNTIME_DIR"] = TMP

spec = importlib.util.spec_from_file_location("pill", PILL)
pill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pill)

from AppKit import NSApplication, NSLineBreakByTruncatingHead, NSLineBreakByTruncatingTail  # noqa: E402
from Foundation import NSDate, NSRunLoop  # noqa: E402

STATUS = os.path.join(TMP, "whisper-hotkey-status.json")
_ts = [1000.0]


def status(**kw):
    _ts[0] += 1
    kw.setdefault("timestamp", _ts[0])
    return kw


def write(data):
    with open(STATUS + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(STATUS + ".tmp", STATUS)


class DisplayRules(unittest.TestCase):
    def test_text_priority(self):
        full = dict(state="recording", warning="W", message="M", live_text="L", input="Mic")
        self.assertEqual(pill.display_text(full), "W")
        del full["warning"]
        self.assertEqual(pill.display_text(full), "M")
        del full["message"]
        self.assertEqual(pill.display_text(full), "L")
        del full["live_text"]
        self.assertEqual(pill.display_text(full), "Listening on Mic")
        del full["input"]
        self.assertEqual(pill.display_text(full), "Recording")
        self.assertEqual(pill.display_text({"state": "processing", "input": "Mic"}), "Processing")

    def test_state_labels(self):
        self.assertEqual(pill.display_text({"state": "loading"}), "Starting")
        self.assertEqual(pill.display_text({"state": "loading", "message": "Loading model"}), "Loading model")
        self.assertEqual(pill.display_text({"state": "transcribing"}), "Transcribing")
        self.assertEqual(pill.display_text({"state": "idle"}), "Idle")
        self.assertEqual(pill.display_text({"state": "bogus"}), "Idle")
        self.assertEqual(pill.display_text({}), "Idle")

    def test_outcome_words_and_colours(self):
        cases = {
            "done": ("Done", pill.GREEN), "sent": ("Sent", pill.GREEN),
            "copied": ("Copied to clipboard", pill.GREEN), "empty": ("No speech", pill.AMBER),
            "no_signal": ("No mic signal", pill.RED), "error": ("Error", pill.RED),
        }
        for outcome, (word, colour) in cases.items():
            d = {"state": "idle", "outcome": outcome}
            self.assertEqual(pill.display_text(d), word, outcome)
            self.assertEqual(pill.dot_color(d), colour, outcome)
        # Outcome is ignored outside idle/error, and unknown outcomes fall back.
        self.assertEqual(pill.dot_color({"state": "recording", "outcome": "done"}),
                         pill.STATE_CONFIG["recording"][1])
        self.assertEqual(pill.display_text({"state": "idle", "outcome": "weird"}), "Idle")

    def test_truncation_side(self):
        self.assertTrue(pill.truncate_head({"state": "recording", "live_text": "x"}))
        self.assertFalse(pill.truncate_head({"state": "idle", "message": "x", "live_text": "y"}))
        self.assertFalse(pill.truncate_head({"state": "recording", "warning": "x", "live_text": "y"}))
        self.assertFalse(pill.truncate_head({"state": "recording"}))

    def test_hide_delay(self):
        for s in ("loading", "recording", "processing", "transcribing"):
            self.assertIsNone(pill.hide_delay({"state": s}), s)
        for o in ("done", "sent", "copied"):
            self.assertEqual(pill.hide_delay({"state": "idle", "outcome": o}), 1.0, o)
            self.assertEqual(pill.hide_delay({"state": "error", "outcome": o}), 1.0, o)
        for o in ("empty", "no_signal", "error"):
            self.assertEqual(pill.hide_delay({"state": "idle", "outcome": o}), 3.0, o)
        self.assertEqual(pill.hide_delay({"state": "idle"}), 3.0)
        self.assertEqual(pill.hide_delay({"state": "error"}), 3.0)
        self.assertEqual(pill.hide_delay({"state": "bogus"}), 3.0)

    def test_level(self):
        self.assertEqual(pill.level_of({"state": "recording", "level": 0.5}), 0.5)
        self.assertEqual(pill.level_of({"state": "recording", "level": 7}), 1.0)
        self.assertEqual(pill.level_of({"state": "recording", "level": -1}), 0.0)
        self.assertIsNone(pill.level_of({"state": "recording", "level": True}))
        self.assertIsNone(pill.level_of({"state": "recording", "level": "0.5"}))
        self.assertIsNone(pill.level_of({"state": "processing", "level": 0.5}))
        self.assertIsNone(pill.level_of({"state": "recording"}))

    def test_meter_bars(self):
        silent = pill.meter_bars(0.0)
        self.assertEqual([h for h, _ in silent], [pill.BAR_MIN_H] * 4)
        full = pill.meter_bars(1.0)
        heights = [h for h, _ in full]
        self.assertEqual(heights, sorted(heights))
        self.assertEqual(heights[-1], pill.BAR_MAX_H)
        half = pill.meter_bars(0.5)
        self.assertGreater(half[1][0], pill.BAR_MIN_H)
        self.assertEqual(half[2][0], pill.BAR_MIN_H)
        self.assertLess(half[3][1], half[0][1])

    def test_pulse(self):
        self.assertTrue(pill.should_pulse({"state": "recording"}, False))
        self.assertFalse(pill.should_pulse({"state": "recording"}, True))
        self.assertFalse(pill.should_pulse({"state": "recording", "level": 0.2}, False))
        self.assertFalse(pill.should_pulse({"state": "processing"}, False))

    def test_change_kind(self):
        rec = {"state": "recording", "started_at": 1, "timestamp": 1, "level": 0.1}
        self.assertEqual(pill.change_kind(None, rec), "state")
        self.assertEqual(pill.change_kind(rec, dict(rec, timestamp=2, level=0.4)), "content")
        self.assertEqual(pill.change_kind(rec, dict(rec, timestamp=2, live_text="hi")), "content")
        self.assertIsNone(pill.change_kind(rec, dict(rec, timestamp=2)))
        self.assertEqual(pill.change_kind(rec, dict(rec, started_at=2)), "state")
        self.assertEqual(pill.change_kind(rec, {"state": "processing", "started_at": 1}), "state")
        done = {"state": "idle", "outcome": "done", "message": "hi", "timestamp": 5}
        self.assertEqual(pill.change_kind(done, dict(done, timestamp=6)), "state")
        idle = {"state": "idle", "timestamp": 5}
        self.assertIsNone(pill.change_kind(idle, dict(idle, timestamp=6)))

    def test_width_and_new_recording(self):
        self.assertEqual(pill.next_label_width(200, 100, True), 200)
        self.assertEqual(pill.next_label_width(200, 100, False), 100)
        self.assertEqual(pill.next_label_width(0, 5000, False), pill.MAX_LABEL_WIDTH)
        rec = {"state": "recording", "started_at": 1}
        self.assertTrue(pill.is_new_recording(None, rec))
        self.assertTrue(pill.is_new_recording({"state": "loading"}, rec))
        self.assertTrue(pill.is_new_recording(rec, dict(rec, started_at=2)))
        self.assertFalse(pill.is_new_recording(rec, dict(rec)))
        self.assertFalse(pill.is_new_recording(rec, {"state": "processing"}))

    def test_read_status(self):
        path = os.path.join(TMP, "rs.json")
        self.assertIsNone(pill.read_status(path))
        with open(path, "w") as f:
            f.write('{"state": "reco')
        self.assertIs(pill.read_status(path), ...)
        with open(path, "w") as f:
            f.write("[1, 2]")
        self.assertIs(pill.read_status(path), ...)
        with open(path, "w") as f:
            json.dump({"state": "idle"}, f)
        self.assertEqual(pill.read_status(path), {"state": "idle"})


class DrivenOverlay(unittest.TestCase):
    """Real StatusOverlay fed through the status file; window kept fully transparent."""

    @classmethod
    def setUpClass(cls):
        NSApplication.sharedApplication()
        cls.o = pill.StatusOverlay.alloc().init()
        cls.o.window.setAlphaValue_(0.0)

    def setUp(self):
        if os.path.exists(STATUS):
            os.remove(STATUS)
        self.tick()

    def tearDown(self):
        self.o._cancel_hide()

    def tick(self, data=None):
        if data is not None:
            write(data)
        self.o.tick_(None)

    def spin(self, seconds):
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(seconds))

    def text(self):
        return self.o.label.stringValue()

    def width(self):
        return self.o.window.frame().size.width

    def meter_shown(self):
        return not self.o.bars[0].isHidden()

    def test_full_dictation(self):
        o = self.o
        self.tick(status(state="loading"))
        self.assertTrue(o.window.isVisible())
        self.assertEqual(self.text(), "Starting")
        self.assertIsNone(o.hide_timer)

        self.tick(status(state="recording", started_at=1, input="MacBook Pro Microphone", level=0.0))
        self.assertEqual(self.text(), "Listening on MacBook Pro Microphone")
        self.assertTrue(self.meter_shown())
        self.assertTrue(o.dot.isHidden())
        self.assertIsNone(o.dot.layer().animationForKey_("pulse"))

        self.tick(status(state="recording", started_at=1, level=0.9, live_text="hello there general kenobi"))
        self.assertEqual(self.text(), "hello there general kenobi")
        self.assertEqual(o.label.cell().lineBreakMode(), NSLineBreakByTruncatingHead)
        self.assertGreater(o.bars[3].frame().size.height, pill.BAR_MIN_H)
        wide = self.width()

        # A shorter partial keeps the pill as wide within the same recording.
        self.tick(status(state="recording", started_at=1, level=0.3, live_text="hello"))
        self.assertEqual(self.text(), "hello")
        self.assertEqual(self.width(), wide)
        self.tick(status(state="processing", started_at=1, live_text="hello"))
        self.assertEqual(self.width(), wide)
        self.assertFalse(self.meter_shown())

        self.tick(status(state="idle", outcome="done", message="Pasted"))
        self.assertEqual(self.text(), "Pasted")
        self.assertEqual(o.label.cell().lineBreakMode(), NSLineBreakByTruncatingTail)
        self.assertLess(self.width(), wide)
        self.spin(1.4)
        self.assertFalse(o.window.isVisible(), "success hides after ~1 s")

        # Same result again, new timestamp: shows again.
        self.tick(status(state="idle", outcome="done", message="Pasted"))
        self.assertTrue(o.window.isVisible())

    def test_pulse_without_level(self):
        self.tick(status(state="recording", started_at=2))
        self.assertFalse(self.meter_shown())
        self.assertFalse(self.o.dot.isHidden())
        self.assertIsNotNone(self.o.dot.layer().animationForKey_("pulse"))

    def test_level_tick_keeps_animation_and_timer_state(self):
        self.tick(status(state="recording", started_at=3, level=0.1))
        before = self.o.window.frame()
        self.tick(status(state="recording", started_at=3, level=0.8))
        self.assertEqual(self.o.window.frame(), before)
        self.assertEqual(self.text(), "Recording")

    def test_failures_hide_after_3s(self):
        for data in (status(state="idle", outcome="empty"),
                     status(state="error", outcome="no_signal", message="No audio from mic"),
                     status(state="mystery")):
            self.tick({"state": "loading"})
            self.tick(data)
            self.assertTrue(self.o.window.isVisible())
            self.spin(1.4)
            self.assertTrue(self.o.window.isVisible(), data)
            self.spin(2.0)
            self.assertFalse(self.o.window.isVisible(), data)

    def test_warning_wins_and_truncates_tail(self):
        self.tick(status(state="recording", started_at=4, live_text="words", warning="No mic signal"))
        self.assertEqual(self.text(), "No mic signal")
        self.assertEqual(self.o.label.cell().lineBreakMode(), NSLineBreakByTruncatingTail)

    def test_long_text_capped(self):
        self.tick(status(state="recording", started_at=5, live_text="word " * 400))
        self.assertLessEqual(self.o.label.frame().size.width, pill.MAX_LABEL_WIDTH)

    def test_partial_file_keeps_display_missing_hides(self):
        self.tick(status(state="recording", started_at=6))
        with open(STATUS, "w") as f:
            f.write('{"state": "idl')
        self.tick()
        self.assertTrue(self.o.window.isVisible())
        self.assertEqual(self.text(), "Recording")
        os.remove(STATUS)
        self.tick()
        self.assertFalse(self.o.window.isVisible())

    def test_click_through(self):
        self.assertTrue(self.o.window.ignoresMouseEvents())
        self.assertFalse(self.o.window.isMovableByWindowBackground())

    def test_hidden_from_sharing_by_default(self):
        self.assertEqual(self.o.window.sharingType(), 0)
        self.assertTrue(pill.hide_from_sharing({}))
        self.assertTrue(pill.hide_from_sharing({"PILL_HIDE_FROM_SHARING": "true"}))
        self.assertFalse(pill.hide_from_sharing({"PILL_HIDE_FROM_SHARING": "False"}))

    def test_none_valued_fields(self):
        # The daemon drops None fields, but tolerate them if they appear.
        self.tick(status(state="recording", started_at=7, live_text=None, level=None, input=None))
        self.assertEqual(self.text(), "Recording")
        self.assertIsNotNone(self.o.dot.layer().animationForKey_("pulse"))


class LaunchSmoke(unittest.TestCase):
    def test_stays_up_then_exits_with_parent(self):
        # A throwaway parent stands in for the daemon; no status file, so nothing shows.
        parent = subprocess.Popen(
            [sys.executable, "-c",
             "import subprocess,sys,time;"
             f"p=subprocess.Popen([sys.executable,{PILL!r}]);"
             "print(p.pid,flush=True);time.sleep(60)"],
            stdout=subprocess.PIPE, text=True, env=dict(os.environ, TMPDIR=TMP),
        )
        try:
            child = int(parent.stdout.readline())
            time.sleep(2.0)
            os.kill(child, 0)  # raises if the pill died
        finally:
            parent.kill()
            parent.wait()
            parent.stdout.close()
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        os.kill(child, 9)
        self.fail("pill outlived its parent")


class PlacementTests(unittest.TestCase):
    def test_bottom_is_the_default_and_sits_above_the_dock(self):
        self.assertEqual(pill.pill_position({}), "bottom")
        x, y = pill.pill_origin(100, 70, 1400, 800, 300, "bottom")
        self.assertEqual((x, y), (650.0, 70 + pill.BOTTOM_MARGIN))

    def test_top_keeps_the_old_placement(self):
        self.assertEqual(pill.pill_position({"PILL_POSITION": "TOP"}), "top")
        _, y = pill.pill_origin(0, 70, 1400, 800, 300, "top")
        self.assertEqual(y, 70 + 800 - pill.HEIGHT - pill.TOP_MARGIN)

    def test_unknown_value_falls_back_to_bottom(self):
        self.assertEqual(pill.pill_position({"PILL_POSITION": "left"}), "bottom")


if __name__ == "__main__":
    unittest.main(verbosity=1)
