#!/usr/bin/env python3
"""GTK pill (whisper-status.py) logic, run without GTK via a stub gi module."""

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock


def _load_pill():
    gi = types.ModuleType("gi")
    gi.require_version = lambda *a: None
    repo = types.ModuleType("gi.repository")
    repo.Gtk = mock.MagicMock()
    repo.Gtk.Window = type("Window", (), {})
    repo.Gdk = mock.MagicMock()
    repo.GLib = mock.MagicMock()
    gi.repository = repo
    sys.modules["gi"] = gi
    sys.modules["gi.repository"] = repo
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisper-status.py")
    spec = importlib.util.spec_from_file_location("whisper_status_gtk", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pill = _load_pill()


class EllipsizeTest(unittest.TestCase):
    def test_short_text_unchanged(self):
        self.assertEqual(pill.ellipsize("hello", 10, keep_end=False), "hello")

    def test_tail_truncated(self):
        out = pill.ellipsize("abcdefghijkl", 6, keep_end=False)
        self.assertEqual(out, "abcde…")
        self.assertEqual(len(out), 6)

    def test_head_truncated(self):
        out = pill.ellipsize("abcdefghijkl", 6, keep_end=True)
        self.assertEqual(out, "…hijkl")

    def test_whitespace_collapsed(self):
        self.assertEqual(pill.ellipsize("a\n  b\tc", 20, keep_end=False), "a b c")


class PillViewTest(unittest.TestCase):
    def test_states_have_labels_and_no_hide_while_busy(self):
        for state, label in (("loading", "Loading"), ("recording", "REC"),
                             ("processing", "Processing"), ("transcribing", "Transcribing")):
            icon, text, css, hide = pill.pill_view({"state": state})
            self.assertEqual(text, label)
            self.assertEqual(css, state)
            self.assertIsNone(hide)

    def test_success_outcomes_green_and_quick_hide(self):
        for outcome in ("done", "sent", "copied"):
            _, text, css, hide = pill.pill_view({"state": "idle", "outcome": outcome})
            self.assertEqual(css, "ok")
            self.assertEqual(hide, 1000)
            self.assertTrue(text)

    def test_empty_amber_and_failures_red(self):
        self.assertEqual(pill.pill_view({"state": "idle", "outcome": "empty"})[2:], ("empty", 3000))
        self.assertEqual(pill.pill_view({"state": "idle", "outcome": "no_signal"})[2:], ("error", 3000))
        self.assertEqual(pill.pill_view({"state": "error", "outcome": "error"})[2:], ("error", 3000))

    def test_outcome_words_carry_meaning(self):
        self.assertEqual(pill.pill_view({"state": "idle", "outcome": "empty"})[1], "No speech")
        self.assertEqual(pill.pill_view({"state": "idle", "outcome": "no_signal"})[1], "No mic signal")

    def test_idle_without_outcome_as_today(self):
        self.assertEqual(pill.pill_view({"state": "idle"})[1:], ("Idle", "idle", 3000))

    def test_error_without_outcome(self):
        self.assertEqual(pill.pill_view({"state": "error"})[1:], ("Error", "error", 3000))

    def test_unknown_state_renders_idle_and_hides(self):
        self.assertEqual(pill.pill_view({"state": "weird"})[1:], ("Idle", "idle", 3000))
        self.assertEqual(pill.pill_view({})[1:], ("Idle", "idle", 3000))

    def test_outcome_ignored_outside_idle_error(self):
        self.assertEqual(pill.pill_view({"state": "recording", "outcome": "done"})[2:],
                         ("recording", None))

    def test_text_priority(self):
        data = {"state": "recording", "warning": "W", "message": "M",
                "live_text": "L", "input": "Mic"}
        self.assertEqual(pill.pill_view(data)[1], "W")
        del data["warning"]
        self.assertEqual(pill.pill_view(data)[1], "M")
        del data["message"]
        self.assertEqual(pill.pill_view(data)[1], "L")
        del data["live_text"]
        self.assertEqual(pill.pill_view(data)[1], "Listening on Mic")
        del data["input"]
        self.assertEqual(pill.pill_view(data)[1], "REC")

    def test_listening_only_while_recording(self):
        self.assertEqual(pill.pill_view({"state": "processing", "input": "Mic"})[1], "Processing")

    def test_live_text_keeps_its_end(self):
        text = "word " * 40 + "LATEST"
        shown = pill.pill_view({"state": "recording", "live_text": text})[1]
        self.assertTrue(shown.startswith("…"))
        self.assertTrue(shown.endswith("LATEST"))
        self.assertEqual(len(shown), pill.MAX_CHARS)

    def test_message_keeps_its_start(self):
        msg = "No signal from " + "x" * 100
        shown = pill.pill_view({"state": "idle", "outcome": "no_signal", "message": msg})[1]
        self.assertTrue(shown.startswith("No signal from"))
        self.assertTrue(shown.endswith("…"))

    def test_non_string_fields_ignored(self):
        self.assertEqual(pill.pill_view({"state": "recording", "live_text": None,
                                         "message": 3, "level": 0.5})[1], "REC")

    def test_ampersand_passes_through_verbatim(self):
        self.assertEqual(pill.pill_view({"state": "recording", "live_text": "R&D <b>"})[1], "R&D <b>")


class FakeOverlay:
    """Drives the real _poll_status/_update_display/_auto_hide without GTK."""

    def __init__(self, status_path):
        self.box = mock.MagicMock()
        self.icon_label = mock.MagicMock()
        self.label = mock.MagicMock()
        self.current_state = None
        self.hide_timeout_id = None
        self.visible = False
        self.renders = 0
        self.status_path = status_path

    def get_visible(self):
        return self.visible

    def show_all(self):
        self.visible = True

    def hide(self):
        self.visible = False

    def _position_window(self):
        self.renders += 1

    _poll_status = pill.StatusOverlay._poll_status
    _update_display = pill.StatusOverlay._update_display
    _auto_hide = pill.StatusOverlay._auto_hide


class PollTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "status.json")
        p = mock.patch.object(pill, "STATUS_FILE", self.path)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)
        pill.GLib.timeout_add.reset_mock()
        pill.GLib.timeout_add.return_value = 42
        self.ov = FakeOverlay(self.path)

    def write(self, **data):
        import json
        with open(self.path, "w") as f:
            json.dump(data, f)

    def test_set_text_used_not_markup(self):
        self.write(state="recording", live_text="R&D", timestamp=1)
        self.ov._poll_status()
        self.ov.label.set_text.assert_called_with("R&D")
        self.ov.label.set_markup.assert_not_called()

    def test_identical_result_reshows_on_new_timestamp(self):
        self.write(state="idle", outcome="done", message="Pasted", timestamp=1)
        self.ov._poll_status()
        self.assertTrue(self.ov.visible)
        pill.GLib.timeout_add.assert_called_with(1000, mock.ANY)
        self.ov._auto_hide()
        self.assertFalse(self.ov.visible)

        self.ov._poll_status()  # same write: stays hidden
        self.assertFalse(self.ov.visible)

        self.write(state="idle", outcome="done", message="Pasted", timestamp=2)
        self.ov._poll_status()
        self.assertTrue(self.ov.visible)

    def test_level_ticks_do_not_rerender(self):
        self.write(state="recording", live_text="hi", level=0.1, timestamp=1)
        self.ov._poll_status()
        self.write(state="recording", live_text="hi", level=0.9, timestamp=2)
        self.ov._poll_status()
        self.assertEqual(self.ov.renders, 1)

    def test_busy_state_cancels_pending_hide(self):
        self.write(state="error", outcome="error", timestamp=1)
        self.ov._poll_status()
        pill.GLib.timeout_add.assert_called_with(3000, mock.ANY)
        self.write(state="recording", timestamp=2)
        self.ov._poll_status()
        pill.GLib.source_remove.assert_called_with(42)
        self.assertIsNone(self.ov.hide_timeout_id)

    def test_missing_file_hides(self):
        self.write(state="recording", timestamp=1)
        self.ov._poll_status()
        os.remove(self.path)
        self.ov._poll_status()
        self.assertFalse(self.ov.visible)


if __name__ == "__main__":
    unittest.main()
