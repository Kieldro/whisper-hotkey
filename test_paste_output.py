"""What post_transcribe pastes: back-to-back dictations into the same field
must not run together, and replacements fix known misrecognitions.
Clipboard, paste, sounds and notifications are stubbed; no mic or model.

    venv/bin/python test_paste_output.py
"""
import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

_RT = tempfile.mkdtemp(prefix="whisper-hotkey-test-")
atexit.register(shutil.rmtree, _RT, ignore_errors=True)
os.environ["TMPDIR"] = _RT + "/"
os.environ["XDG_RUNTIME_DIR"] = _RT  # Linux runtime dir: keep off the live daemon's log and status
os.environ.update(ENGINE="apple-streaming", AUTO_PASTE="true", ENABLE_POLISHING="false",
                  ENABLE_NOTIFICATIONS="false", ENABLE_OVERLAY="false")

DAEMON = os.getenv("DAEMON_PATH", str(Path(__file__).parent / "transcribe-daemon.py"))
spec = importlib.util.spec_from_file_location("transcribe_daemon_paste", DAEMON)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sys.excepthook = sys.__excepthook__  # the daemon's hook only logs, hiding test failures

field = []  # what the focused text field ends up holding
mod._copy_to_clipboard = lambda text: True
mod.paste_text = lambda text: (field.append(text), (True, "test"))[1]
mod.is_shift_held = lambda: False
mod.finish_shift_watch = lambda: False
mod.subprocess.run = lambda *a, **k: None  # no xdotool keyup on X11
mod.play_sound = lambda *a, **k: None
mod.time.sleep = lambda s: None


def test_consecutive_dictations_are_separated():
    field.clear()
    p = mod.TranscriptionPipeline()
    p.post_transcribe("Don't preface with review please before tomorrow's freeze")
    p.post_transcribe("Everyone is aware")
    assert "".join(field) == "Don't preface with review please before tomorrow's freeze Everyone is aware ", field


def test_return_value_and_status_have_no_separator():
    field.clear()
    assert mod.TranscriptionPipeline().post_transcribe("Look at my DMs") == "Look at my DMs"


def test_replacements_fix_known_misrecognitions():
    # The real replacements.json is each user's own and git-ignored: use a fixture.
    import json, tempfile, time
    fixture = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"light LLM": "LiteLLM", "Kotex": "Codex", "code X": "Codex", "Full sack": "fullstack",
               "open AI": "OpenAI", "non-ethic": "non-epic"}, fixture)
    fixture.close()
    os.utime(fixture.name, (time.time() + 5, time.time() + 5))
    mod.REPLACEMENTS_FILE = fixture.name
    cases = {
        "Should we do the cut over to light LLM?": "Should we do the cut over to LiteLLM?",
        "the options for Kotex or code X": "the options for Codex or Codex",
        "Also, don't review Full sack PR": "Also, don't review fullstack PR",
        "an open AI friendly harness": "an OpenAI friendly harness",
        "the maintenance and non-ethic stories": "the maintenance and non-epic stories",
    }
    for heard, want in cases.items():
        assert mod.apply_word_replacements(heard) == want, (heard, mod.apply_word_replacements(heard))
    os.unlink(fixture.name)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
