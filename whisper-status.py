#!/usr/bin/env python3
"""
Floating status overlay for whisper-hotkey on GNOME.
Watches the status JSON file and displays a small pill at the top centre of the monitor.
"""

import json
import os
import sys

# Native Wayland GTK3 can't position the overlay, keep it above, or stop the
# compositor focusing it when shown, so it steals the paste. Use Xwayland,
# where mutter honours those hints. Must be set before GTK initialises.
if os.getenv("WAYLAND_DISPLAY") and os.getenv("DISPLAY"):
    os.environ["GDK_BACKEND"] = "x11"

import gi
gi.require_version('Gtk', '3.0')
gi.require_version('Gdk', '3.0')
from gi.repository import Gtk, Gdk, GLib

STATUS_FILE = os.path.join(
    os.getenv("XDG_RUNTIME_DIR", "/tmp"),
    "whisper-hotkey-status.json"
)

# The daemon spawns us; once it's gone we'd keep showing its last state.
PARENT_PID = os.getppid()
AUTO_HIDE_STATES = ("idle", "error")

# State -> (icon, label, css_class)
STATE_CONFIG = {
    "loading":      ("\u23f3", "Loading", "loading"),
    "recording":    ("\U0001f534", "REC", "recording"),
    "processing":   ("\u2699\ufe0f", "Processing", "processing"),
    "transcribing": ("\U0001f4dd", "Transcribing", "transcribing"),
    "idle":         ("\u23f8\ufe0f", "Idle", "idle"),
    "error":        ("\u26a0\ufe0f", "Error", "error"),
}

# Outcome (only with idle/error) -> (icon, label, css_class, hide_ms)
OUTCOME_CONFIG = {
    "done":      ("\u2705", "Done", "ok", 1000),
    "sent":      ("\u2705", "Sent", "ok", 1000),
    "copied":    ("\U0001f4cb", "Copied", "ok", 1000),
    "empty":     ("\U0001f507", "No speech", "empty", 3000),
    "no_signal": ("\U0001f507", "No mic signal", "error", 3000),
    "error":     ("\u26a0\ufe0f", "Error", "error", 3000),
}

CSS_CLASSES = {c[2] for c in STATE_CONFIG.values()} | {c[2] for c in OUTCOME_CONFIG.values()}
HIDE_MS = 3000
MAX_CHARS = 40

CSS = b"""
window {
    border-radius: 12px;
}

.overlay-box {
    padding: 12px 28px;
    border-radius: 16px;
    font-family: monospace;
    font-size: 26px;
    font-weight: bold;
}

.recording {
    background: rgba(220, 38, 38, 0.92);
    color: white;
}

.recording .dot {
    color: #ff6b6b;
    font-size: 18px;
}

.processing {
    background: rgba(217, 119, 6, 0.92);
    color: white;
}

.transcribing {
    background: rgba(37, 99, 235, 0.92);
    color: white;
}

.idle {
    background: rgba(55, 65, 81, 0.85);
    color: rgba(255, 255, 255, 0.7);
}

.error {
    background: rgba(185, 28, 28, 0.92);
    color: white;
}

.loading {
    background: rgba(75, 85, 99, 0.92);
    color: white;
}

.ok {
    background: rgba(22, 163, 74, 0.92);
    color: white;
}

.empty {
    background: rgba(245, 158, 11, 0.92);
    color: black;
}
"""


def ellipsize(text, limit, keep_end):
    """Collapse whitespace and cut to `limit` chars (monospace, so a fixed width)."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    if keep_end:
        return "\u2026" + text[-(limit - 1):]
    return text[:limit - 1] + "\u2026"


def pill_view(data):
    """Status dict -> (icon, text, css_class, hide_ms or None)."""
    def field(key):
        value = data.get(key)
        return value if isinstance(value, str) and value.strip() else ""

    state = data.get("state")
    known = state in STATE_CONFIG
    icon, label, css = STATE_CONFIG[state if known else "idle"]
    hide_ms = None if known and state not in AUTO_HIDE_STATES else HIDE_MS
    if state in AUTO_HIDE_STATES and data.get("outcome") in OUTCOME_CONFIG:
        icon, label, css, hide_ms = OUTCOME_CONFIG[data["outcome"]]

    if field("warning") or field("message"):
        text = ellipsize(field("warning") or field("message"), MAX_CHARS, keep_end=False)
    elif field("live_text"):
        text = ellipsize(field("live_text"), MAX_CHARS, keep_end=True)
    elif state == "recording" and field("input"):
        text = ellipsize(f"Listening on {field('input')}", MAX_CHARS, keep_end=False)
    else:
        text = label
    return icon, text, css, hide_ms


class StatusOverlay(Gtk.Window):
    def __init__(self):
        super().__init__(type=Gtk.WindowType.TOPLEVEL)

        # Window setup
        self.set_decorated(False)
        self.set_keep_above(True)
        self.set_skip_taskbar_hint(True)
        self.set_skip_pager_hint(True)
        self.set_resizable(False)
        self.set_type_hint(Gdk.WindowTypeHint.UTILITY)
        # Never take keyboard focus, or the paste lands in the overlay
        self.set_accept_focus(False)
        self.set_focus_on_map(False)

        # Transparency
        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self.set_visual(visual)
        self.set_app_paintable(True)

        # CSS
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(
            screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        # Layout
        self.box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.box.get_style_context().add_class("overlay-box")
        self.box.get_style_context().add_class("idle")
        self.box.set_halign(Gtk.Align.CENTER)
        self.add(self.box)

        self.icon_label = Gtk.Label()
        self.icon_label.set_text("\u23f8\ufe0f")
        self.box.pack_start(self.icon_label, False, False, 0)

        self.label = Gtk.Label()
        self.label.set_markup("<b>Idle</b>")
        self.box.pack_start(self.label, False, False, 0)

        self.current_state = None
        self.hide_timeout_id = None
        self._dragging = False
        self._drag_x = 0
        self._drag_y = 0
        self._custom_position = None

        # Enable mouse events for dragging
        self.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK |
            Gdk.EventMask.BUTTON_RELEASE_MASK |
            Gdk.EventMask.POINTER_MOTION_MASK
        )
        self.connect("button-press-event", self._on_button_press)
        self.connect("button-release-event", self._on_button_release)
        self.connect("motion-notify-event", self._on_motion)

        self.show_all()
        self._position_window()

        # Poll status file every 200ms
        GLib.timeout_add(200, self._poll_status)

    def _position_window(self):
        display = Gdk.Display.get_default()
        seat = display.get_default_seat()
        pointer = seat.get_pointer() if seat else None
        if pointer:
            _, x, y = pointer.get_position()
            monitor = display.get_monitor_at_point(x, y)
        else:
            monitor = display.get_primary_monitor() or display.get_monitor(0)
        self.resize(1, 1)  # shrink to the new label
        if self._custom_position:
            self.move(*self._custom_position)
            return
        # Centred on the monitor, just below GNOME's top bar: x from the full
        # monitor rect (the work area is also narrowed by the dock), y from the
        # work area (the top bar is 32 px on the primary monitor).
        geom = monitor.get_geometry()
        # The preferred size already reflects the new label; the allocation
        # still has the previous state's width until the next frame.
        width = self.get_preferred_size()[1].width
        x = geom.x + (geom.width - width) // 2
        y = monitor.get_workarea().y + 8
        self.move(x, y)

    def _on_button_press(self, widget, event):
        if event.button == 1:
            self._dragging = True
            self._drag_x = event.x
            self._drag_y = event.y

    def _on_button_release(self, widget, event):
        if event.button == 1:
            self._dragging = False

    def _on_motion(self, widget, event):
        if self._dragging:
            x = int(event.x_root - self._drag_x)
            y = int(event.y_root - self._drag_y)
            self.move(x, y)
            self._custom_position = (x, y)

    def _poll_status(self):
        if os.getppid() != PARENT_PID:
            Gtk.main_quit()
            return False
        try:
            with open(STATUS_FILE, "r") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError
        except (FileNotFoundError, ValueError, OSError):
            data = None

        if data is None:
            # No daemon running — hide
            if self.get_visible():
                self.hide()
            self.current_state = None
            return True

        view = pill_view(data)
        last_view, last_ts = self.current_state or (None, None)
        # A new timestamp re-shows an identical result; busy states ignore it so level ticks don't re-render.
        ts = data.get("timestamp")
        if view != last_view or (view[3] is not None and ts != last_ts):
            self._update_display(view)
        self.current_state = (view, ts)
        return True

    def _update_display(self, view):
        icon, text, css_class, hide_ms = view

        ctx = self.box.get_style_context()
        for cls in CSS_CLASSES:
            ctx.remove_class(cls)
        ctx.add_class(css_class)

        self.icon_label.set_text(icon)
        # set_text: dictated text may contain & or <, which would make markup fail and blank the label.
        self.label.set_text(text)

        # Cancel any pending hide
        if self.hide_timeout_id:
            GLib.source_remove(self.hide_timeout_id)
            self.hide_timeout_id = None

        if not self.get_visible():
            self.show_all()

        self._position_window()

        if hide_ms is not None:
            self.hide_timeout_id = GLib.timeout_add(hide_ms, self._auto_hide)

    def _auto_hide(self):
        self.hide_timeout_id = None
        if self.current_state and self.current_state[0][3] is not None:
            self.hide()
        return False


def main():
    overlay = StatusOverlay()
    try:
        Gtk.main()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
