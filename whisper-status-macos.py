#!/usr/bin/env python3
"""Floating status overlay for whisper-hotkey on macOS (AppKit / pyobjc).

A compact click-through HUD pill at the top center of the screen the
pointer is on. Dark translucent blur base, a state dot or four-bar input
level meter on the left, SF Pro label on the right.

Display rules live in module-level pure functions (display_text,
hide_delay, ...) so they can be tested without a window.
"""
import json
import os

from AppKit import (
    NSApplication, NSApplicationActivationPolicyAccessory,
    NSPanel, NSWindowStyleMaskBorderless, NSWindowStyleMaskNonactivatingPanel,
    NSBackingStoreBuffered, NSScreenSaverWindowLevel,
    NSScreen, NSColor, NSTextField, NSFont, NSFontWeightSemibold,
    NSTimer, NSTextAlignmentLeft, NSMakeRect, NSMakePoint,
    NSView, NSVisualEffectView,
    NSVisualEffectMaterialHUDWindow,
    NSVisualEffectBlendingModeBehindWindow,
    NSVisualEffectStateActive,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSEvent, NSWorkspace, NSAppearance, NSAppearanceNameVibrantDark,
    NSViewWidthSizable, NSViewHeightSizable,
    NSLineBreakByTruncatingHead, NSLineBreakByTruncatingTail,
    NSWindowSharingNone,
)
from Foundation import NSObject, NSNumber
from Quartz import CGColorCreateGenericRGB, CABasicAnimation
import objc


STATUS_FILE = os.path.join(
    os.getenv("TMPDIR", "/tmp").rstrip("/"),
    "whisper-hotkey-status.json",
)

# The daemon spawns us; once it's gone we'd keep showing its last state.
PARENT_PID = os.getppid()

GREEN = (0.30, 0.85, 0.45)
AMBER = (1.00, 0.72, 0.20)
RED = (1.00, 0.35, 0.35)

# state -> (label, dot color)
STATE_CONFIG = {
    "loading":      ("Starting",     (0.62, 0.58, 1.00)),
    "recording":    ("Recording",    (1.00, 0.25, 0.28)),
    "processing":   ("Processing",   AMBER),
    "transcribing": ("Transcribing", (0.35, 0.70, 1.00)),
    "idle":         ("Idle",         (0.72, 0.76, 0.82)),
    "error":        ("Error",        RED),
}
ACTIVE_STATES = ("loading", "recording", "processing", "transcribing")
RESULT_STATES = ("idle", "error")

# outcome -> (fallback label, color); only meaningful with a result state
OUTCOME_CONFIG = {
    "done":      ("Done",                GREEN),
    "sent":      ("Sent",                GREEN),
    "copied":    ("Copied to clipboard", GREEN),
    "empty":     ("No speech",           AMBER),
    "no_signal": ("No mic signal",       RED),
    "error":     ("Error",               RED),
}
SUCCESS_OUTCOMES = ("done", "sent", "copied")
SUCCESS_HIDE_S = 1.0
DEFAULT_HIDE_S = 3.0

HEIGHT = 44.0
CORNER_RADIUS = HEIGHT / 2         # true capsule
DOT_SIZE = 14.0
BAR_COUNT = 4
BAR_W = 3.0
BAR_GAP = 2.5
BAR_MIN_H = 3.0
BAR_MAX_H = 18.0
# Left slot fits either the dot or the meter so the label never shifts.
SLOT_W = BAR_COUNT * BAR_W + (BAR_COUNT - 1) * BAR_GAP
SIDE_PAD = 20.0
SLOT_TO_LABEL_GAP = 12.0
FONT_POINT_SIZE = 18.0
TOP_MARGIN = 40.0                  # below the visible frame top (menu bar excluded)
BOTTOM_MARGIN = 90.0               # above the Dock, near where the text cursor usually is
MAX_LABEL_WIDTH = 700.0
LABEL_X = SIDE_PAD + SLOT_W + SLOT_TO_LABEL_GAP


def _str(data, key):
    v = data.get(key)
    return v if isinstance(v, str) else ""


def state_of(data):
    return data.get("state") if isinstance(data.get("state"), str) else "idle"


def outcome_of(data):
    """Outcome only counts on a result state, and only if known."""
    o = data.get("outcome")
    if state_of(data) in RESULT_STATES and o in OUTCOME_CONFIG:
        return o
    return None


def state_label(data):
    o = outcome_of(data)
    if o:
        return OUTCOME_CONFIG[o][0]
    return STATE_CONFIG.get(state_of(data), STATE_CONFIG["idle"])[0]


def display_text(data):
    """Priority: warning, message, live_text, 'Listening on <input>', label."""
    for key in ("warning", "message", "live_text"):
        if _str(data, key):
            return _str(data, key)
    if state_of(data) == "recording" and _str(data, "input"):
        return f"Listening on {_str(data, 'input')}"
    return state_label(data)


def truncate_head(data):
    """Live text keeps its newest words; warnings and messages keep their start."""
    return not (_str(data, "warning") or _str(data, "message")) and bool(_str(data, "live_text"))


def dot_color(data):
    o = outcome_of(data)
    if o:
        return OUTCOME_CONFIG[o][1]
    return STATE_CONFIG.get(state_of(data), STATE_CONFIG["idle"])[1]


def level_of(data):
    """Clamped input level while recording, else None."""
    v = data.get("level")
    if state_of(data) != "recording" or isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return min(max(float(v), 0.0), 1.0)


def meter_bars(level):
    """(height, alpha) per bar; bars fill left to right like signal strength."""
    bars = []
    for i in range(BAR_COUNT):
        fill = min(max(level * BAR_COUNT - i, 0.0), 1.0)
        cap = BAR_MIN_H + (BAR_MAX_H - BAR_MIN_H) * (i + 1) / BAR_COUNT
        bars.append((BAR_MIN_H + (cap - BAR_MIN_H) * fill, 0.35 + 0.65 * fill))
    return bars


def should_pulse(data, reduce_motion):
    return state_of(data) == "recording" and level_of(data) is None and not reduce_motion


def hide_delay(data):
    """Seconds until auto-hide, or None to stay up."""
    state = state_of(data)
    if state in ACTIVE_STATES:
        return None
    if outcome_of(data) in SUCCESS_OUTCOMES:
        return SUCCESS_HIDE_S
    return DEFAULT_HIDE_S


def change_kind(prev, data):
    """'state' needs a full re-render (resize, animations, re-show, hide timer);
    'content' only text and meter; None nothing."""
    if prev is None:
        return "state"
    if (state_of(prev), outcome_of(prev)) != (state_of(data), outcome_of(data)):
        return "state"
    if prev.get("started_at") != data.get("started_at"):
        return "state"
    # A repeated identical result must show again; bare idle rewrites must not.
    if outcome_of(data) and prev.get("timestamp") != data.get("timestamp"):
        return "state"
    keys = ("warning", "message", "live_text", "input", "level")
    if any(prev.get(k) != data.get(k) for k in keys):
        return "content"
    return None


def is_new_recording(prev, data):
    if state_of(data) != "recording":
        return False
    return prev is None or state_of(prev) != "recording" or prev.get("started_at") != data.get("started_at")


def next_label_width(current, natural, grow_only):
    natural = min(natural, MAX_LABEL_WIDTH)
    return max(current, natural) if grow_only else natural


def read_status(path=STATUS_FILE):
    """Parsed dict, None if the file is missing, or ... if unreadable/partial."""
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (ValueError, OSError):
        return ...
    return data if isinstance(data, dict) else ...


def pill_position(env=os.environ):
    """PILL_POSITION=bottom (default, close to the text you dictate into) or top."""
    return "top" if env.get("PILL_POSITION", "bottom").strip().lower() == "top" else "bottom"


def pill_origin(vf_x, vf_y, vf_w, vf_h, win_w, position):
    """Bottom-left corner of the pill, centred horizontally in the visible frame."""
    x = vf_x + (vf_w - win_w) / 2
    y = vf_y + BOTTOM_MARGIN if position == "bottom" else vf_y + vf_h - HEIGHT - TOP_MARGIN
    return x, y


def hide_from_sharing(env=os.environ):
    return env.get("PILL_HIDE_FROM_SHARING", "true").strip().lower() != "false"


def _rgb(c, alpha=1.0):
    return CGColorCreateGenericRGB(c[0], c[1], c[2], alpha)


class StatusOverlay(NSObject):
    """Owns the HUD panel and polls the status file on a timer."""

    def init(self):
        self = objc.super(StatusOverlay, self).init()
        if self is None:
            return None

        mask = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
        self.window = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 160, HEIGHT),
            mask, NSBackingStoreBuffered, False,
        )
        self.window.setLevel_(NSScreenSaverWindowLevel)
        self.window.setOpaque_(False)
        self.window.setBackgroundColor_(NSColor.clearColor())
        self.window.setHasShadow_(True)
        self.window.setIgnoresMouseEvents_(True)
        if hide_from_sharing():
            # Keeps live dictation out of screen shares and recordings.
            self.window.setSharingType_(NSWindowSharingNone)
        self.window.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        self.blur = NSVisualEffectView.alloc().initWithFrame_(
            NSMakeRect(0, 0, 160, HEIGHT))
        self.blur.setMaterial_(NSVisualEffectMaterialHUDWindow)
        self.blur.setBlendingMode_(NSVisualEffectBlendingModeBehindWindow)
        self.blur.setState_(NSVisualEffectStateActive)
        # Vibrant appearances are only valid on an effect view, not the panel.
        self.blur.setAppearance_(NSAppearance.appearanceNamed_(NSAppearanceNameVibrantDark))
        self.blur.setWantsLayer_(True)
        self.blur.layer().setCornerRadius_(CORNER_RADIUS)
        self.blur.layer().setMasksToBounds_(True)
        self.blur.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
        self.window.setContentView_(self.blur)

        # Opaque backing shown only under Reduce Transparency.
        self.fill = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 160, HEIGHT))
        self.fill.setWantsLayer_(True)
        self.fill.layer().setBackgroundColor_(_rgb((0.11, 0.11, 0.12)))
        self.fill.setAutoresizingMask_(NSViewWidthSizable | NSViewHeightSizable)
        self.fill.setHidden_(True)
        self.blur.addSubview_(self.fill)

        self.dot = NSView.alloc().initWithFrame_(NSMakeRect(
            SIDE_PAD + (SLOT_W - DOT_SIZE) / 2, (HEIGHT - DOT_SIZE) / 2, DOT_SIZE, DOT_SIZE))
        self.dot.setWantsLayer_(True)
        self.dot.layer().setCornerRadius_(DOT_SIZE / 2)
        self.blur.addSubview_(self.dot)

        self.bars = []
        for i in range(BAR_COUNT):
            bar = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, BAR_W, BAR_MIN_H))
            bar.setWantsLayer_(True)
            bar.layer().setCornerRadius_(BAR_W / 2)
            bar.setHidden_(True)
            self.blur.addSubview_(bar)
            self.bars.append(bar)

        self.label = NSTextField.alloc().initWithFrame_(NSMakeRect(LABEL_X, 0, 100, HEIGHT))
        self.label.setBezeled_(False)
        self.label.setDrawsBackground_(False)
        self.label.setEditable_(False)
        self.label.setSelectable_(False)
        self.label.setAlignment_(NSTextAlignmentLeft)
        self.label.setFont_(NSFont.systemFontOfSize_weight_(FONT_POINT_SIZE, NSFontWeightSemibold))
        self.label.setTextColor_(NSColor.whiteColor())
        self.label.cell().setUsesSingleLineMode_(True)
        self.label.setStringValue_("")
        self.blur.addSubview_(self.label)

        self.data = None
        self.label_w = 0.0
        self.hide_timer = None
        return self

    def tick_(self, timer):
        if os.getppid() != PARENT_PID:
            NSApplication.sharedApplication().terminate_(None)
            return
        data = read_status()
        if data is ...:
            return  # keep showing the last good state rather than flicker
        if data is None:
            self.data = None
            self.label_w = 0.0
            self._cancel_hide()
            if self.window.isVisible():
                self.window.orderOut_(None)
            return
        kind = change_kind(self.data, data)
        prev, self.data = self.data, data
        if kind == "state":
            self._render_state(prev, data)
        elif kind == "content":
            self._render_content(data, grow_only=True)

    def autoHide_(self, timer):
        self.hide_timer = None
        if self.data is not None and hide_delay(self.data) is not None:
            self.window.orderOut_(None)

    @objc.python_method
    def _cancel_hide(self):
        if self.hide_timer is not None:
            self.hide_timer.invalidate()
            self.hide_timer = None

    @objc.python_method
    def _render_content(self, data, grow_only):
        """Text, truncation side, meter and width; no animation restarts."""
        self.label.cell().setLineBreakMode_(
            NSLineBreakByTruncatingHead if truncate_head(data) else NSLineBreakByTruncatingTail)
        self.label.setStringValue_(display_text(data))
        natural = self.label.cell().cellSize().width
        width = next_label_width(self.label_w, natural, grow_only)
        level = level_of(data)
        for bar in self.bars:
            bar.setHidden_(level is None)
        self.dot.setHidden_(level is not None)
        if level is not None:
            x = SIDE_PAD
            color = dot_color(data)
            for bar, (h, alpha) in zip(self.bars, meter_bars(level)):
                bar.setFrame_(NSMakeRect(x, (HEIGHT - BAR_MAX_H) / 2, BAR_W, h))
                bar.layer().setBackgroundColor_(_rgb(color, alpha))
                x += BAR_W + BAR_GAP
        if width != self.label_w:
            self.label_w = width
            self._resize()

    @objc.python_method
    def _resize(self):
        h = self.label.cell().cellSize().height
        self.label.setFrame_(NSMakeRect(LABEL_X, (HEIGHT - h) / 2, self.label_w, h))
        pill_w = LABEL_X + self.label_w + SIDE_PAD
        f = self.window.frame()
        center_x = f.origin.x + f.size.width / 2
        self.window.setFrame_display_(
            NSMakeRect(center_x - pill_w / 2, f.origin.y, pill_w, HEIGHT), True)

    @objc.python_method
    def _render_state(self, prev, data):
        ws = NSWorkspace.sharedWorkspace()
        reduce_motion = ws.accessibilityDisplayShouldReduceMotion()
        self.fill.setHidden_(not ws.accessibilityDisplayShouldReduceTransparency())

        # Width only grows from the start of a recording until its result.
        grow_only = (state_of(data) in ("recording", "processing", "transcribing")
                     and not is_new_recording(prev, data))
        self._render_content(data, grow_only)
        self.dot.layer().setBackgroundColor_(_rgb(dot_color(data)))
        self.dot.layer().removeAllAnimations()
        if should_pulse(data, reduce_motion):
            pulse = CABasicAnimation.animationWithKeyPath_("opacity")
            pulse.setFromValue_(NSNumber.numberWithDouble_(1.0))
            pulse.setToValue_(NSNumber.numberWithDouble_(0.3))
            pulse.setDuration_(0.85)
            pulse.setAutoreverses_(True)
            pulse.setRepeatCount_(1e9)
            self.dot.layer().addAnimation_forKey_(pulse, "pulse")
        # Re-place only on show or a new recording, so the pill never jumps
        # displays mid-dictation when the pointer moves.
        if not self.window.isVisible() or is_new_recording(prev, data):
            self._reposition()
        self.window.orderFrontRegardless()
        self._cancel_hide()
        delay = hide_delay(data)
        if delay is not None:
            self.hide_timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                delay, self, "autoHide:", None, False,
            )

    @objc.python_method
    def _reposition(self):
        """Centred on the screen under the pointer (mainScreen is unreliable
        in an accessory process with several displays)."""
        mouse = NSEvent.mouseLocation()
        target = None
        for s in NSScreen.screens():
            f = s.frame()
            if (f.origin.x <= mouse.x < f.origin.x + f.size.width
                    and f.origin.y <= mouse.y < f.origin.y + f.size.height):
                target = s
                break
        if target is None:
            target = NSScreen.mainScreen()
        if target is None:
            return
        vf = target.visibleFrame()
        win_w = self.window.frame().size.width
        x, y = pill_origin(vf.origin.x, vf.origin.y, vf.size.width, vf.size.height, win_w, pill_position())
        self.window.setFrameOrigin_(NSMakePoint(x, y))


# objc needs explicit selector signatures for methods called via NSTimer/target
StatusOverlay.tick_ = objc.selector(StatusOverlay.tick_, signature=b"v@:@")
StatusOverlay.autoHide_ = objc.selector(StatusOverlay.autoHide_, signature=b"v@:@")


def main():
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    overlay = StatusOverlay.alloc().init()
    NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        0.2, overlay, "tick:", None, True,
    )
    app.run()


if __name__ == "__main__":
    main()
