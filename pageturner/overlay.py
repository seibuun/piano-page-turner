"""A small see-through badge in the top-right corner while the voice turner runs.

It floats over every app and Space, ignores the mouse, and never takes focus, so
arrow keys keep going to your music app.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import objc
from AppKit import (NSApplication, NSApplicationActivationPolicyAccessory, NSBackingStoreBuffered,
                    NSColor, NSFont, NSImage, NSImageView, NSMakeRect, NSPanel, NSScreen,
                    NSStatusWindowLevel, NSTextField, NSVisualEffectView,
                    NSWindowCollectionBehaviorCanJoinAllSpaces,
                    NSWindowCollectionBehaviorFullScreenAuxiliary,
                    NSWindowCollectionBehaviorIgnoresCycle, NSWindowCollectionBehaviorStationary,
                    NSWindowStyleMaskBorderless, NSWindowStyleMaskNonactivatingPanel)
from Foundation import NSObject, NSTimer
from PyObjCTools import AppHelper

LOGO = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
W, H, MARGIN = 236, 54, 14
IDLE_TEXT = "Listening · say “turn” or “back”"


class _Ticker(NSObject):
    def initWithCallback_(self, cb):
        self = objc.super(_Ticker, self).init()
        if self is None:
            return None
        self.cb = cb
        return self

    def tick_(self, _timer):
        self.cb()


def _label(text: str, size: float, bold: bool, frame) -> NSTextField:
    f = NSTextField.labelWithString_(text)
    f.setFrame_(frame)
    f.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
    f.setTextColor_(NSColor.whiteColor())
    return f


class Overlay:
    """Thread-safe: call show_command / show_message from any thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._text, self._until, self._color = IDLE_TEXT, 0.0, None
        self._shown = None

    def show_command(self, text: str) -> None:
        with self._lock:
            self._text, self._until, self._color = text, time.time() + 1.6, "go"

    def show_message(self, text: str, seconds: float = 6.0) -> None:
        with self._lock:
            self._text, self._until, self._color = text, time.time() + seconds, "warn"

    # ---- main thread only -------------------------------------------------
    def _build(self) -> None:
        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

        vis = NSScreen.mainScreen().visibleFrame()
        x = vis.origin.x + vis.size.width - W - MARGIN
        y = vis.origin.y + vis.size.height - H - MARGIN
        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, W, H),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered, False)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setLevel_(NSStatusWindowLevel)
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setAlphaValue_(0.88)
        panel.setCollectionBehavior_(NSWindowCollectionBehaviorCanJoinAllSpaces
                                     | NSWindowCollectionBehaviorStationary
                                     | NSWindowCollectionBehaviorFullScreenAuxiliary
                                     | NSWindowCollectionBehaviorIgnoresCycle)

        blur = NSVisualEffectView.alloc().initWithFrame_(NSMakeRect(0, 0, W, H))
        blur.setMaterial_(13)            # HUD window
        blur.setBlendingMode_(0)         # behind window
        blur.setState_(1)                # always active
        blur.setWantsLayer_(True)
        blur.layer().setCornerRadius_(14)
        blur.layer().setMasksToBounds_(True)

        logo = NSImageView.alloc().initWithFrame_(NSMakeRect(9, 9, 36, 36))
        logo.setImage_(NSImage.alloc().initWithContentsOfFile_(str(LOGO)))
        blur.addSubview_(logo)
        blur.addSubview_(_label("Page Turner", 12.5, True, NSMakeRect(52, 28, W - 60, 18)))
        self._status = _label(IDLE_TEXT, 11, False, NSMakeRect(52, 9, W - 60, 16))
        blur.addSubview_(self._status)

        panel.setContentView_(blur)
        panel.orderFrontRegardless()
        self._panel = panel
        self._ticker = _Ticker.alloc().initWithCallback_(self._refresh)
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.1, self._ticker, "tick:", None, True)

    def _refresh(self) -> None:
        with self._lock:
            if self._until and time.time() > self._until:
                self._text, self._until, self._color = IDLE_TEXT, 0.0, None
            state = (self._text, self._color)
        if state == self._shown:
            return
        self._shown = state
        text, color = state
        self._status.setStringValue_(text)
        self._status.setTextColor_({"go": NSColor.systemGreenColor(),
                                    "warn": NSColor.systemOrangeColor()}.get(color, NSColor.whiteColor()))

    def run(self, worker) -> None:
        """Show the badge and run `worker(self)` in the background until it returns."""
        self._build()

        def wrapped():
            try:
                worker(self)
            except Exception as e:  # show the problem, then quit
                self.show_message(f"Stopped: {e}"[:60], 5)
                time.sleep(5)
            AppHelper.callAfter(AppHelper.stopEventLoop)

        threading.Thread(target=wrapped, daemon=True).start()
        AppHelper.runEventLoop(installInterrupt=True)
