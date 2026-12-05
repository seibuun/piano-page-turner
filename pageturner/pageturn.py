"""Decide when the page on screen should change, and change it."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

KEY_CODES = {"right": 124, "left": 123, "pagedown": 121, "pageup": 116, "down": 125, "up": 126}


@dataclass
class TurnPolicy:
    forward_conf: float = 0.65     # belief the next page is due, needed to turn forward
    forward_notes: int = 2         # ... held for this many new notes in a row
    back_conf: float = 0.9         # turning back (a repeat) needs much more certainty
    back_notes: int = 6
    settle_notes: int = 6          # notes to hear after starting or a manual turn before turning


class PageTurner:
    def __init__(self, n_pages: int, policy: TurnPolicy | None = None, start_page: int = 0,
                 sender=None):
        self.n_pages = n_pages
        self.policy = policy or TurnPolicy()
        self.page = start_page
        self.streak_page, self.streak = None, 0
        self.sender = sender or (lambda delta: None)
        self.log: list[tuple[float, int, int]] = []
        self.notes_heard = 0

    def manual(self, page: int) -> None:
        self.page = page
        self.streak_page, self.streak = None, 0
        self.notes_heard = 0

    def update(self, t: float, page_probs: np.ndarray, is_onset: bool) -> int | None:
        if not is_onset:
            return None
        self.notes_heard += 1
        if self.notes_heard < self.policy.settle_notes:
            return None
        best = int(np.argmax(page_probs))
        if best == self.page:
            self.streak_page, self.streak = None, 0
            return None
        forward = best == self.page + 1      # skipping pages needs as much proof as going back
        conf, need = ((self.policy.forward_conf, self.policy.forward_notes) if forward
                      else (self.policy.back_conf, self.policy.back_notes))
        if page_probs[best] < conf:
            self.streak_page, self.streak = None, 0
            return None
        self.streak = self.streak + 1 if self.streak_page == best else 1
        self.streak_page = best
        if self.streak < need:
            return None
        delta = best - self.page
        self.log.append((t, self.page, best))
        self.page = best
        self.streak_page, self.streak = None, 0
        self.sender(delta)
        return best


def preview_sender(forward_key: str = "right", back_key: str = "left", app: str = "Preview"):
    """Press arrow keys in a PDF viewer. macOS asks once for Accessibility access."""
    def send(delta: int) -> None:
        code = KEY_CODES[forward_key if delta > 0 else back_key]
        script = (f'tell application "{app}" to activate\n'
                  f'tell application "System Events"\n'
                  f'  repeat {abs(delta)} times\n    key code {code}\n  end repeat\nend tell')
        subprocess.Popen(["osascript", "-e", script],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return send
