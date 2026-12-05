"""Keep a running belief about where in the score the player is.

The belief is a probability for every event in the piece. Each time a new note is
heard, probability flows forward one or two events (tempo never matters: nothing
moves until something is played), and a little spreads everywhere so a restart,
a repeat or a jump back can be picked up. Then every event is scored on how well
its expected pitches match what the microphone hears.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import Frame
from .score import Piece, templates


@dataclass
class FollowerConfig:
    stay: float = 0.15          # on a new note: chance it was the same event (rolled chord, retake)
    step1: float = 0.62         # ... the next event
    step2: float = 0.13         # ... skipped one (missed note)
    step3: float = 0.05
    back1: float = 0.02         # ... went back one
    jump: float = 0.003         # ... anywhere at all (restart, repeat, practising a bar)
    drift: float = 0.004        # between notes: chance per frame of having moved on unheard
    k_onset: float = 6.0        # how sharply the new-note match is trusted
    k_sound: float = 3.0        # ... the ringing-sound match, on a new note
    k_sustain: float = 0.2      # ... the ringing-sound match between notes
    off_page: float = 0.95      # per new note, weight on places not on the page shown or the next
    off_page_jump: float = 0.1  # a jump lands off those pages this much less often


class Follower:
    def __init__(self, piece: Piece, cfg: FollowerConfig | None = None, start_event: int | None = None):
        self.piece = piece
        self.cfg = cfg or FollowerConfig()
        self.T_on, self.T_sound = templates(piece)
        n = len(piece.events)
        self.n = n
        self.belief = np.full(n, 0.5 / n)
        s = 0 if start_event is None else start_event
        self.belief[s:s + 4] += 0.5 / len(self.belief[s:s + 4])
        self.pages = np.array([e.page for e in piece.events])
        self._weights_for: int | None = None

    def _page_weights(self, shown: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Music repeats; the page on screen says which copy you are probably in."""
        if shown is None:
            ones = np.ones(self.n)
            return ones, ones / self.n
        if self._weights_for != shown:
            near = (self.pages == shown) | (self.pages == shown + 1)
            self._mult = np.where(near, 1.0, self.cfg.off_page)
            jump = np.where(near, 1.0, self.cfg.off_page_jump)
            self._jump = jump / jump.sum()
            self._weights_for = shown
        return self._mult, self._jump

    def _shift(self, a: np.ndarray, k: int) -> np.ndarray:
        out = np.zeros_like(a)
        if k > 0:
            out[k:] = a[:-k]
            out[-1] += a[-k:].sum()          # the last event absorbs overflow
        elif k < 0:
            out[:k] = a[-k:]
            out[0] += a[:-k].sum()
        else:
            out[:] = a
        return out

    def update(self, f: Frame, shown_page: int | None = None) -> None:
        c = self.cfg
        b = self.belief
        if f.is_onset:
            mult, jump_to = self._page_weights(shown_page)
            moved = (c.stay * b + c.step1 * self._shift(b, 1) + c.step2 * self._shift(b, 2)
                     + c.step3 * self._shift(b, 3) + c.back1 * self._shift(b, -1))
            moved = moved / (c.stay + c.step1 + c.step2 + c.step3 + c.back1)
            b = ((1 - c.jump) * moved + c.jump * jump_to) * mult
            score = c.k_onset * (self.T_on @ f.onset) + c.k_sound * (self.T_sound @ f.sound)
        elif not f.active:
            return                      # silence: nothing to learn, don't drift
        else:
            b = (1 - c.drift) * b + c.drift * self._shift(b, 1)
            score = c.k_sustain * (self.T_sound @ f.sound)
        b = b * np.exp(score - score.max())
        self.belief = b / b.sum()

    def reset_to_page(self, page: int) -> None:
        """You turned to this page yourself: you're about to play from it, most
        likely from the top."""
        on = np.flatnonzero(self.pages == page)
        if len(on) == 0:
            return
        b = np.full(self.n, 0.03 / self.n)
        b[on] += 0.3 / len(on)
        top = on[:8]
        b[top] += 0.67 / len(top)
        self.belief = b / b.sum()

    @property
    def position(self) -> int:
        return int(np.argmax(self.belief))

    def page_probabilities(self, display_page: np.ndarray, n_pages: int) -> np.ndarray:
        return np.bincount(display_page, weights=self.belief, minlength=n_pages)
