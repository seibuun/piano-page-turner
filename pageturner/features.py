"""Turn microphone audio into what the follower compares against the score:
a 12-bin pitch-class profile of what is sounding, and one of what just started."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 22050          # analysis sample rate
N_FFT = 4096        # ~186 ms window: enough to separate low piano notes
HOP = 512           # ~23 ms between frames (43 frames a second)
PITCHES = np.arange(24, 109)   # C1 .. C8


def _filterbank() -> np.ndarray:
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    with np.errstate(divide="ignore"):
        semis = 12 * np.log2(np.maximum(freqs, 1e-6) / 440.0) + 69
    W = np.maximum(0.0, 1 - np.abs(semis[None, :] - PITCHES[:, None]))   # triangle, ±1 semitone
    for r, p in enumerate(PITCHES):                       # low notes: at least the nearest bin
        if W[r].sum() == 0:
            W[r, np.argmin(np.abs(semis - p))] = 1.0
    return W / W.sum(1, keepdims=True)


_W = _filterbank()
_FOLD = np.zeros((len(PITCHES), 12))
_FOLD[np.arange(len(PITCHES)), PITCHES % 12] = 1
_WINDOW = np.hanning(N_FFT)


@dataclass
class Frame:
    t: float                 # seconds since start
    level: float             # loudness, dB relative to full scale
    sound: np.ndarray        # 12 pitch classes, unit length: everything ringing
    onset: np.ndarray        # 12 pitch classes, unit length: what just got louder
    onset_strength: float
    is_onset: bool
    active: bool = True      # loud enough above the room's background to be playing


class FeatureExtractor:
    """Feed audio in any block size; get frames out."""

    def __init__(self, onset_threshold: float = 1.6, min_level_db: float = -55.0):
        self.buf = np.zeros(0, dtype=np.float32)
        self.prev = np.zeros(len(PITCHES))
        self.peak = 1e-4
        self.n_frames = 0
        self.flux_hist: list[float] = []
        self.last_onset_t = -1.0
        self.onset_threshold = onset_threshold
        self.min_level_db = min_level_db
        self.floor_margin = 0.3              # log units above the median bin
        self.flux_margin = 0.15              # ignore smaller rises (noise flicker)
        self.gather = 4                      # frames (~90 ms) of new-note energy per onset
        self.pending: np.ndarray | None = None
        self.pending_frames = 0
        self.pending_strength = 0.0
        # Background of the room, learned while listening: a level that drops
        # quickly to the quietest moments and creeps up slowly.
        self.noise_db: float | None = None
        self.noise_S: np.ndarray | None = None
        self.gate_db = 8.0                   # a note must be this much above the background
        self.calibrated = False
        self.last_S = np.zeros(len(PITCHES))

    def calibrate(self, levels_db: list[float], spectra: list[np.ndarray]) -> float:
        """Set the room's background from a few quiet seconds, and keep it fixed."""
        self.noise_db = float(np.percentile(levels_db, 90))
        self.noise_S = np.percentile(np.array(spectra), 90, axis=0)
        self.peak = max(self.peak, 10 * float(self.noise_S.max()))
        self.calibrated = True
        return self.noise_db

    def push(self, audio: np.ndarray) -> list[Frame]:
        self.buf = np.concatenate([self.buf, audio.astype(np.float32)])
        out = []
        while len(self.buf) >= N_FFT:
            out.append(self._frame(self.buf[:N_FFT]))
            self.buf = self.buf[HOP:]
        return out

    def _frame(self, x: np.ndarray) -> Frame:
        t = (self.n_frames * HOP + N_FFT) / SR      # end of the window = "now"
        self.n_frames += 1
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-10)
        level = 20 * np.log10(rms)
        S = _W @ np.abs(np.fft.rfft(x * _WINDOW))
        if self.noise_db is None:
            self.noise_db, self.noise_S = level, S.copy()
        elif not self.calibrated:
            self.noise_db = level if level < self.noise_db else self.noise_db + 0.002
            self.noise_S = np.where(S < self.noise_S, S, self.noise_S * 1.0002)
        self.last_S = S
        active = level > self.noise_db + self.gate_db * 0.75
        # Scale by the loudest recent sound, but never let silence be scaled up:
        # the scale stays at least ~20 dB above the room's background.
        self.peak = max(self.peak * 0.9995, float(S.max()), 10 * float(self.noise_S.max()))
        L = np.log1p(100 * S / self.peak)
        # Keep only what stands above this frame's background (noise, room hum).
        Lc = np.maximum(0.0, L - np.median(L) - self.floor_margin)
        flux = np.maximum(0.0, L - self.prev - self.flux_margin)
        tonal = flux * (Lc > 0)              # rises at real pitches, not the attack's click
        self.prev = L
        strength = float(flux.sum())

        sound = Lc @ _FOLD
        sound /= max(np.linalg.norm(sound), 1e-9)

        hist = self.flux_hist[-43:]          # last second
        base = float(np.median(hist)) if hist else strength
        self.flux_hist.append(strength)
        detected = (level > self.min_level_db
                    and level > self.noise_db + self.gate_db
                    and strength > self.onset_threshold * base + 0.8
                    and t - self.last_onset_t > 0.05)

        # A note is detected as soon as it enters the window, when little of it is
        # in view. Gather what gets louder over the next few frames, then report it.
        emit = None
        if self.pending is not None and (detected or self.pending_frames >= self.gather):
            emit, emit_strength = self.pending, self.pending_strength
            self.pending = None
        if detected:
            self.last_onset_t = t
            self.pending = tonal @ _FOLD
            self.pending_frames = 0
            self.pending_strength = strength
        elif self.pending is not None:
            self.pending += tonal @ _FOLD
            self.pending_frames += 1
        if emit is not None:
            onset = emit / max(np.linalg.norm(emit), 1e-9)
            return Frame(t, level, sound, onset, emit_strength, True, active)
        return Frame(t, level, sound, np.zeros(12), strength, False, active)
