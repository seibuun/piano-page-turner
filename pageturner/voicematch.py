"""Recognize the user's own "turn" / "back" by comparing against their recordings.

Each recording becomes a sequence of sound-shape frames (MFCCs: the standard
speech fingerprint). Live audio is searched for the stretch that best lines up
with any recording, allowing it to be said faster or slower (dynamic time
warping). A threshold learned from the user's recordings and from piano-only
audio decides what counts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 16000
WIN, HOP, NFFT = 400, 160, 512          # 25 ms windows every 10 ms
N_MELS, N_CEPS = 40, 13


def _mel_fb() -> np.ndarray:
    def hz2mel(f): return 2595 * np.log10(1 + f / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(100), hz2mel(7000), N_MELS + 2)
    bins = np.floor((NFFT + 1) * mel2hz(mels) / SR).astype(int)
    fb = np.zeros((N_MELS, NFFT // 2 + 1))
    for i in range(N_MELS):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        fb[i, a:b] = (np.arange(a, b) - a) / max(b - a, 1)
        fb[i, b:c] = (c - np.arange(b, c)) / max(c - b, 1)
    return fb


_FB = _mel_fb()
_DCT = np.cos(np.pi / N_MELS * (np.arange(N_MELS) + 0.5)[None, :] * np.arange(N_CEPS)[:, None])
_WINDOW = np.hamming(WIN)


def mfcc(audio: np.ndarray) -> np.ndarray:
    """(frames, 12) MFCCs without the loudness coefficient, mean-normalized."""
    audio = np.asarray(audio, dtype=np.float64)
    if len(audio) < WIN:
        return np.zeros((0, N_CEPS - 1))
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    n = 1 + (len(audio) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    frames = audio[idx] * _WINDOW
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2
    logmel = np.log(power @ _FB.T + 1e-8)
    ceps = logmel @ _DCT.T
    ceps = ceps[:, 1:]
    return ceps - ceps.mean(axis=0, keepdims=True)


def voiced(audio: np.ndarray, pad: float = 0.05) -> np.ndarray:
    """Trim a recording to the spoken word (the loud part)."""
    a = np.asarray(audio, dtype=np.float64)
    frame = 160
    e = np.array([np.sqrt(np.mean(a[i:i + frame] ** 2)) for i in range(0, len(a) - frame, frame)])
    if len(e) == 0:
        return a
    thr = max(e.max() * 0.1, np.percentile(e, 20) * 3)
    on = np.flatnonzero(e > thr)
    if len(on) == 0:
        return a
    s = max(0, on[0] * frame - int(pad * SR))
    t = min(len(a), (on[-1] + 1) * frame + int(pad * SR))
    return a[s:t]


def subseq_dtw(template: np.ndarray, x: np.ndarray, end_slack: int) -> float:
    """Best match of the whole template against any stretch of x that ends within
    the last `end_slack` frames. Cost per template frame (lower = more alike)."""
    T, B = len(template), len(x)
    if T == 0 or B == 0:
        return np.inf
    tn = template / (np.linalg.norm(template, axis=1, keepdims=True) + 1e-9)
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    cost = 1 - tn @ xn.T                              # cosine distance, (T, B)
    D = np.full((T, B), np.inf)
    D[0] = cost[0]                                    # may start anywhere
    for i in range(1, T):
        prev = D[i - 1]
        best = np.minimum(prev, np.concatenate([[np.inf], prev[:-1]]))   # same column / diagonal
        if B > 2:
            best = np.minimum(best, np.concatenate([[np.inf, np.inf], prev[:-2]]))  # skip (faster speech)
        D[i] = cost[i] + best
    return float(D[-1, max(0, B - end_slack):].min() / T)


@dataclass
class VoiceProfile:
    templates: dict[str, list[np.ndarray]] = field(default_factory=dict)
    threshold: dict[str, float] = field(default_factory=dict)

    def score(self, word: str, x_feats: np.ndarray, end_slack: int = 25) -> float:
        return min((subseq_dtw(t, x_feats, end_slack) for t in self.templates.get(word, [])),
                   default=np.inf)

    def matches(self, word: str, audio: np.ndarray) -> tuple[bool, float]:
        s = self.score(word, mfcc(audio))
        return s <= self.threshold.get(word, -1), s

    # ---- saving -----------------------------------------------------------
    def save(self, path: Path) -> None:
        np.savez(path, **{f"{w}_{i}": t for w, ts in self.templates.items() for i, t in enumerate(ts)})
        path.with_suffix(".json").write_text(json.dumps({"threshold": self.threshold}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "VoiceProfile":
        data = np.load(path)
        templates: dict[str, list[np.ndarray]] = {}
        for k in sorted(data.files, key=lambda k: (k.rsplit("_", 1)[0], int(k.rsplit("_", 1)[1]))):
            templates.setdefault(k.rsplit("_", 1)[0], []).append(data[k])
        meta = json.loads(path.with_suffix(".json").read_text())
        return cls(templates, meta["threshold"])


def train(recordings: dict[str, list[np.ndarray]], background: list[np.ndarray],
          window_s: float = 1.2) -> tuple[VoiceProfile, dict]:
    """Build a profile from word recordings and word-free background audio.

    The threshold sits between how well each recording matches the others
    (leave-one-out) and how well the background ever matches.
    """
    prof = VoiceProfile({w: [mfcc(voiced(r)) for r in rs] for w, rs in recordings.items()})
    report = {}
    win, step = int(window_s * SR), int(0.1 * SR)
    for w, temps in prof.templates.items():
        own = []
        for i, r in enumerate(recordings[w]):
            others = VoiceProfile({w: temps[:i] + temps[i + 1:]})
            own.append(others.score(w, mfcc(np.concatenate([np.zeros(4000), voiced(r), np.zeros(1600)]))))
        bg = []
        for b in background:
            for s in range(0, max(1, len(b) - win), step):
                bg.append(prof.score(w, mfcc(b[s:s + win])))
        own_hi = float(np.percentile(own, 90))
        bg_lo = float(np.min(bg)) if bg else own_hi * 2
        thr = own_hi + 0.35 * (bg_lo - own_hi) if bg_lo > own_hi else (own_hi + bg_lo) / 2
        prof.threshold[w] = thr
        report[w] = {"own_worst": round(own_hi, 3), "background_best": round(bg_lo, 3),
                     "threshold": round(thr, 3), "separated": bg_lo > own_hi}
    return prof, report
