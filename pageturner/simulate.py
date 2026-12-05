"""Fake a practice session: synthesize piano-like audio from the score, played the
way someone learning a piece plays (slow, uneven, stopping, repeating bars, wrong
notes), then run it through the follower and page turner and grade the result."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import SR, FeatureExtractor, HOP
from .follower import Follower, FollowerConfig
from .pageturn import PageTurner, TurnPolicy
from .score import Piece


@dataclass
class Segment:
    start: int                 # first event played
    end: int                   # last event played (inclusive)
    pause_after: float = 0.0   # seconds of silence after this segment


@dataclass
class Scenario:
    name: str
    segments: list[Segment]
    quarter_sec: float = 0.6       # base tempo: seconds per quarter note
    tempo_wobble: float = 0.0      # random tempo drift (0.1 = ±10%-ish per note)
    wrong_notes: float = 0.0       # fraction of notes played a semitone or two off
    missed_notes: float = 0.0      # fraction of notes left out
    hesitations: float = 0.0       # chance per event of a 0.5–1.5 s hiccup
    lead_silence: float = 0.0      # seconds of just room noise before playing
    piano_gain_db: float = 0.0     # how loud the piano is against the room noise
    seed: int = 0


@dataclass
class Played:
    audio: np.ndarray
    times: list[float] = field(default_factory=list)    # when each played event sounded
    events: list[int] = field(default_factory=list)     # which score event it was


def _tone(pitch: int, length: float, vel: float, rng) -> np.ndarray:
    f0 = 440.0 * 2 ** ((pitch - 69) / 12)
    ring = min(length + 0.25, 2.5)
    n = int(ring * SR)
    t = np.arange(n) / SR
    tau = 2.2 * 2 ** (-(pitch - 60) / 18)                # low notes ring longer
    env = np.exp(-t / tau) * np.minimum(1, t / 0.004)
    release = np.clip((ring - t) / 0.2, 0, 1)
    out = np.zeros(n)
    B = 3e-4
    for k in range(1, 9):
        fk = k * f0 * np.sqrt(1 + B * k * k)
        if fk > SR / 2 - 500:
            break
        out += (1 / k ** 1.3) * np.exp(-t * k * 0.6) * np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.3))
    return vel * out * env * release


def perform(piece: Piece, sc: Scenario) -> Played:
    rng = np.random.default_rng(sc.seed)
    ev = piece.events
    played = Played(np.zeros(0))
    notes: list[tuple[float, int, float, float]] = []
    clock = 0.5 + sc.lead_silence
    qs = sc.quarter_sec
    for seg in sc.segments:
        for k in range(seg.start, seg.end + 1):
            e = ev[k]
            if sc.tempo_wobble:
                qs = float(np.clip(qs * np.exp(rng.normal(0, sc.tempo_wobble)),
                                   sc.quarter_sec * 0.6, sc.quarter_sec * 1.6))
            for p in e.new:
                if rng.random() < sc.missed_notes:
                    continue
                if rng.random() < sc.wrong_notes:
                    p += int(rng.choice([-2, -1, 1, 2]))
                nxt = ev[k + 1].onset - e.onset if k + 1 < len(ev) else 2.0
                notes.append((clock + rng.normal(0, 0.008), p,
                              max(nxt, 0.5) * qs * 1.5, rng.uniform(0.35, 1.0)))
            played.times.append(clock)
            played.events.append(k)
            gap = (ev[k + 1].onset - e.onset) if k + 1 <= seg.end else 1.0
            clock += max(gap, 0.0) * qs
            if rng.random() < sc.hesitations:
                clock += rng.uniform(0.5, 1.5)
        clock += seg.pause_after
    total = int((clock + 3) * SR)
    audio = np.zeros(total)
    for t0, p, length, vel in notes:
        s = _tone(p, length, vel, rng)
        i = int(max(t0, 0) * SR)
        audio[i:i + len(s)] += s[:max(0, total - i)]
    # A plain room: a short reverb tail and some background hiss.
    tail = rng.normal(0, 1, int(0.35 * SR)) * np.exp(-np.arange(int(0.35 * SR)) / (0.08 * SR))
    audio = audio + 0.15 * np.convolve(audio, tail / np.abs(tail).sum(), mode="full")[:total]
    audio /= np.abs(audio).max() + 1e-9
    audio = 0.3 * 10 ** (sc.piano_gain_db / 20) * audio + rng.normal(0, 10 ** (-50 / 20), total)
    played.audio = audio.astype(np.float32)
    return played


@dataclass
class Result:
    name: str
    tracking: float            # share of note-times the follower was within 3 events
    turns_ok: int
    turns_needed: int
    late_turns: int            # page arrived after the player had started it
    wrong_turns: int           # a turn nobody needed
    mean_turn_early_s: float   # how long before the next page's first note it turned
    log: list = field(default_factory=list)


def run(piece: Piece, sc: Scenario, cfg: FollowerConfig | None = None,
        policy: TurnPolicy | None = None, verbose: bool = False) -> Result:
    played = perform(piece, sc)
    disp = piece.display_page()
    first_event_of_page = {p: min(k for k, e in enumerate(piece.events) if e.page == p)
                           for p in range(piece.n_pages)
                           if any(e.page == p for e in piece.events)}
    start_ev = played.events[0]
    fol = Follower(piece, cfg, start_event=start_ev)
    turner = PageTurner(piece.n_pages, policy, start_page=piece.events[start_ev].page)
    fx = FeatureExtractor()
    times = np.array(played.times)
    truth_events = np.array(played.events)

    hits = checks = 0
    jumps = [played.times[i] for i in range(1, len(played.events))
             if played.events[i] != played.events[i - 1] + 1]
    block = 1024
    for i in range(0, len(played.audio), block):
        for f in fx.push(played.audio[i:i + block]):
            fol.update(f, turner.page)
            turner.update(f.t, fol.page_probabilities(disp, piece.n_pages), f.is_onset)
            if f.is_onset:
                # Analysis window is centred ~half a window behind "now".
                j = np.searchsorted(times, f.t - 0.03, side="right") - 1
                settling = any(0 <= f.t - jt < 2.0 for jt in jumps)
                if j >= 0 and not settling and f.t - times[j] < 3.0:
                    checks += 1
                    hits += abs(fol.position - truth_events[j]) <= 3
            if verbose and f.is_onset:
                pass

    # Grade the page turns: each time the player reaches a new page's first note,
    # that page should already be on screen.
    needed = ok = late = 0
    early = []
    shown = [(0.0, piece.events[start_ev].page)] + [(t, to) for t, _, to in turner.log]
    def shown_at(t):
        return [pg for (tt, pg) in shown if tt <= t][-1]
    for idx in range(1, len(truth_events)):
        prev, cur = truth_events[idx - 1], truth_events[idx]
        pp, cp = piece.events[prev].page, piece.events[cur].page
        if cp == pp + 1 and cur == first_event_of_page.get(cp):
            needed += 1
            t_need = times[idx]
            if shown_at(t_need + 0.25) == cp:   # a quarter second of grace
                ok += 1
                turned = [tt for (tt, pg) in shown if pg == cp and tt <= t_need + 0.25]
                early.append(t_need - turned[-1])
            else:
                late += 1
    # Unneeded turns: changes to a page the player wasn't near.
    wrong = 0
    for t, frm, to in turner.log:
        j = np.searchsorted(times, t, side="right") - 1
        true_disp = disp[truth_events[max(j, 0)]]
        if to != true_disp and to != true_disp + 1:
            wrong += 1
    return Result(sc.name, hits / max(checks, 1), ok, needed, late, wrong,
                  float(np.mean(early)) if early else float("nan"), turner.log)


def standard_scenarios(piece: Piece) -> list[Scenario]:
    n = len(piece.events)
    firsts = [min(k for k, e in enumerate(piece.events) if e.page == p)
              for p in range(piece.n_pages) if any(e.page == p for e in piece.events)]
    p2 = firsts[1] if len(firsts) > 1 else n // 3
    return [
        Scenario("clean, slow and steady", [Segment(0, n - 1)], quarter_sec=0.75),
        Scenario("uneven tempo + hesitations", [Segment(0, n - 1)], quarter_sec=0.7,
                 tempo_wobble=0.08, hesitations=0.03, seed=1),
        Scenario("practice: stop, redo bars, wrong notes",
                 [Segment(0, p2 - 25, 3.0), Segment(p2 - 45, p2 + 40, 2.0),
                  Segment(p2 + 20, n - 1)],
                 quarter_sec=0.8, tempo_wobble=0.06, wrong_notes=0.06, missed_notes=0.05,
                 hesitations=0.02, seed=2),
        Scenario("start partway through", [Segment(max(p2 - 30, 0), n - 1)],
                 quarter_sec=0.65, tempo_wobble=0.05, seed=3),
        Scenario("soft, after 8 s of silence", [Segment(0, n - 1)], quarter_sec=0.75,
                 tempo_wobble=0.05, lead_silence=8.0, piano_gain_db=-20, seed=5),
        Scenario("full tempo and messy", [Segment(0, n - 1)], quarter_sec=0.5,
                 tempo_wobble=0.1, wrong_notes=0.1, missed_notes=0.08, seed=4),
    ]
