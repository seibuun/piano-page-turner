"""A piece as the follower sees it: a list of events (moments where new notes start),
each with the pitches it should sound like, and the printed page it sits on."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .scoreio import Note, mxl_page_count, read_mxl, read_notes

ROOT = Path(__file__).resolve().parent.parent

# Overtones of a piano string, as (semitones above the note, relative strength).
PARTIALS = [(0, 1.0), (12, 0.55), (19, 0.4), (24, 0.3), (28, 0.2), (31, 0.15), (34, 0.1), (36, 0.1)]


@dataclass
class Event:
    onset: float                     # quarter notes
    new: list[int]                   # pitches that start here
    sounding: list[int]              # pitches still held from earlier events
    page: int = 0


@dataclass
class Piece:
    name: str
    pdf: str
    events: list[Event]
    n_pages: int
    turn_at: list[int] = field(default_factory=list)   # event index that triggers page p -> p+1

    def display_page(self) -> np.ndarray:
        """For each event, the page that should be on screen while it is played."""
        disp = np.array([e.page for e in self.events])
        for p, idx in enumerate(self.turn_at):
            on_p = disp == p
            disp[on_p & (np.arange(len(disp)) >= idx)] = p + 1
        return disp


def build_events(notes: list[Note]) -> list[Event]:
    events: list[Event] = []
    held: list[Note] = []
    i = 0
    while i < len(notes):
        t = notes[i].onset
        group = []
        while i < len(notes) and abs(notes[i].onset - t) < 0.02:
            group.append(notes[i]); i += 1
        held = [n for n in held if n.onset + n.dur > t + 0.01]
        events.append(Event(t, sorted({n.pitch for n in group}),
                            sorted({n.pitch for n in held} - {n.pitch for n in group}),
                            page=group[0].page))
        held += group
    return events


def _pc_set(pitches: list[int]) -> np.ndarray:
    v = np.zeros(12)
    for p in pitches:
        v[p % 12] = 1
    return v


def map_pages(events: list[Event], omr_events: list[Event]) -> None:
    """Give reference events the page numbers of the matching notes in the
    converted PDF, by aligning the two note sequences (dynamic time warping)."""
    a = np.array([_pc_set(e.new) for e in events])
    b = np.array([_pc_set(e.new) for e in omr_events])
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    cost = 1 - inter / np.maximum(union, 1)
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        row, prev = D[i], D[i - 1]
        c = cost[i - 1]
        diag_up = np.minimum(prev[:-1], prev[1:]) + c          # from (i-1,j-1) or (i-1,j)
        for j in range(1, m + 1):
            row[j] = min(diag_up[j - 1], row[j - 1] + c[j - 1])
    # Backtrack.
    i, j, page_of = n, m, [0] * n
    while i > 0 and j > 0:
        page_of[i - 1] = omr_events[j - 1].page
        steps = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
        k = int(np.argmin(steps))
        if k == 0:
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    running = 0
    for e, p in zip(events, page_of):       # printed order never goes back a page
        running = max(running, p)
        e.page = running


def plan_turns(events: list[Event], n_pages: int, lead_quarters: float) -> list[int]:
    """Turn each page this many quarter notes before its last note."""
    turns = []
    for p in range(n_pages - 1):
        idx = [k for k, e in enumerate(events) if e.page == p]
        if not idx:
            turns.append(turns[-1] if turns else 0)
            continue
        last_onset = events[idx[-1]].onset
        turns.append(next(k for k in idx if events[k].onset >= last_onset - lead_quarters))
    return turns


def config_path() -> Path:
    """Your own pieces.json if you made one, otherwise the example."""
    own = ROOT / "pieces.json"
    return own if own.exists() else ROOT / "pieces.example.json"


def load_piece(name: str, config: Path | None = None) -> Piece:
    cfg = json.loads((config or config_path()).read_text())
    entry = cfg["pieces"][name]
    notes_path = str(ROOT / entry["notes"])
    omr_path = str(ROOT / entry["omr"])
    events = build_events(read_notes(notes_path))
    if "page_starts" in entry:
        # Printed bar numbers that open each page; exact when the meter never changes.
        mq, pickup = entry["measure_quarters"], entry.get("pickup_quarters", 0.0)
        starts = [pickup + (m - 1) * mq if m > 1 else 0.0 for m in entry["page_starts"]]
        n_pages = len(starts)
        for e in events:
            e.page = max(p for p, s in enumerate(starts) if e.onset >= s - 0.01)
    else:
        n_pages = entry.get("pages") or mxl_page_count(omr_path)
        if notes_path != omr_path:
            map_pages(events, build_events(read_mxl(omr_path)))
    piece = Piece(name, entry["pdf"], events, n_pages)
    piece.turn_at = plan_turns(events, n_pages, entry.get("turn_lead_quarters",
                                                          cfg.get("turn_lead_quarters", 3.0)))
    return piece


def templates(piece: Piece, sustain_weight: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """(onset templates, sound templates): 12-bin chroma per event, unit length.
    The onset template is the newly struck notes; the sound template adds what is
    still ringing."""
    def chroma(pitches: list[int], w: float, out: np.ndarray) -> None:
        for p in pitches:
            for semis, strength in PARTIALS:
                out[(p + semis) % 12] += w * strength

    n = len(piece.events)
    onset_t, sound_t = np.zeros((n, 12)), np.zeros((n, 12))
    for k, e in enumerate(piece.events):
        chroma(e.new, 1.0, onset_t[k])
        chroma(e.new, 1.0, sound_t[k])
        chroma(e.sounding, sustain_weight, sound_t[k])
    onset_t /= np.maximum(np.linalg.norm(onset_t, axis=1, keepdims=True), 1e-9)
    sound_t /= np.maximum(np.linalg.norm(sound_t, axis=1, keepdims=True), 1e-9)
    return onset_t, sound_t
