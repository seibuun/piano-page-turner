#!/usr/bin/env python3
"""Try follower settings on cached practice simulations and rank them.

Usage: .venv/bin/python scripts/tune.py piece [piece ...]
"""
import itertools
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pageturner.features import FeatureExtractor  # noqa: E402
from pageturner.follower import Follower, FollowerConfig  # noqa: E402
from pageturner.pageturn import PageTurner  # noqa: E402
from pageturner.score import load_piece  # noqa: E402
from pageturner.simulate import perform, standard_scenarios  # noqa: E402


def cached(piece):
    out = []
    for sc in standard_scenarios(piece):
        pl = perform(piece, sc)
        fx = FeatureExtractor()
        frames = [f for i in range(0, len(pl.audio), 1024) for f in fx.push(pl.audio[i:i + 1024])]
        jumps = [pl.times[i] for i in range(1, len(pl.events)) if pl.events[i] != pl.events[i - 1] + 1]
        out.append((sc, pl, frames, jumps))
    return out


def score(piece, data, cfg):
    res = []
    disp = piece.display_page()
    for sc, pl, frames, jumps in data:
        fol = Follower(piece, cfg, start_event=pl.events[0])
        turner = PageTurner(piece.n_pages, start_page=piece.events[pl.events[0]].page)
        times, truth = np.array(pl.times), np.array(pl.events)
        hits = checks = page_hits = 0
        for f in frames:
            fol.update(f, turner.page)
            turner.update(f.t, fol.page_probabilities(disp, piece.n_pages), f.is_onset)
            if f.is_onset:
                j = np.searchsorted(times, f.t - 0.1, side="right") - 1
                if j >= 0 and not any(0 <= f.t - jt < 2.0 for jt in jumps) and f.t - times[j] < 3:
                    checks += 1
                    hits += abs(fol.position - truth[j]) <= 3
                    page_hits += np.argmax(fol.page_probabilities(disp, piece.n_pages)) == disp[truth[j]]
        res.append((hits / max(checks, 1), page_hits / max(checks, 1)))
    return res


if __name__ == "__main__":
    pieces = [load_piece(n) for n in sys.argv[1:]]
    data = [cached(p) for p in pieces]
    grid = {
        "off_page": [1.0, 0.95, 0.9, 0.8],
        "off_page_jump": [1.0, 0.1],
        "jump": [0.003, 0.01],
    }
    rows = []
    for vals in itertools.product(*grid.values()):
        cfg = replace(FollowerConfig(), **dict(zip(grid, vals)))
        per = [score(p, d, cfg) for p, d in zip(pieces, data)]
        flat = [r for piece_res in per for r in piece_res]
        rows.append((np.mean([r[0] for r in flat]), np.mean([r[1] for r in flat]),
                     min(r[1] for r in flat), dict(zip(grid, vals)), per))
    rows.sort(key=lambda r: -(r[1] + r[2]))
    for track, page, worst, params, per in rows[:8]:
        print(f"track {track:5.1%}  right page {page:5.1%}  worst page {worst:5.1%}  {params}")
        for p, res in zip(pieces, per):
            print("     ", p.name, " ".join(f"{t:4.0%}/{pg:4.0%}" for t, pg in res))
