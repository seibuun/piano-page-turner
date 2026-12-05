#!/usr/bin/env python3
"""Grade the follower on synthesized practice sessions.

Usage: .venv/bin/python scripts/simulate.py [piece ...]   (default: every piece)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pageturner.score import config_path, load_piece  # noqa: E402
from pageturner.simulate import run, standard_scenarios  # noqa: E402
import json  # noqa: E402

names = sys.argv[1:] or list(json.loads(config_path().read_text())["pieces"])
for name in names:
    piece = load_piece(name)
    print(f"\n== {name}  ({len(piece.events)} events, {piece.n_pages} pages)")
    for sc in standard_scenarios(piece):
        t = time.time()
        r = run(piece, sc)
        print(f"  {r.name:42s} on track {r.tracking:6.1%}   turns {r.turns_ok}/{r.turns_needed}"
              f"   late {r.late_turns}   wrong {r.wrong_turns}"
              f"   turned {r.mean_turn_early_s:4.1f}s early   ({time.time() - t:.0f}s)")
