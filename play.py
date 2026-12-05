#!/usr/bin/env python3
"""Listen to the piano and turn the pages.

  .venv/bin/python play.py fur_elise                # listen with the default mic
  .venv/bin/python play.py nocturne --page 2        # start on page 2
  .venv/bin/python play.py --list                   # pieces in pieces.json
  .venv/bin/python play.py fur_elise --file x.wav   # test with a recording (22.05 kHz mono)

Opens the score at http://127.0.0.1:8770. Arrow keys, space, Page Up/Down or a
page-turn pedal on that window turn pages by hand; the follower picks up from there.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pageturner.live import Session, listen_file, listen_mic, serve  # noqa: E402
from pageturner.score import config_path, load_piece  # noqa: E402


def main() -> None:
    cfg = json.loads(config_path().read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("piece", nargs="?", help="name from pieces.json")
    ap.add_argument("--page", type=int, default=1, help="page to start on (1-based)")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--device", help="microphone name or number (see --devices)")
    ap.add_argument("--devices", action="store_true", help="list microphones")
    ap.add_argument("--file", type=Path, help="play a WAV file instead of the mic")
    ap.add_argument("--speed", type=float, default=1.0, help="speed for --file")
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list or not a.piece:
        print("Pieces:", ", ".join(cfg["pieces"]))
        return
    if a.devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    piece = load_piece(a.piece)
    pdf_dir = Path(cfg["pdf_dir"]).expanduser()
    pdf = (pdf_dir if pdf_dir.is_absolute() else ROOT / pdf_dir) / cfg["pieces"][a.piece]["pdf"]
    session = Session(piece, pdf, start_page=a.page - 1)
    serve(session, a.port)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"{piece.name}: {len(piece.events)} notes/chords, {piece.n_pages} pages. Viewer: {url}")
    if not a.no_open:
        subprocess.run(["open", url])
    try:
        if a.file:
            listen_file(session, a.file, a.speed)
            print("Recording finished. Ctrl-C to quit.")
            while True:
                __import__("time").sleep(1)
        else:
            device = int(a.device) if a.device and a.device.isdigit() else a.device
            print("Listening. Ctrl-C to stop.")
            listen_mic(session, device)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
