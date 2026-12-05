"""Run the page turner: listen, follow, and show the score in a browser window.

The viewer is a local web page (http://127.0.0.1:8770) so it always knows which
page is showing, and arrow keys or a pedal on it turn pages by hand.
"""
from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .features import SR, FeatureExtractor
from .follower import Follower
from .pageturn import PageTurner
from .score import ROOT, Piece

VIEWER = Path(__file__).with_name("viewer.html")


def render_pages(pdf: Path, out_dir: Path, dpi: int = 130) -> list[Path]:
    """Render each PDF page to a PNG once; later runs reuse them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = out_dir / ".source"
    key = f"{pdf} {pdf.stat().st_mtime} {dpi}"
    if not (stamp.exists() and stamp.read_text() == key):
        for old in out_dir.glob("p-*.png"):
            old.unlink()
        subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(pdf), str(out_dir / "p")],
                       check=True, stderr=subprocess.DEVNULL)
        stamp.write_text(key)
    return sorted(out_dir.glob("p-*.png"))


class Session:
    def __init__(self, piece: Piece, pdf: Path, start_page: int = 0):
        self.piece = piece
        self.images = render_pages(pdf, ROOT / "output" / "pages" / piece.name)
        self.disp = piece.display_page()
        first = min((k for k, e in enumerate(piece.events) if e.page >= start_page), default=0)
        self.follower = Follower(piece, start_event=first)
        self.turner = PageTurner(piece.n_pages, start_page=start_page)
        self.fx = FeatureExtractor()
        self.lock = threading.Lock()
        self.level_db = -100.0
        self.last_note_t = -10.0
        self.now = 0.0
        self.listening = False
        self.last_turn_auto = False
        self.audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self.cal_until: float | None = None
        self.cal_levels: list[float] = []
        self.cal_spectra: list[np.ndarray] = []
        self.room_db: float | None = None

    # ---- audio side -------------------------------------------------------
    def process(self, block: np.ndarray) -> None:
        for f in self.fx.push(block):
            with self.lock:
                self.now = f.t
                self.level_db = f.level
                if self.cal_until is not None:
                    if self.cal_until < 0:                 # just pressed: start the clock now
                        self.cal_until = f.t + (-self.cal_until)
                    self.cal_levels.append(f.level)
                    self.cal_spectra.append(self.fx.last_S.copy())
                    if f.t >= self.cal_until:
                        self.room_db = self.fx.calibrate(self.cal_levels, self.cal_spectra)
                        self.cal_until = None
                        self.turner.manual(self.turner.page)
                        self.follower.reset_to_page(self.turner.page)
                        print(f"[{f.t:6.1f}s] room calibrated: background {self.room_db:.0f} dB;"
                              f" notes must be {self.fx.gate_db:.0f} dB louder", flush=True)
                    continue
                self.follower.update(f, self.turner.page)
                probs = self.follower.page_probabilities(self.disp, self.piece.n_pages)
                frm = self.turner.page
                if self.turner.update(f.t, probs, f.is_onset) is not None:
                    self.last_turn_auto = True
                    print(f"[{f.t:6.1f}s] turned page {frm + 1} -> {self.turner.page + 1}"
                          f"  (sure: {probs[self.turner.page]:.0%})", flush=True)
                if f.is_onset:
                    self.last_note_t = f.t

    def run_audio(self) -> None:
        while True:
            block = self.audio_q.get()
            if block is None:
                return
            self.process(block)

    # ---- viewer side ------------------------------------------------------
    def goto(self, page: int) -> None:
        with self.lock:
            page = max(0, min(len(self.images) - 1, page))
            if page != self.turner.page:
                print(f"[{self.now:6.1f}s] you turned page {self.turner.page + 1} -> {page + 1}", flush=True)
            self.turner.manual(page)
            self.follower.reset_to_page(page)
            self.last_turn_auto = False

    def start_calibration(self, seconds: float = 10.0) -> None:
        with self.lock:
            self.cal_levels, self.cal_spectra = [], []
            self.cal_until = -seconds
        print(f"[{self.now:6.1f}s] calibrating: stay quiet for {seconds:.0f} s", flush=True)

    def state(self) -> dict:
        with self.lock:
            b = self.follower.belief
            pos = int(np.argmax(b))
            near = b[max(0, pos - 4):pos + 5].sum()
            ev = self.piece.events[pos]
            return {
                "title": self.piece.name.replace("_", " ").title(),
                "page": self.turner.page,
                "pdf_pages": len(self.images),
                "auto": self.last_turn_auto,
                "level_db": self.level_db,
                "confidence": float(near),
                "recent_note": self.now - self.last_note_t < 0.25,
                "listening": self.listening,
                "calibrating": (max(0.0, self.cal_until - self.now) if self.cal_until and self.cal_until > 0
                                else (10.0 if self.cal_until else 0.0)),
                "room_db": self.room_db,
                "where": f"following: page {ev.page + 1}, "
                         f"{100 * pos / max(1, len(self.piece.events) - 1):.0f}% through",
            }


def make_handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._send(VIEWER.read_bytes(), "text/html; charset=utf-8")
            elif path == "/state":
                self._send(json.dumps(session.state()).encode(), "application/json")
            elif path.startswith("/page/") and path.endswith(".png"):
                try:
                    n = int(path[len("/page/"):-4])
                    self._send(session.images[n].read_bytes(), "image/png")
                except (ValueError, IndexError):
                    self._send(b"no such page", "text/plain", 404)
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/calibrate":
                session.start_calibration(10.0)
                self._send(b"ok", "text/plain")
            elif u.path == "/goto":
                session.goto(int(parse_qs(u.query).get("page", ["0"])[0]))
                self._send(b"ok", "text/plain")
            else:
                self._send(b"not found", "text/plain", 404)
    return Handler


def serve(session: Session, port: int) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(session))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def listen_mic(session: Session, device=None) -> None:
    import sounddevice as sd

    def callback(indata, frames, t, status):
        session.audio_q.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=SR, channels=1, blocksize=1024, dtype="float32",
                        device=device, callback=callback):
        session.listening = True
        threading.Thread(target=session.run_audio, daemon=True).start()
        while True:
            time.sleep(0.5)


def listen_file(session: Session, wav: Path, speed: float = 1.0) -> None:
    """Feed a recording through as if it were the mic (for testing)."""
    import wave
    with wave.open(str(wav)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16) / 32768.0
    session.listening = True
    block = 1024
    for i in range(0, len(audio), block):
        session.process(audio[i:i + block].astype(np.float32))
        time.sleep(block / SR / speed)
    session.listening = False
