#!/usr/bin/env python3
"""Say "turn" (or "next") to press the right arrow key, "back" to press the left
arrow key, in whatever app is in front: Preview, a browser, anything.

  .venv/bin/python voice_turner.py              # default microphone
  .venv/bin/python voice_turner.py --devices    # list microphones
  .venv/bin/python voice_turner.py --dry-run    # print commands, press nothing

Speech is recognized offline by Vosk, listening only for these few words, and a
command counts only once Vosk is confident (about a second after the word). If
you've recorded your voice with enroll_voice.py, "turn" acts as soon as you
finish saying it whenever it matches your recordings. The first key press makes macOS ask to allow this app to
control the computer: Settings > Privacy & Security > Accessibility.
"""
import argparse
import json
import queue
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
PROFILE = ROOT / "voice" / "profile.npz"
MODEL = ROOT / "tools" / "vosk-model-small-en-us-0.15"
SR = 16000

COMMANDS = {"turn": "right", "next": "right", "back": "left"}
KEY_CODES = {"right": 124, "left": 123}


def press(key: str, ui=None) -> bool:
    r = subprocess.run(
        ["osascript", "-e", f'tell application "System Events" to key code {KEY_CODES[key]}'],
        capture_output=True, text=True)
    if r.returncode != 0:
        print("  ! couldn't press the key. Allow this app under System Settings > Privacy & "
              "Security > Accessibility, then try again.", file=sys.stderr, flush=True)
        if ui:
            ui.show_message("Allow Page Turner in Accessibility", 8)
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="microphone name or number (see --devices)")
    ap.add_argument("--devices", action="store_true", help="list microphones")
    ap.add_argument("--confidence", type=float, default=0.9,
                    help="how sure the recognizer must be, 0-1 (default 0.9; lower hears more, misfires more)")
    ap.add_argument("--dry-run", action="store_true", help="don't press keys, just print")
    ap.add_argument("--overlay", action="store_true", help="show a small badge in the top-right corner")
    a = ap.parse_args()

    import sounddevice as sd
    if a.devices:
        print(sd.query_devices())
        return
    from vosk import KaldiRecognizer, Model, SetLogLevel
    SetLogLevel(-1)
    if not MODEL.exists():
        sys.exit(f"Speech model missing: {MODEL}")

    def listen(ui=None) -> None:
        grammar = json.dumps(list(COMMANDS) + ["[unk]"])
        rec = KaldiRecognizer(Model(str(MODEL)), SR, grammar)
        rec.SetWords(True)

        profile = None
        if PROFILE.exists():
            from pageturner.voicematch import VoiceProfile
            profile = VoiceProfile.load(PROFILE)

        blocks: "queue.Queue[bytes]" = queue.Queue()
        device = int(a.device) if a.device and a.device.isdigit() else a.device
        start = time.time()
        recent = np.zeros(int(1.2 * SR))          # last 1.2 s of audio, for matching your voice
        candidate_since = None                    # when Vosk's first guess said "turn"
        last_fire = -10.0

        def callback(indata, frames, t, status):
            blocks.put(bytes(indata))

        def fire(word: str, key: str, how: str) -> None:
            nonlocal last_fire, candidate_since
            arrow = "→" if key == "right" else "←"
            print(f"[{time.time() - start:6.1f}s] \"{word}\" {how} {arrow}", flush=True)
            if ui:
                ui.show_command(f"{arrow}  {word}")
            if not a.dry_run:
                press(key, ui)
            last_fire = time.time()
            candidate_since = None
            rec.Reset()

        with sd.RawInputStream(samplerate=SR, blocksize=SR // 20, dtype="int16", channels=1,
                               device=device, callback=callback):
            print('Listening. Say "turn" (or "next") for the next page, "back" for the previous one.')
            print("Voice profile loaded: \"turn\" acts as soon as it matches your voice." if profile
                  else "No voice profile yet (run enroll_voice.py for faster turns).")
            print("Keep your music app in front. Ctrl-C to stop.", flush=True)
            while True:
                data = blocks.get()
                chunk = np.frombuffer(data, dtype=np.int16) / 32768.0
                recent = np.concatenate([recent[len(chunk):], chunk])
                if rec.AcceptWaveform(data):
                    candidate_since = None
                    if time.time() - last_fire < 1.0:
                        continue                   # the same utterance we already acted on
                    for w in json.loads(rec.Result()).get("result", []):
                        key = COMMANDS.get(w["word"])
                        if not key:
                            continue
                        if w["conf"] < a.confidence:
                            print(f"[{time.time() - start:6.1f}s] maybe heard \"{w['word']}\" "
                                  f"({w['conf']:.0%} sure), ignored", flush=True)
                            continue
                        fire(w["word"], key, f"({w['conf']:.0%})")
                        break
                    continue
                if profile is None:
                    continue
                # Fast path: Vosk's first guess says "turn" and the sound matches your recordings.
                if candidate_since is None:
                    if "turn" in json.loads(rec.PartialResult()).get("partial", "").split() \
                            and time.time() - last_fire > 1.5:
                        candidate_since = time.time()
                if candidate_since is not None:
                    if time.time() - candidate_since > 1.0:
                        candidate_since = None     # leave it to the careful check
                    else:
                        ok, _ = profile.matches("turn", recent)
                        if ok:
                            fire("turn", "right", "(your voice)")

    if a.overlay:
        from pageturner.overlay import Overlay
        Overlay().run(listen)
    else:
        listen()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
