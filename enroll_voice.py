#!/usr/bin/env python3
"""Teach the voice turner your voice, so "turn" acts the moment you finish saying it.

  .venv/bin/python enroll_voice.py

Three short steps, about 2 minutes:
  1. Say "turn" 8 times when prompted, not playing.
  2. Play the piano and say "turn" 8 times when prompted, over your playing.
  3. Play for 20 seconds without speaking.

Your recordings stay in voice/ (never uploaded or committed). Run again any time
to redo them.
"""
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pageturner.voicematch import SR, train  # noqa: E402

VOICE = ROOT / "voice"
MODEL = ROOT / "tools" / "vosk-model-small-en-us-0.15"
TAKES = 8
WINDOW = 2.0          # seconds recorded per prompt


def save_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def find_word(audio: np.ndarray, word: str, model) -> np.ndarray | None:
    """Cut the spoken word out of a take, using the recognizer's word timing."""
    from vosk import KaldiRecognizer
    rec = KaldiRecognizer(model, SR, json.dumps([word, "[unk]"]))
    rec.SetWords(True)
    pad = np.zeros(int(0.3 * SR))
    pcm = (np.clip(np.concatenate([pad, audio, pad]), -1, 1) * 32767).astype(np.int16).tobytes()
    rec.AcceptWaveform(pcm)
    res = json.loads(rec.FinalResult())
    hits = [w for w in res.get("result", []) if w["word"] == word]
    if not hits:
        return None
    w = max(hits, key=lambda h: h["conf"])
    s = max(0, int((w["start"] - 0.3 - 0.05) * SR))
    e = min(len(audio), int((w["end"] - 0.3 + 0.08) * SR))
    return audio[s:e] if e - s > int(0.15 * SR) else None


def takes(sd, model, label: str) -> list[np.ndarray]:
    out = []
    n = 0
    while len(out) < TAKES:
        n += 1
        print(f"   ({len(out) + 1}/{TAKES}) get ready…", end="", flush=True)
        time.sleep(0.8)
        print('  ● say "turn" now', end="", flush=True)
        audio = sd.rec(int(WINDOW * SR), samplerate=SR, channels=1, dtype="float32")
        sd.wait()
        audio = audio[:, 0].astype(np.float64)
        word = find_word(audio, "turn", model)
        if word is None:
            print("  — didn't catch it, once more", flush=True)
            if n > TAKES * 3:
                sys.exit("Too many missed takes. Check the microphone (System Settings > Sound > Input).")
            continue
        save_wav(VOICE / "recordings" / f"turn_{label}_{len(out) + 1}.wav", word)
        out.append(word)
        print(f"  ✓ ({len(word) / SR:.2f}s)", flush=True)
    return out


def main() -> None:
    import sounddevice as sd
    from vosk import Model, SetLogLevel
    SetLogLevel(-1)
    model = Model(str(MODEL))
    (VOICE / "recordings").mkdir(parents=True, exist_ok=True)

    print(__doc__.split("Three")[0].strip(), "\n")
    input("Step 1 of 3: not playing. Say \"turn\" at each ● in your normal voice. Press Enter to start.")
    quiet = takes(sd, model, "quiet")

    input("\nStep 2 of 3: start playing something, and keep playing. Say \"turn\" at each ●, "
          "the way you would mid-piece. Press Enter, then start playing.")
    time.sleep(2.0)
    playing = takes(sd, model, "playing")

    input("\nStep 3 of 3: play for 20 seconds WITHOUT speaking. Press Enter, then start playing.")
    time.sleep(1.0)
    print("   recording piano… ", end="", flush=True)
    bg = sd.rec(int(20 * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    bg = bg[:, 0].astype(np.float64)
    save_wav(VOICE / "recordings" / "background.wav", bg)
    print("done")

    profile, report = train({"turn": quiet + playing}, [bg])
    profile.save(VOICE / "profile.npz")
    r = report["turn"]
    print("\nSaved your voice profile.")
    if r["separated"]:
        print("Your \"turn\" is clearly different from your piano: fast turns will kick in reliably.")
    else:
        print("Some piano moments sound close to your \"turn\", so the fast path will be cautious\n"
              "and fall back to the slower check more often. Saying it a bit louder can help;\n"
              "you can rerun this any time.")
    print("\nStart the turner with:  .venv/bin/python voice_turner.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped; profile not saved.")
