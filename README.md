<p align="center"><img src="assets/logo.png" width="160" alt="Page Turner logo: a smiling sheet of music on piano keys"></p>

# Page Turner

Hands-free page turns for piano practice on a Mac. Say **"turn"** and it presses →,
say **"back"** and it presses ←, in whatever app shows your music (Preview, a
browser, forScore on the Mac, anything). It runs offline, listens only for
those words, and learns your voice so a "turn" lands as you finish saying it,
even over loud playing.

- **Free and offline:** speech recognition by [Vosk](https://alphacephei.com/vosk/)
  on your Mac; nothing is uploaded.
- **Hard to fool:** a command counts only when the recognizer is sure, or when
  it matches recordings of your own voice. In tests over 7.5 minutes of piano
  it never turned a page by itself.
- **One-click toggle:** a desktop app turns it on and off, with a small
  see-through badge in the corner while it listens.

## Set up

Needs macOS and Python 3.10+.

```bash
git clone https://github.com/seibuun/piano-page-turner.git
cd piano-page-turner
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/get_model.sh          # offline speech model, ~40 MB
```

## Use

```bash
.venv/bin/python voice_turner.py --overlay
```

Open your music, set Preview to **View → Single Page** (in the scrolling view
the arrow keys don't flip pages), keep it in front, and play. Ctrl-C stops.

The first time, macOS asks for the microphone, and for Accessibility the first
time it presses a key (System Settings → Privacy & Security → Accessibility).

### Teach it your voice (recommended, ~2 minutes)

```bash
.venv/bin/python enroll_voice.py
```

You say "turn" 8 times without playing and 8 times while playing, then play
for 20 seconds without speaking. After that, "turn" acts as soon as you finish
the word when it matches your recordings (in testing ~0.1 s after the word
instead of ~0.8 s), and falls back to the careful check otherwise. "back" always
uses the careful check. Recordings stay in `voice/`, which is git-ignored.

### Desktop toggle

```bash
scripts/make_app.sh
```

Puts **Page Turner.app** on your Desktop. Click it to start listening (a pop
sound and a badge in the top-right corner) and click again to stop. Nothing
runs at login or in the background when it's off. `scripts/toggle.sh` also
works as a [Raycast](https://raycast.com) script command. Logs go to
`run/turner.log`.

## Experimental: automatic following

`play.py` listens to the music itself and turns pages without being told,
following the score from MIDI or MusicXML. It handles slow or uneven tempo,
stops, repeated bars and wrong notes in synthesized practice sessions (117 of
120 turns on time), but it misfired on a real acoustic piano through a laptop
mic, so treat it as a starting point. It shows the score in its own browser
viewer at http://127.0.0.1:8770.

```bash
scripts/fetch_scores.sh                       # free example score from the Mutopia Project
.venv/bin/python play.py nocturne
```

- Put your own pieces in `pieces.json` (same format as `pieces.example.json`).
- Notes come from MIDI/MusicXML. To convert a PDF, use
  [Audiveris](https://github.com/Audiveris/audiveris) and check the result with
  `scripts/check_omr.py summary file.mxl`.
- `scripts/simulate.py` and `scripts/tune.py` grade the follower on
  synthesized practice sessions.

## How the voice turner works

1. Vosk listens with a grammar of just "turn", "next", "back" and "unknown", so
   piano sound mostly decodes as "unknown".
2. **Careful path:** a command fires when Vosk finalizes it with ≥ 90%
   confidence, about a second after the word.
3. **Fast path** (after `enroll_voice.py`): when Vosk's first guess says "turn",
   the last 1.2 s of audio is compared with your recordings (MFCCs and dynamic
   time warping, `pageturner/voicematch.py`). A close match fires right away. The
   match threshold is learned from your recordings and from your playing with
   no speech.

## Layout

| Path | What |
|---|---|
| `voice_turner.py` | the voice turner |
| `enroll_voice.py` | record your voice |
| `pageturner/voicematch.py`, `overlay.py` | voice matching, corner badge |
| `scripts/toggle.sh`, `make_app.sh` | on/off toggle and desktop app |
| `play.py`, `pageturner/` (rest) | experimental automatic following |
| `assets/` | logo (`logo.svg`), icon, `make_icon.py` |

## License

MIT. Vosk is Apache 2.0; its model is downloaded separately. Example scores come
from the [Mutopia Project](https://www.mutopiaproject.org) under their own
licenses and aren't stored in this repo.
