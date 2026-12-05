#!/bin/bash
# Turn the voice page turner on or off. Used by ~/Desktop/Page Turner.app; also
# works as a Raycast script command or from a terminal.
# Usage: toggle.sh [on|off]   (no argument = flip)

# @raycast.schemaVersion 1
# @raycast.title Toggle Page Turner
# @raycast.mode silent
# @raycast.icon 🎹
# @raycast.packageName Piano
# @raycast.description Say "turn" / "back" to press → / ← in your music app

DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$DIR/run"
PIDFILE="$RUN/turner.pid"
mkdir -p "$RUN"

running() {
  [ -f "$PIDFILE" ] || return 1
  local pid; pid="$(cat "$PIDFILE")"
  kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o command= | grep -q voice_turner.py
}

case "${1:-flip}" in
  on)  want=on ;;
  off) want=off ;;
  *)   running && want=off || want=on ;;
esac

if [ "$want" = on ]; then
  if running; then echo "Page Turner is already on"; exit 0; fi
  cd "$DIR" || exit 1
  echo "---- $(date '+%Y-%m-%d %H:%M:%S') on" >> "$RUN/turner.log"
  nohup "$DIR/.venv/bin/python" "$DIR/voice_turner.py" --overlay >> "$RUN/turner.log" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  /usr/bin/afplay /System/Library/Sounds/Pop.aiff &
  echo "Page Turner on: say “turn” or “back”"
else
  if running; then kill "$(cat "$PIDFILE")"; fi
  rm -f "$PIDFILE"
  echo "---- $(date '+%Y-%m-%d %H:%M:%S') off" >> "$RUN/turner.log"
  /usr/bin/afplay /System/Library/Sounds/Bottle.aiff &
  echo "Page Turner off"
fi
