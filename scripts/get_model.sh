#!/bin/bash
# Download the small offline English speech model used by voice_turner.py (~40 MB).
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)/tools"
NAME=vosk-model-small-en-us-0.15
mkdir -p "$DIR/downloads"
[ -d "$DIR/$NAME" ] && { echo "Model already in $DIR/$NAME"; exit 0; }
curl -fL -o "$DIR/downloads/$NAME.zip" "https://alphacephei.com/vosk/models/$NAME.zip"
unzip -q "$DIR/downloads/$NAME.zip" -d "$DIR"
echo "Model ready: $DIR/$NAME"
