#!/bin/bash
# Download the free example score used by pieces.example.json from the Mutopia Project
# (Chopin, Nocturne in E minor, Op. 72 No. 1; typeset by Benjamin Esham, CC BY-SA 4.0).
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)/scores/mutopia"
B=https://www.mutopiaproject.org/ftp/ChopinFF/O72/nocturne_in_e_minor
mkdir -p "$DIR"
for f in nocturne_in_e_minor.mid nocturne_in_e_minor-let.pdf; do
  curl -fsSL -o "$DIR/$f" "$B/$f" && echo "got $f"
done
