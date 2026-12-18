#!/bin/bash
# Launch the Biometric Analysis Suite (no terminal needed — double-click
# the desktop icon; this script is what the icon runs).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$DIR/.venv/bin/python" ]; then
  exec "$DIR/.venv/bin/python" "$DIR/main.py"
else
  exec python3 "$DIR/main.py"
fi
