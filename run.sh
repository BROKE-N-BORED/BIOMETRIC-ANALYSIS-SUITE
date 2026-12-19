#!/bin/bash
# Launch the Biometric Analysis Suite (no terminal needed — double-click
# the desktop icon; this script is what the icon runs).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -x "$DIR/.venv/bin/python" ]; then
  exec "$DIR/.venv/bin/python" "$DIR/main.py"
else
  # A missing venv means the install did not finish — say so plainly
  # instead of silently running under a system python that may lack the
  # app's dependencies and fail in confusing ways.
  MSG="Biometric Analysis Suite is not installed yet. Double-click 'Install Biometric Analysis Suite' first."
  if command -v zenity >/dev/null 2>&1; then zenity --error --text="$MSG" || true; fi
  echo "$MSG" >&2
  exit 1
fi
