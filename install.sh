#!/bin/bash
# Biometric Analysis Suite installer — run with bash (the double-click
# Install.desktop does this). Creates a venv, installs dependencies,
# installs the desktop icon + menu entry, then VERIFIES the app imports
# and starts before reporting success.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
PY="$(command -v python3)"
echo "== Biometric Analysis Suite installer =="
echo "Using Python: $PY"

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating virtual environment…"
  "$PY" -m venv .venv
fi
echo "Installing core dependencies (this can take a few minutes)…"
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -r requirements.txt
echo "Installing optional voice pack (transcription) — failure here is OK…"
.venv/bin/pip install -r requirements-optional.txt || \
  echo "Optional voice pack skipped; the app will note transcription is unavailable."

# Desktop icon + menu entry (launcher resolves its own folder safely)
APPS="$HOME/.local/share/applications"
mkdir -p "$APPS" "$HOME/Desktop"
for DEST in "$APPS/biometric-analysis-suite.desktop" "$HOME/Desktop/Biometric Analysis Suite.desktop"; do
  python3 - "$DIR" "$DEST" <<'PYEOF'
import os, sys
app_dir, dest = sys.argv[1], sys.argv[2]
content = f"""[Desktop Entry]
Type=Application
Name=Biometric Analysis Suite
Comment=Local biometric video analysis
Exec=python3 -c "import os,subprocess,sys; d=os.path.dirname(os.path.abspath(sys.argv[1])) if len(sys.argv)>1 and sys.argv[1] else os.getcwd(); subprocess.call(['bash', os.path.join(d, 'run.sh')])" %k
Icon={app_dir}/assets/icon.png
Terminal=false
Categories=AudioVideo;Science;
"""
with open(dest, "w") as f:
    f.write(content)
os.chmod(dest, 0o755)
print("launcher:", dest)
PYEOF
done

echo "Verifying the install (import + GUI start check)…"
.venv/bin/python -c "import biometric_suite.app, biometric_suite.pipeline, biometric_suite.swarm; print('imports OK')"
if [ -n "${DISPLAY:-}" ]; then
  timeout 20 .venv/bin/python -c "
from PySide6.QtWidgets import QApplication
import sys
app = QApplication(sys.argv)
from biometric_suite.app import MainWindow
w = MainWindow(); w.show(); print('GUI start OK'); w.close()
" || { echo 'GUI start check FAILED'; exit 1; }
else
  echo "No display detected — GUI start check skipped (imports verified)."
fi
echo ""
echo "SUCCESS: Biometric Analysis Suite is installed."
echo "Open it from your desktop icon or applications menu — no terminal needed."
