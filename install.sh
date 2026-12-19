#!/bin/bash
# Biometric Analysis Suite v1.1.1 installer — run with bash (the double-click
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
# mediapipe requires numpy<2 — constrain EVERY install (incl. the optional
# voice pack, whose resolver otherwise upgrades numpy and prints a pip
# ERROR + leaves a combination mediapipe's metadata calls incompatible)
printf 'numpy<2\n' > .pip-constraints.txt
.venv/bin/pip install -c .pip-constraints.txt -r requirements.txt
echo "Installing CPU-only torch for AV Sync (SyncNet)…"
# CPU wheel index ONLY: the default PyPI torch wheel bundles CUDA
# (~2.5 GB of downloads). The CPU-only wheel is ~190 MB and runs
# SyncNet fine on a CPU-only machine. Failure here is OK — the app
# falls back to envelope correlation and says "not measurable" when
# that is too weak to trust.
.venv/bin/pip install -c .pip-constraints.txt \
  --index-url https://download.pytorch.org/whl/cpu "torch>=2.0" || \
  echo "CPU torch skipped; AV Sync will use its fallback measurement."
echo "Installing optional voice pack (transcription) — failure here is OK…"
.venv/bin/pip install -c .pip-constraints.txt -r requirements-optional.txt || \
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
