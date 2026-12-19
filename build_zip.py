#!/usr/bin/env python3
"""Build the v1.1.1 release zip with correct exec bits:
0o100755 for .sh and .desktop files, 0o100644 for everything else
(regular-file type bits included — GUI extractors drop bare 0o755).
Verifies stored modes and test-extracts the zip before reporting success.

SHIP CONTENTS (audit #12): only what a user needs — the app package,
installer, launchers, README, requirements and assets. Internal build
documents (GOAL.md, EVALS.md), the tests and this build script do NOT
ship in the release zip.
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "Biometric-Analysis-Suite-v1.1.1.zip")
EXEC_SUFFIXES = (".sh", ".desktop")

INCLUDE_FILES = ["main.py", "README.md", "install.sh", "run.sh",
                 "Install.desktop", "requirements.txt",
                 "requirements-optional.txt"]
INCLUDE_DIRS = ["biometric_suite", "assets"]
EXCLUDE_DIRS = {"__pycache__", ".venv", ".git"}


def iter_files():
    for rel in INCLUDE_FILES:
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            yield p, rel
    for d in INCLUDE_DIRS:
        for base, dirs, files in os.walk(os.path.join(ROOT, d)):
            dirs[:] = [x for x in dirs if x not in EXCLUDE_DIRS]
            for name in files:
                if name.endswith(".pyc"):
                    continue
                p = os.path.join(base, name)
                yield p, os.path.relpath(p, ROOT)


def main():
    if os.path.exists(OUT):
        os.remove(OUT)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for path, rel in iter_files():
            arc = f"Biometric-Analysis-Suite/{rel}"
            info = zipfile.ZipInfo(arc)
            mode = 0o100755 if rel.endswith(EXEC_SUFFIXES) else 0o100644
            info.external_attr = mode << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(path, "rb") as f:
                z.writestr(info, f.read())
            count += 1
    bad = []
    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
        for banned in ("GOAL.md", "EVALS.md", "build_zip.py", "tests/"):
            assert not any(banned in n for n in names), f"banned content in zip: {banned}"
        for info in z.infolist():
            mode = info.external_attr >> 16
            want = 0o100755 if info.filename.endswith(EXEC_SUFFIXES) else 0o100644
            if mode != want:
                bad.append((info.filename, oct(mode)))
        assert not bad, f"bad modes: {bad}"
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            z.extractall(td)
            assert os.path.exists(os.path.join(
                td, "Biometric-Analysis-Suite", "main.py"))
    size = os.path.getsize(OUT)
    print(f"zip OK: {OUT} ({count} files, {size/1e6:.1f} MB), modes verified, test-extract passed")


if __name__ == "__main__":
    main()
