#!/usr/bin/env python3
"""Build the release zip with correct exec bits:
0o100755 for .sh and .desktop files, 0o100644 for everything else
(regular-file type bits included — GUI extractors drop bare 0o755).
Verifies stored modes and test-extracts the zip before reporting success.
The test video and any private material are never included.
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "Biometric-Analysis-Suite-v1.0.0.zip")
EXCLUDE_DIRS = {".venv", "__pycache__", ".git", "tests-cache",
                "eval-evidence"}  # proof screenshots stay out of the product
EXCLUDE_FILES = {os.path.basename(OUT)}
EXEC_SUFFIXES = (".sh", ".desktop")


def iter_files():
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for name in files:
            p = os.path.join(base, name)
            rel = os.path.relpath(p, ROOT)
            if name in EXCLUDE_FILES or name.endswith(".pyc"):
                continue
            yield p, rel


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
    # verify stored modes
    bad = []
    with zipfile.ZipFile(OUT) as z:
        for info in z.infolist():
            mode = info.external_attr >> 16
            want = 0o100755 if info.filename.endswith(EXEC_SUFFIXES) else 0o100644
            if mode != want:
                bad.append((info.filename, oct(mode)))
        assert not bad, f"bad modes: {bad}"
        # test extract
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            z.extractall(td)
            assert os.path.exists(os.path.join(
                td, "Biometric-Analysis-Suite", "main.py"))
    size = os.path.getsize(OUT)
    print(f"zip OK: {OUT} ({count} files, {size/1e6:.1f} MB), modes verified, test-extract passed")


if __name__ == "__main__":
    main()
