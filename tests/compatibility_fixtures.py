# SPDX-License-Identifier: MPL-2.0
"""Ensure retained compatibility inputs are not silently regenerated."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
entries = json.loads((root / "provenance.json").read_text())
for entry in entries:
    path = root / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise SystemExit("Retained compatibility fixture changed: " + str(path))
print(str(len(entries)) + " retained compatibility fixture hashes match")
