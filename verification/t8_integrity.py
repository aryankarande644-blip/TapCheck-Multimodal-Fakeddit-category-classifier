"""T8 - every original file still matches MANIFEST.sha256.

Only the two approved application files (TapCheck/app.py, TapCheck/model.py) are
expected to differ; every checkpoint, archive, dataset, notebook and historical
script must be byte-identical.

Documented exception (approved 2026-12-02, see README "Expected Python build
artefacts"): files under TapCheck/__pycache__/ are bytecode caches that Python
regenerates when the matching .py changes. They are reported separately and do
not fail the check. Every other mismatch still fails.

Relocations (chore/organize, 2026-12-02): files moved with git mv after the baseline are listed
in RELOCATIONS.sha256 (repository root) with their original path, new path and original SHA-256.
MANIFEST.sha256 is never edited. For a relocated entry T8 checks the file at its new path, and the
map's recorded hash must equal the manifest hash, so the map cannot override the baseline.
"""

import hashlib
import os

from common import TAPCHECK_DIR, report, save_json

ROOT = os.path.dirname(TAPCHECK_DIR)
APPROVED_CHANGES = {"TapCheck/app.py", "TapCheck/model.py"}

entries = []
with open(os.path.join(ROOT, "MANIFEST.sha256"), encoding="utf-8") as handle:
    for line in handle:
        if not line.startswith("#"):
            digest, size, path = line.rstrip("\n").split(None, 2)
            entries.append((digest, path.strip()))

relocations, map_errors = {}, []
map_path = os.path.join(ROOT, "RELOCATIONS.sha256")
if os.path.exists(map_path):
    manifest_hash = dict((p, d) for d, p in entries)
    with open(map_path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            digest, size, old, new = line.rstrip("\n").split("\t")
            if manifest_hash.get(old) != digest:
                map_errors.append(f"{old}: not in manifest or hash differs from manifest")
            relocations[old] = new

changed, missing = [], []
relocated_ok = []
for digest, path in entries:
    full = os.path.join(ROOT, relocations.get(path, path))
    if not os.path.exists(full):
        missing.append(path)
        continue
    with open(full, "rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != digest:
            changed.append(path)
        elif path in relocations:
            relocated_ok.append(path)

build_artefacts = sorted(p for p in changed if p.startswith("TapCheck/__pycache__/") and p.endswith(".pyc"))
unexpected = sorted(set(changed) - APPROVED_CHANGES - set(build_artefacts))
checkpoints = [p for _, p in entries if p.endswith(".pt")]
results = [
    report("T8a no original file missing", not missing, f"{len(entries) - len(missing)}/{len(entries)} present"),
    report("T8b only approved files changed (excluding documented __pycache__ artefacts)", not unexpected,
           f"approved edits changed: {sorted(set(changed) & APPROVED_CHANGES)}; "
           f"regenerated __pycache__ artefacts: {build_artefacts}"
           + (f"; UNEXPECTED: {unexpected}" if unexpected else "")),
    report("T8c all checkpoints byte-identical", not set(checkpoints) & set(changed),
           f"{len(checkpoints)} checkpoint files verified"),
    report("T8d every relocated file present at its new path with its original SHA-256",
           not map_errors and len(relocated_ok) == len(relocations),
           f"{len(relocated_ok)}/{len(relocations)} relocated files verified"
           + (f"; MAP ERRORS: {map_errors}" if map_errors else "")),
]
save_json("t8_integrity.json", {"results": results, "changed": changed, "missing": missing,
                                "documented_build_artefacts": build_artefacts,
                                "relocations": relocations})
