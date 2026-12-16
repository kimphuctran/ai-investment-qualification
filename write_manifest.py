"""Write SHA-256 digests for the replication archive's current files."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "MANIFEST_SHA256.txt"
rows = []
for path in sorted(ROOT.rglob("*")):
    if not path.is_file() or path == DEST or any(part in {".git", "__pycache__"} for part in path.parts) or path.suffix == ".pyc":
        continue
    rows.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + str(path.relative_to(ROOT)))
DEST.write_text("\n".join(rows) + "\n")
print(f"Recorded {len(rows)} files")
