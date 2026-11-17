"""Append sha256 of untracked run weight files (runs/*/model.pt, gitignored since 2026-11-17) to runs/_model_sha256.jsonl. Idempotent."""
import hashlib, json
from pathlib import Path
RUNS = Path(__file__).resolve().parent
man = RUNS / "_model_sha256.jsonl"
seen = {json.loads(l)["path"] for l in man.read_text().splitlines()} if man.exists() else set()
with man.open("a") as f:
    for p in sorted(RUNS.glob("*/model.pt")):
        rel = p.relative_to(RUNS.parent).as_posix()
        if rel not in seen and (p.parent / "end.json").exists():
            f.write(json.dumps(dict(path=rel, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())) + "\n")
