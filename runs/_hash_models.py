"""Append sha256 of untracked run weight files to runs/_model_sha256.jsonl. Idempotent.
Covers runs/*/model.pt (gitignored since 2026-11-17) and runs/*/checkpoints/best.pt (the predictor checkpoint that scoring loads)."""
import hashlib, json
from pathlib import Path
RUNS = Path(__file__).resolve().parent
man = RUNS / "_model_sha256.jsonl"
seen = {json.loads(l)["path"] for l in man.read_text().splitlines()} if man.exists() else set()
with man.open("a") as f:
    for p in sorted([*RUNS.glob("*/model.pt"), *RUNS.glob("*/checkpoints/best.pt")]):
        rel = p.relative_to(RUNS.parent).as_posix()
        if rel not in seen and (RUNS / p.relative_to(RUNS).parts[0] / "end.json").exists():
            f.write(json.dumps(dict(path=rel, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())) + "\n")
