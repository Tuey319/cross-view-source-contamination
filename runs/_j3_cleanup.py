"""J3.3: delete the resume checkpoint (checkpoints/last.pt) of the completed inv.short training run of one category, after its J3 scoring
succeeded. encoder.pt (final EMA teacher; sha256 in metrics.json) is kept. Prints one JSON line per deletion (appended to runs/_j3_deleted.log)."""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
RUNS = Path(__file__).resolve().parent
cat = sys.argv[1]
for d in sorted(RUNS.glob("*_j1-adapt-inv_*"), reverse=True):
    try:
        c = json.loads((d / "run.json").read_text())["config"]; e = json.loads((d / "end.json").read_text()); m = json.loads((d / "metrics.json").read_text())
    except FileNotFoundError:
        continue
    if e["status"] == "completed" and c.get("tag") == "short" and c["data"] == f"realiad_{cat}_256_crops448" and (d / "encoder.pt").exists():
        assert hashlib.sha256((d / "encoder.pt").read_bytes()).hexdigest() == m["encoder_sha256"]
        scored = any(json.loads((r / "run.json").read_text())["config"].get("adapt_run") == d.name and (r / "results.json").exists()
                     for r in RUNS.glob("*_j3_*") if (r / "run.json").exists())
        ck = d / "checkpoints" / "last.pt"
        if scored and ck.exists():
            n = ck.stat().st_size; ck.unlink()
            print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), category=cat, run=d.name, deleted=str(ck.relative_to(RUNS.parent)), bytes=n)))
        else:
            print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), category=cat, run=d.name, deleted=None, scored=scored, exists=ck.exists())))
        break
