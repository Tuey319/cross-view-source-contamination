#!/usr/bin/env bash
# Protocol J1, audiojack: train each arm, then evaluate it with the unchanged R1 pipeline. Sequential (one GPU).
# Done markers: runs/_j1_chain.done ; logs: runs/_j1_<step>.log
cd "$(dirname "$0")/../notebooks"
CAT="${RIAD_CAT:-audiojack}"
for ARM in ${J1_ORDER:-jepa inv xjepa}; do
  RIAD_CAT=$CAT J1_ARMS=$ARM HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output "jepa_adapt_${CAT}_${ARM}.ipynb" \
      --ExecutePreprocessor.timeout=-1 jepa_adapt.ipynb > "../runs/_j1_train_${CAT}_${ARM}.log" 2>&1
  rc=$?; echo "train ${CAT} ${ARM} $rc $(date -u +%FT%TZ)" >> ../runs/_j1_chain.done
  [ $rc -ne 0 ] && continue
  RID=$(python - "$ARM" <<'PY'
import json, sys
from pathlib import Path
arm = sys.argv[1]
for d in sorted(Path("../runs").glob(f"*_j1-adapt-{arm}_*"), reverse=True):
    try:
        c = json.loads((d / "run.json").read_text())["config"]; e = json.loads((d / "end.json").read_text())
    except FileNotFoundError:
        continue
    if e["status"] == "completed" and c.get("tag") is None and (d / "encoder.pt").exists():
        print(d.name); break
PY
)
  [ -z "$RID" ] && { echo "eval ${CAT} ${ARM} no-run $(date -u +%FT%TZ)" >> ../runs/_j1_chain.done; continue; }
  RIAD_CAT=$CAT RIAD_ENC="adapt:$RID" HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output "realiad_j1_${CAT}_${ARM}.ipynb" \
      --ExecutePreprocessor.timeout=-1 realiad.ipynb > "../runs/_j1_eval_${CAT}_${ARM}.log" 2>&1
  echo "eval ${CAT} ${ARM} $? $RID $(date -u +%FT%TZ)" >> ../runs/_j1_chain.done
done
echo "ALL ${CAT} $(date -u +%FT%TZ)" >> ../runs/_j1_chain.done
