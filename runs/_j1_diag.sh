#!/usr/bin/env bash
# J1 exploratory diagnosis (D026): train + evaluate variants given as "arm:variant ..." in J1_DIAG. Sequential.
cd "$(dirname "$0")/../notebooks"
CAT="${RIAD_CAT:-audiojack}"
for AV in $J1_DIAG; do
  ARM=${AV%%:*}; VAR=${AV##*:}
  RIAD_CAT=$CAT J1_VARIANTS=$AV HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output "jepa_adapt_${CAT}_${ARM}.${VAR}.ipynb" \
      --ExecutePreprocessor.timeout=-1 jepa_adapt.ipynb > "../runs/_j1_train_${CAT}_${ARM}.${VAR}.log" 2>&1
  rc=$?; echo "train ${CAT} ${ARM}.${VAR} $rc $(date -u +%FT%TZ)" >> ../runs/_j1_diag.done
  [ $rc -ne 0 ] && continue
  RID=$(python - "$ARM" "$VAR" <<'PY'
import json, sys
from pathlib import Path
arm, var = sys.argv[1:]
for d in sorted(Path("../runs").glob(f"*_j1-adapt-{arm}_*"), reverse=True):
    try:
        c = json.loads((d / "run.json").read_text())["config"]; e = json.loads((d / "end.json").read_text())
    except FileNotFoundError:
        continue
    if e["status"] == "completed" and c.get("tag") == var and (d / "encoder.pt").exists():
        print(d.name); break
PY
)
  [ -z "$RID" ] && { echo "eval ${CAT} ${ARM}.${VAR} no-run" >> ../runs/_j1_diag.done; continue; }
  python -c "import json; nb=json.load(open('realiad.ipynb',encoding='utf-8')); nb['cells']=nb['cells'][:12]; json.dump(nb,open('realiad_knn_only.ipynb','w',encoding='utf-8'),indent=1)"
  RIAD_CAT=$CAT RIAD_ENC="adapt:$RID" HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output "realiad_j1_${CAT}_${ARM}.${VAR}.ipynb" \
      --ExecutePreprocessor.timeout=-1 realiad_knn_only.ipynb >"../runs/_j1_eval_${CAT}_${ARM}.${VAR}.log" 2>&1
  echo "eval ${CAT} ${ARM}.${VAR} $? $RID $(date -u +%FT%TZ)" >> ../runs/_j1_diag.done
done
echo "ALL ${CAT} $(date -u +%FT%TZ)" >> ../runs/_j1_diag.done
