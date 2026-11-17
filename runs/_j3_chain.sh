#!/usr/bin/env bash
# Protocol J3: per category, train inv.short (J1_LITE: no feature cache), score it (j3_confirm, J3_CATS=<cat>), then delete the
# completed training run's resume checkpoint (J3.3). Finally the registered analysis over all categories. Sequential. Markers in runs/_j3_chain.done.
cd "$(dirname "$0")/../notebooks"
mkdir -p j3_exec
CATS=${J3_CATS:-$(python -c "import json; print(' '.join(json.load(open('../results/20261116T233759Z_j2c-analysis_e3e0ae/run.json'))['categories']))")}
for CAT in $CATS; do
  RIAD_CAT=$CAT J1_LITE=1 J1_VARIANTS=inv:short HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute \
      --output-dir j3_exec --output "jepa_adapt_${CAT}_inv.short.ipynb" --ExecutePreprocessor.timeout=-1 jepa_adapt.ipynb > "../runs/_j3_train_${CAT}.log" 2>&1
  rc=$?; echo "train ${CAT} $rc $(date -u +%FT%TZ)" >> ../runs/_j3_chain.done
  [ $rc -ne 0 ] && continue
  J3_CATS=$CAT HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute \
      --output-dir j3_exec --output "j3_${CAT}.ipynb" --ExecutePreprocessor.timeout=-1 j3_confirm.ipynb > "../runs/_j3_score_${CAT}.log" 2>&1
  rc=$?; echo "score ${CAT} $rc $(date -u +%FT%TZ)" >> ../runs/_j3_chain.done
  [ $rc -eq 0 ] && python ../runs/_j3_cleanup.py "$CAT" >> ../runs/_j3_deleted.log 2>&1
done
HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output j3_run.ipynb --ExecutePreprocessor.timeout=-1 j3_confirm.ipynb > ../runs/_j3_analysis.log 2>&1
echo "ALL $? $(date -u +%FT%TZ)" >> ../runs/_j3_chain.done
