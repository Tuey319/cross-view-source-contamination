#!/usr/bin/env bash
# Protocol P1: one notebook execution per category (sequential). Done markers in runs/_p1_chain.done.
cd "$(dirname "$0")/../notebooks"
for CAT in ${P1_CATS:-audiojack wooden_beads porcelain_doll switch mint}; do
  RIAD_CAT=$CAT HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output "p1_${CAT}.ipynb" \
      --ExecutePreprocessor.timeout=-1 p1_masked.ipynb > "../runs/_p1_${CAT}.log" 2>&1
  echo "p1 ${CAT} $? $(date -u +%FT%TZ)" >> ../runs/_p1_chain.done
done
python -m nbconvert --to notebook --execute --output p1_summary_run.ipynb --ExecutePreprocessor.timeout=-1 p1_summary.ipynb > ../runs/_p1_summary.log 2>&1
echo "ALL $? $(date -u +%FT%TZ)" >> ../runs/_p1_chain.done
