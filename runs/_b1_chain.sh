#!/usr/bin/env bash
# Protocol B1: smoke (B1_SMOKE=1, 2 epochs, seed 0, tagged smoke), then the full registered run only if the smoke succeeded.
# Markers in runs/_b1_chain.done. Started after P1 and J3 (GPU memory and RAM).
cd "$(dirname "$0")/../notebooks"
B1_SMOKE=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output b1_smoke.ipynb --ExecutePreprocessor.timeout=-1 b1_leaky.ipynb > ../runs/_b1_smoke.log 2>&1
rc=$?; echo "smoke $rc $(date -u +%FT%TZ)" >> ../runs/_b1_chain.done
[ $rc -ne 0 ] && { echo "ALL skipped (smoke failed)" >> ../runs/_b1_chain.done; exit 1; }
HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output b1_run.ipynb --ExecutePreprocessor.timeout=-1 b1_leaky.ipynb > ../runs/_b1.log 2>&1
echo "ALL $? $(date -u +%FT%TZ)" >> ../runs/_b1_chain.done
