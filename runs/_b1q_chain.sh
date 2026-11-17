#!/usr/bin/env bash
# Protocol B1.4 (control arm Q-unrestricted): smoke (B1_SMOKE=1, 2 epochs, seed 0, tagged smoke), then the full registered run only if the smoke succeeded.
# Markers in runs/_b1q_chain.done. On 2026-11-17 the smoke line was run on its own first (07:31 to 07:36 UTC) and the full line was started after
# the registration commit; the script reproduces both steps.
cd "$(dirname "$0")/../notebooks"
B1_SMOKE=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output b1q_smoke.ipynb --ExecutePreprocessor.timeout=-1 b1_addendum.ipynb > ../runs/_b1q_smoke.log 2>&1
rc=$?; echo "smoke $rc $(date -u +%FT%TZ)" >> ../runs/_b1q_chain.done
[ $rc -ne 0 ] && { echo "ALL skipped (smoke failed)" >> ../runs/_b1q_chain.done; exit 1; }
HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output b1q_run.ipynb --ExecutePreprocessor.timeout=-1 b1_addendum.ipynb > ../runs/_b1q.log 2>&1
echo "ALL $? $(date -u +%FT%TZ)" >> ../runs/_b1q_chain.done
