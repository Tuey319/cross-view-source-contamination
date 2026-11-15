#!/bin/bash
# Protocol R2: run each category in sequence; one failure does not stop the rest.
cd "$(dirname "$0")/../notebooks"
for spec in mint:realiad_256 wooden_beads:realiad_256 porcelain_doll:realiad_256 switch:realiad_256 audiojack:realiad_512; do
  cat=${spec%%:*}; rel=${spec##*:}
  out=realiad_${cat}.ipynb; [ "$rel" = realiad_512 ] && out=realiad_${cat}_512.ipynb
  RIAD_CAT=$cat RIAD_RELEASE=$rel HF_HUB_DISABLE_SYMLINKS_WARNING=1 python -m nbconvert --to notebook --execute --output $out --ExecutePreprocessor.timeout=-1 realiad.ipynb > ../runs/_r2_${out%.ipynb}.log 2>&1
  echo "$out $? $(date -u +%FT%TZ)" >> ../runs/_r2_chain.done
done
echo ALL >> ../runs/_r2_chain.done
