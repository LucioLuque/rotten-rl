#!/bin/bash
# Time of one PIMC decision with the final recipe of each player count (analyze_decisions.py --mode time),
# on the lab GPU or on 4 CPU cores without GPU (as on a computer without one, for live play).
#   bash scripts/search/time_recipes.sh gpu|cpu      (on the lab, from ~/rotten-rl; results in ~/scratch/pimc/time_<dev>_<n>p.md)
dev=$1
PY=~/scratch/work/venvs/jax/bin/python
R=~/scratch/runs
B="scripts/search/analyze_decisions.py --mode time --formats --infer history --sampler constrained --z 0.5"
# 2 to 4 players: 4096 fresh deals, no smoothing; 5 to 7: 512 deals + 512 particles, temperature 4.
recipe() {
  case $1 in
    2) echo "--run $R/w20_jaxppo2p_formats_h256_24M_s0_20261126-120130 --samples 4096";;
    3) echo "--run $R/w30_jaxppo3p_formats_h256_24M_s0_20261126-194703 --samples 4096";;
    4) echo "--run $R/w40_jaxppo4p_formats_h256_24M_s0_20261126-214736 --samples 4096";;
    5) echo "--run $R/w50_jaxppo5p_formats_h256_24M_s0_20261127-002340 --samples 512 --particles 512 --temperature 4";;
    6) echo "--run $R/w60_jaxppo6p_formats_h256_24M_s0_20261127-033717 --samples 512 --particles 512 --temperature 4";;
    7) echo "--run $R/w72_jaxppo7p_formats_h256_24M_s0_20261126-132500 --samples 512 --particles 512 --temperature 4";;
  esac
}
for n in 2 3 4 5 6 7; do
  out=~/scratch/pimc/time_${dev}_${n}p.md
  if [ "$dev" = cpu ]; then
    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 0-3 $PY $B --players $n $(recipe $n) --out $out
  else
    XLA_PYTHON_CLIENT_PREALLOCATE=false $PY $B --players $n $(recipe $n) --out $out
  fi
  echo "$(date +%H:%M) $n jugadores ($dev): código $?"
done
echo "fin $dev"
