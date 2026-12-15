#!/usr/bin/env bash
set -euo pipefail
D=${1:?Usage: run_abge_experiments.sh dataset}
DATA=${DATA:-$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding}
ROOT=${ROOT:-results_abge_full}
EXE=${EXE:-./NNC}
DIR="$ROOT/$D"; mkdir -p "$DIR"
exec 9>"$DIR/.lock"; flock -n 9 || { echo 'Already running'; exit 1; }
for F in {1..10}; do
 for T in train test; do test -r "$DATA/${D}_${F}.$T" || { echo "Missing $DATA/${D}_${F}.$T"; exit 1; }; done
done
for F in {1..10}; do
 for S in {1..3}; do
  for M in standard standard_adam bge_5 bge_5_adam abge_5_20 abge_5_20_adam abge_10_20 abge_10_20_adam; do
   mkdir -p "$DIR/$M"; LOG="$DIR/$M/fold_${F}_seed_${S}.log"
   if [[ -f "$LOG" ]] && grep -q '^ELAPSED SECONDS = ' "$LOG" && grep -q '^SOLUTION:' "$LOG"; then continue; fi
   A=none; [[ $M == *_adam ]] && A=adam
   G=standard; H=5; O=5
   case $M in bge*) G=bounded;; abge_5*) G=bounded; O=20;; abge_10*) G=bounded; H=10; O=20;; esac
   echo "$D fold=$F seed=$S $M"
   START=$SECONDS
   LC_ALL=C "$EXE" -p "$DATA/${D}_${F}.train" -t "$DATA/${D}_${F}.test" -n 500 -c 500 -l 500 -r "$S" --output-mode onehot --fitness cross_entropy --fitness-cache yes --grammar-weights "$G" --grammar-hidden-bound "$H" --grammar-output-bound "$O" --grammar-bias-bound "$H" --grammar-decimals 2 --onehot-local "$A" --onehot-local-target all --onehot-local-budget 100 --onehot-local-interval 100 --onehot-local-lr 0.01 --onehot-encoding adaptive > "$LOG.partial" 2>&1
   grep -q '^SOLUTION:' "$LOG.partial"; grep -q '^TEST MACRO F1 = ' "$LOG.partial"
   echo "ELAPSED SECONDS = $((SECONDS-START))" >> "$LOG.partial"
   mv "$LOG.partial" "$LOG"
  done
 done
done
