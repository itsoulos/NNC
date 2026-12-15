#!/bin/bash

set -e

DATA="$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding"
DATASET="${1:-texture}"

DIR="results_bounded_length/$DATASET"
mkdir -p "$DIR"

for L in 300 500 1000
do
    for B in 5 10 20 50
    do
        for METHOD in none adam
        do
            LOG="$DIR/L${L}_B${B}_${METHOD}.log"

            echo "Running $DATASET L=$L B=$B METHOD=$METHOD"

            { time ./NNC \
                -p "$DATA/${DATASET}_1.train" \
                -t "$DATA/${DATASET}_1.test" \
                -n 500 -c 500 -l "$L" -r 1 \
                --output-mode onehot \
                --fitness cross_entropy \
                --fitness-cache yes \
                --grammar-weights bounded \
                --grammar-hidden-bound "$B" \
                --grammar-output-bound "$B" \
                --grammar-bias-bound "$B" \
                --grammar-decimals 2 \
                --onehot-local "$METHOD" \
                --onehot-local-target all \
                --onehot-local-budget 100 \
                --onehot-local-interval 100 \
                --onehot-local-lr 0.01
            } > "$LOG" 2>&1

        done
    done
done
