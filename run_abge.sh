#!/bin/bash

set -e

DATA="$HOME/Desktop/ERGASIES/FeatureConstruction2/datasets/tenfolding"
DATASET="${1:-texture}"

DIR="results_abge/$DATASET"
mkdir -p "$DIR"

for PAIR in 1:5 1:10 1:20 5:10 5:20 5:50 10:20 10:50
do
    H="${PAIR%:*}"
    O="${PAIR#*:}"

    for METHOD in none adam
    do
        LOG="$DIR/H${H}_O${O}_${METHOD}.log"

        echo "Running H=$H O=$O METHOD=$METHOD"

        { time ./NNC \
            -p "$DATA/${DATASET}_1.train" \
            -t "$DATA/${DATASET}_1.test" \
            -n 500 -c 500 -l 500 -r 1 \
            --output-mode onehot \
            --fitness cross_entropy \
            --fitness-cache yes \
            --grammar-weights bounded \
            --grammar-hidden-bound "$H" \
            --grammar-output-bound "$O" \
            --grammar-bias-bound "$H" \
            --grammar-decimals 2 \
            --onehot-local "$METHOD" \
            --onehot-local-target all \
            --onehot-local-budget 100 \
            --onehot-local-interval 100 \
            --onehot-local-lr 0.01
        } > "$LOG" 2>&1
    done
done
