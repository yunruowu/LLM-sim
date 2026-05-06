#!/bin/bash
# evaluation/figure_moe_overlap.sh
# Evaluate MoE communication-computation overlap strategies

set -e

OUTPUT_DIR="output/moe_overlap"
mkdir -p "$OUTPUT_DIR"

STRATEGIES=("none" "fine_grained" "pipeline" "predictive")

echo "=== MoE Overlap Strategy Evaluation ==="

for strategy in "${STRATEGIES[@]}"; do
    echo "Running: overlap_strategy=$strategy"
    python main.py \
        --cluster-config "cluster_config/single_node_moe_single_instance.json" \
        --fp 16 --block-size 16 \
        --dataset 'dataset/example_trace.jsonl' \
        --output "$OUTPUT_DIR/${strategy}.csv" \
        --num-req 100 --log-interval 1.0 \
        2>&1 | tee "$OUTPUT_DIR/${strategy}.log"
done

echo "=== Evaluation Complete ==="
echo "Results saved in: $OUTPUT_DIR/"
