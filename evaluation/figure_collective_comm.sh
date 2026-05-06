#!/bin/bash
# evaluation/figure_collective_comm.sh
# Evaluate different collective communication algorithms

set -e

OUTPUT_DIR="output/collective_comm"
mkdir -p "$OUTPUT_DIR"

ALGORITHMS=("ring" "tree" "hierarchical" "direct")
NPU_COUNTS=(1 2 4 8)

echo "=== Collective Communication Algorithm Evaluation ==="

for algo in "${ALGORITHMS[@]}"; do
    for npu in "${NPU_COUNTS[@]}"; do
        echo "Running: algorithm=$algo, npu_count=$npu"
        python main.py \
            --cluster-config "cluster_config/single_node_multi_instance.json" \
            --fp 16 --block-size 16 \
            --dataset 'dataset/example_trace.jsonl' \
            --output "$OUTPUT_DIR/${algo}_npu${npu}.csv" \
            --num-req 100 --log-interval 1.0 \
            2>&1 | tee "$OUTPUT_DIR/${algo}_npu${npu}.log"
    done
done

echo "=== Evaluation Complete ==="
echo "Results saved in: $OUTPUT_DIR/"
