#!/bin/bash

TOPIC_PREFIX="Joker_2019"
MODELS=("deepseek-chat" "gpt-4")
GT_STATS="benchmark/IMDb/Joker_generation_stats.json"
GT_NAME="GT_Joker"

make_prefix() {
    local s="$1"
    s=$(printf '%s' "$s" | sed -E 's/[^0-9A-Za-z]+/_/g; s/^_+//; s/_+$//')
    s=${s:0:10}
    [ -n "$s" ] || s="default"
    printf '%s' "$s"
}

PREFIX=$(make_prefix "${TOPIC_PREFIX}")

OUTPUT_DIR="eval/eval_results/${TOPIC_PREFIX}"
mkdir -p "${OUTPUT_DIR}"

echo "=========================================="
echo "Population Alignment (Stats) Evaluation"
echo "=========================================="
echo "Topic Prefix: ${TOPIC_PREFIX}"
echo "Models: ${MODELS[@]}"
echo "Ground Truth: ${GT_STATS}"
echo "Output directory: ${OUTPUT_DIR}"
echo ""

for MODEL in "${MODELS[@]}"; do
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Processing Model: ${MODEL}"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    BLUEPRINT_STATS_FILE="topic-agent/${PREFIX}/${PREFIX}_per_blueprint_stats_${MODEL}.json"
    if [ ! -f "${BLUEPRINT_STATS_FILE}" ]; then
        echo "⚠️  Blueprint stats file not found: ${BLUEPRINT_STATS_FILE}"
        echo "   Skipping model ${MODEL}..."
        echo ""
        continue
    fi
    
    echo "📊 Evaluating Our Method..."
    OUR_STATS_FILE="results/${PREFIX}/${PREFIX}_final_field_stats_${MODEL}.json"
    if [ -f "${OUR_STATS_FILE}" ]; then
        python eval/stats_evaluation.py \
            --stats-a "${GT_STATS}" \
            --stats-b "${OUR_STATS_FILE}" \
            --name-a "${GT_NAME}" \
            --name-b "Our_${TOPIC_PREFIX}_${MODEL}" \
            --output ${OUTPUT_DIR}/Our_stats_result_${TOPIC_PREFIX}_${MODEL}.json
        if [ $? -eq 0 ]; then
            echo "✅ Our Method stats evaluation completed"
        else
            echo "❌ Our Method stats evaluation failed"
        fi
    else
        echo "⚠️  Our Method stats file not found: ${OUR_STATS_FILE}"
    fi
    echo ""
    
    echo "✅ Model ${MODEL} evaluation completed"
    echo ""
done

echo "=========================================="
echo "✅ All stats evaluations completed!"
echo "Results saved to: ${OUTPUT_DIR}/"
echo "=========================================="
