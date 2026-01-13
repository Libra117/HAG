#!/bin/bash

TOPIC_PREFIX="Research_a"
MODELS=("deepseek-chat" "gpt-4")
THEME_CONTEXT="Research and Discussion in the Field of Political Science/International Relations"
LLM_MODEL="gpt-4o"
MAX_WORKERS=20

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
echo "Sociological Consistency (LLM) Evaluation"
echo "=========================================="
echo "Topic Prefix: ${TOPIC_PREFIX}"
echo "Models: ${MODELS[@]}"
echo "Theme Context: ${THEME_CONTEXT:-'(empty, will try to extract from file path)'}"
echo "LLM Model: ${LLM_MODEL}"
echo "Max Workers: ${MAX_WORKERS}"
echo "Output directory: ${OUTPUT_DIR}"
echo ""

for MODEL in "${MODELS[@]}"; do
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Processing Model: ${MODEL}"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    echo "🤖 Evaluating Our Method (LLM)..."
    OUR_USERS_FILE="results/${PREFIX}/${PREFIX}_final_users_${MODEL}.json"
    if [ -f "${OUR_USERS_FILE}" ]; then
        python eval/llm_evaluation.py \
            --dataset "${OUR_USERS_FILE}" \
            --theme-context "${THEME_CONTEXT}" \
            --model "${LLM_MODEL}" \
            --run-micro \
            --run-meso \
            --max-workers ${MAX_WORKERS} \
            --output ${OUTPUT_DIR}/Our_llm_result_${TOPIC_PREFIX}_${MODEL}.json
        if [ $? -eq 0 ]; then
            echo "✅ Our Method LLM evaluation completed"
        else
            echo "❌ Our Method LLM evaluation failed"
        fi
    else
        echo "⚠️  Our Method users file not found: ${OUR_USERS_FILE}"
    fi
    echo ""
    
    echo "✅ Model ${MODEL} evaluation completed"
    echo ""
done

echo "=========================================="
echo "✅ All LLM evaluations completed!"
echo "Results saved to: ${OUTPUT_DIR}/"
echo "=========================================="
