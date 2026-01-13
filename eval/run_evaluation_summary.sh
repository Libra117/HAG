#!/bin/bash

TOPICS=("xxx" "xxx")
MODELS=("gpt-4" "deepseek-chat" "xxx")

for TOPIC_PREFIX in "${TOPICS[@]}"; do
    echo "=========================================="
    echo "Aggregating Evaluation Results to Excel"
    echo "=========================================="
    echo "Topic Prefix: ${TOPIC_PREFIX}"
    echo "Models: ${MODELS[@]}"
    
    
    OUTPUT_DIR="eval/eval_results/${TOPIC_PREFIX}"
    OUTPUT_XLSX="${OUTPUT_DIR}/evaluation_summary_${TOPIC_PREFIX}.xlsx"
    mkdir -p "${OUTPUT_DIR}"
    
    if [ -f "${OUTPUT_XLSX}" ]; then
        echo "⚠️  Removing existing Excel file for overwrite: ${OUTPUT_XLSX}"
        rm -f "${OUTPUT_XLSX}"
    fi
    
    echo "Output directory: ${OUTPUT_DIR}"
    echo "Output Excel: ${OUTPUT_XLSX}"
    echo ""
    
    for MODEL in "${MODELS[@]}"; do
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "Processing Model: ${MODEL}"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        
        echo "📝 Adding evaluation results..."
        OUR_STATS_JSON="${OUTPUT_DIR}/Our_stats_result_${TOPIC_PREFIX}_${MODEL}.json"
        OUR_LLM_JSON="${OUTPUT_DIR}/Our_llm_result_${TOPIC_PREFIX}_${MODEL}.json"
        if [ -f "${OUR_STATS_JSON}" ] || [ -f "${OUR_LLM_JSON}" ]; then
            python eval/evaluation_summary.py \
                --model-name "Our_${TOPIC_PREFIX}_${MODEL}" \
                --stats-json "${OUR_STATS_JSON}" \
                --llm-json "${OUR_LLM_JSON}" \
                --output-xlsx "${OUTPUT_XLSX}"
            if [ $? -eq 0 ]; then
                echo "✅ Results added to Excel"
            else
                echo "❌ Failed to add results to Excel"
            fi
        else
            echo "⚠️  Results not found, skipping..."
            echo "   Stats: ${OUR_STATS_JSON}"
            echo "   LLM: ${OUR_LLM_JSON}"
        fi
        echo ""
        
        echo "✅ Model ${MODEL} processed"
        echo ""
    done
    
    echo "=========================================="
    echo "✅ Topic ${TOPIC_PREFIX} Excel aggregation completed!"
    echo "Excel file: ${OUTPUT_XLSX}"
    echo "=========================================="
    echo ""
done

echo "=========================================="
echo "✅ All Excel aggregations completed!"
echo "=========================================="
