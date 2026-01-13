#!/bin/bash

declare -a TOPIC_CONFIGS=(
    "Historians/Historical Topics: Historical Research, Historical Stories, Historical Figures|71"
    "Academic discussions, including higher education, academic work, academic discourse, etc. (mainly aimed at academic groups)|352"
    "Environmental/climate/sustainable development issues (such as climate change, emissions, energy, etc.)|190"
)

declare -a MODELS=(
    "gpt-4"
    "deepseek-chat"
)

echo "=========================================="
echo "Batch Experiment Runner"
echo "=========================================="
echo "Topic configurations: ${#TOPIC_CONFIGS[@]}"
echo "Models: ${#MODELS[@]}"
echo "Total combinations: $((${#TOPIC_CONFIGS[@]} * ${#MODELS[@]}))"
echo "=========================================="
echo ""

COUNTER=0
TOTAL=$((${#TOPIC_CONFIGS[@]} * ${#MODELS[@]}))

for TOPIC_CONFIG in "${TOPIC_CONFIGS[@]}"; do
    TOPIC=$(echo "$TOPIC_CONFIG" | cut -d'|' -f1)
    TOTAL_TARGET=$(echo "$TOPIC_CONFIG" | cut -d'|' -f2)
    
    for MODEL in "${MODELS[@]}"; do
        COUNTER=$((COUNTER + 1))
        
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "[${COUNTER}/${TOTAL}] Running: Topic + ${MODEL}"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "Topic: ${TOPIC}"
        echo "Total Target: ${TOTAL_TARGET}"
        echo "Model: ${MODEL}"
        echo ""
        
        python generate_agents.py --topic "${TOPIC}" --total_target ${TOTAL_TARGET} --model "${MODEL}"
        
        if [ $? -eq 0 ]; then
            echo "✅ Combination [${COUNTER}/${TOTAL}] completed successfully"
        else
            echo "❌ Combination [${COUNTER}/${TOTAL}] failed"
        fi
        
        echo ""
        echo "Waiting 5 seconds before next combination..."
        sleep 5
    done
done

echo ""
echo "=========================================="
echo "🎉 All batch experiments completed!"
echo "Total combinations run: ${COUNTER}"
echo "=========================================="

