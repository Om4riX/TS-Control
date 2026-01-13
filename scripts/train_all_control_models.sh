#!/bin/bash

################################################################################
# Train Control Models (DeepAR/TFT) - ALL DATASETS IN PARALLEL
################################################################################
# Usage: ./train_all_control_models.sh [deepar|tft] [suffix]
################################################################################

set -e

# Parse model type argument
MODEL_TYPE="${1:-tft}"
if [[ "$MODEL_TYPE" != "deepar" && "$MODEL_TYPE" != "tft" ]]; then
    echo "Error: Invalid model type. Use 'deepar' or 'tft'"
    echo "Usage: $0 [deepar|tft] [suffix]"
    exit 1
fi

# Parse optional suffix parameter
SUFFIX="_[0.1,0.25,0.5,0.75,0.9]_15epochs"
if [ $# -ge 2 ]; then
    SUFFIX="_$2"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${PROJECT_ROOT}/logs/control_models/${MODEL_TYPE}_${TIMESTAMP}${SUFFIX}"
OUTPUT_DIR="${PROJECT_ROOT}/experiments/control_models/${MODEL_TYPE}_${TIMESTAMP}${SUFFIX}"

# Model-specific hyperparameters
if [ "$MODEL_TYPE" = "deepar" ]; then
    MAX_EPOCHS=100
    BATCH_SIZE=32
    NUM_BATCHES_PER_EPOCH=100
    LR="1.e-3"
    NUM_LAYERS=2
    HIDDEN_SIZE=40
    DROPOUT_RATE=0.1
    NUM_PARALLEL_SAMPLES=100
    PATIENCE=200
else  # tft
    MAX_EPOCHS=15
    BATCH_SIZE=32
    NUM_BATCHES_PER_EPOCH=100
    LR="1.e-3"
    HIDDEN_SIZE=160
    DROPOUT_RATE=0.1
    NUM_PARALLEL_SAMPLES=100
    PATIENCE=200
fi

mkdir -p "$LOG_DIR"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}${MODEL_TYPE^^} Control Model Training${NC}"
echo -e "${BLUE}(8 Datasets in Parallel - 8 GPUs)${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Hyperparameters:${NC}"
echo -e "${YELLOW}  Max Epochs: ${MAX_EPOCHS}${NC}"
echo -e "${YELLOW}  Learning Rate: ${LR}${NC}"
echo -e "${YELLOW}  Batch Size: ${BATCH_SIZE}${NC}"
if [ "$MODEL_TYPE" = "deepar" ]; then
    echo -e "${YELLOW}  Num Layers: ${NUM_LAYERS}${NC}"
    echo -e "${YELLOW}  Hidden Size: ${HIDDEN_SIZE}${NC}"
else
    echo -e "${YELLOW}  Hidden Size: ${HIDDEN_SIZE}${NC}"
fi
echo ""

pids=()

# Dataset configurations - map dataset names to GPU assignments
declare -A dataset_gpus
dataset_gpus=(
    ["m4_hourly"]="0"
    ["electricity_nips"]="1"
    ["exchange_rate_nips"]="2"
    ["kdd_cup_2018_without_missing"]="3"
    ["solar_nips"]="4"
    ["traffic_nips"]="5"
    ["uber_tlc_hourly"]="6"
    ["wiki2000_nips"]="7"
)

echo -e "${YELLOW}Found ${#dataset_gpus[@]} datasets to train${NC}"
if [ -n "$SUFFIX" ]; then
    echo -e "${YELLOW}Experiment Suffix: ${SUFFIX#_}${NC}"
fi
echo -e "${YELLOW}Output: ${OUTPUT_DIR}/<dataset>/forecasting/${MODEL_TYPE}_checkpoint/${NC}"
echo ""

for dataset in "${!dataset_gpus[@]}"; do
    gpu="${dataset_gpus[$dataset]}"
    
    # Map dataset name to config file name
    case "$dataset" in
        "m4_hourly")
            config_name="m4"
            ;;
        "electricity_nips")
            config_name="electricity"
            ;;
        "exchange_rate_nips")
            config_name="exchange"
            ;;
        "kdd_cup_2018_without_missing")
            config_name="kdd_cup"
            ;;
        "solar_nips")
            config_name="solar"
            ;;
        "traffic_nips")
            config_name="traffic"
            ;;
        "uber_tlc_hourly")
            config_name="uber_tlc"
            ;;
        "wiki2000_nips")
            config_name="wiki"
            ;;
        *)
            echo -e "${RED}❌ Unknown dataset: $dataset${NC}"
            continue
            ;;
    esac
    
    config_file="${PROJECT_ROOT}/configs/train_tsdiff/train_${config_name}.yaml"
    
    if [ ! -f "$config_file" ]; then
        echo -e "${RED}❌ Config file not found: $config_file${NC}"
        continue
    fi
    
    # Extract parameters from YAML
    freq=$(grep "^freq:" "$config_file" | awk '{print $2}')
    context_length=$(grep "^context_length:" "$config_file" | awk '{print $2}')
    prediction_length=$(grep "^prediction_length:" "$config_file" | awk '{print $2}')
    
    log_file="${LOG_DIR}/${dataset}_gpu${gpu}.log"
    
    echo -e "${BLUE}🚀 GPU ${gpu}: ${dataset}${NC}"
    echo "   Freq: $freq, Context: $context_length, Pred: $prediction_length"
    echo "   Log: $log_file"
    
    (
        cd "$PROJECT_ROOT"
        {
            source "$(conda info --base)/etc/profile.d/conda.sh"
            conda activate tsdiff
            
            # Create temporary config
            temp_config=$(mktemp)
            
            if [ "$MODEL_TYPE" = "deepar" ]; then
                cat > "$temp_config" <<EOF
dataset: ${dataset}
freq: ${freq}
context_length: ${context_length}
prediction_length: ${prediction_length}
setup: forecasting
normalization: mean
use_validation_set: true
max_epochs: ${MAX_EPOCHS}
batch_size: ${BATCH_SIZE}
num_batches_per_epoch: ${NUM_BATCHES_PER_EPOCH}
lr: ${LR}
num_layers: ${NUM_LAYERS}
hidden_size: ${HIDDEN_SIZE}
dropout_rate: ${DROPOUT_RATE}
num_parallel_samples: ${NUM_PARALLEL_SAMPLES}
patience: ${PATIENCE}
EOF
            else  # tft
                cat > "$temp_config" <<EOF
dataset: ${dataset}
freq: ${freq}
context_length: ${context_length}
prediction_length: ${prediction_length}
setup: forecasting
normalization: mean
use_validation_set: true
max_epochs: ${MAX_EPOCHS}
lr: ${LR}
control_quantiles: [0.25, 0.5, 0.75]
EOF
            fi
            
            echo "Training ${MODEL_TYPE^^} for ${dataset}..."
            python bin/train_${MODEL_TYPE}.py \
                -c "$temp_config" \
                -o "${OUTPUT_DIR}" \
                --gpu ${gpu}
            
            rm -f "$temp_config"
            
            exit_code=$?
            if [ $exit_code -eq 0 ]; then
                echo -e "${GREEN}✅ ${dataset} completed successfully${NC}"
            else
                echo -e "${RED}❌ ${dataset} failed with exit code ${exit_code}${NC}"
            fi
        } > "$log_file" 2>&1
    ) &
    
    pids+=($!)
    echo ""
    
    sleep 2
done

echo -e "${YELLOW}All training jobs launched. Waiting for completion...${NC}"
echo -e "${YELLOW}Monitor logs in: ${LOG_DIR}${NC}"
echo ""

failed_jobs=()
successful_jobs=()

for i in "${!pids[@]}"; do
    pid=${pids[$i]}
    
    if wait $pid; then
        successful_jobs+=("Job $((i+1))")
    else
        failed_jobs+=("Job $((i+1))")
    fi
done

echo ""
echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}Training Summary${NC}"
echo -e "${BLUE}==========================================${NC}"
echo -e "${GREEN}Successful: ${#successful_jobs[@]}/${#dataset_gpus[@]}${NC}"
if [ ${#successful_jobs[@]} -gt 0 ]; then
    for job in "${successful_jobs[@]}"; do
        echo -e "  ${GREEN}✅ $job${NC}"
    done
fi

if [ ${#failed_jobs[@]} -gt 0 ]; then
    echo ""
    echo -e "${RED}Failed: ${#failed_jobs[@]}/${#dataset_gpus[@]}${NC}"
    for job in "${failed_jobs[@]}"; do
        echo -e "  ${RED}❌ $job${NC}"
    done
fi

echo ""
echo -e "${BLUE}Models saved to:${NC}"
echo -e "  ${OUTPUT_DIR}/<dataset>/forecasting/${MODEL_TYPE}_checkpoint/"
echo ""

if [ ${#failed_jobs[@]} -eq 0 ]; then
    echo -e "${GREEN}🎉 All training jobs completed successfully!${NC}"
    echo ""
    echo -e "${YELLOW}To use these models with TSDiff, update your configs:${NC}"
    echo -e "  control_net_model_type: ${MODEL_TYPE}"
    echo -e "  control_net_checkpoint_base: ${OUTPUT_DIR}"
    exit 0
else
    echo -e "${RED}⚠️  Some training jobs failed. Check logs in ${LOG_DIR}${NC}"
    exit 1
fi
