#!/bin/bash

################################################################################
# Train TSDiff with Control Nets (TFT/DeepAR) - ALL DATASETS IN PARALLEL
################################################################################
# This script trains TSDiff models with control nets (TFT or DeepAR) on all datasets.
# The control model type is determined from each config file's control_net_model_type.
# All training jobs run in parallel simultaneously on multiple GPUs.
################################################################################

set -e  # Exit on error

# Parse optional suffix parameter
SUFFIX="_control20_quantiles_[0.1,0.5,0.9]_tft"
if [ $# -ge 1 ]; then
    SUFFIX="_$1"
fi

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S) # Change to: $(date +%Y%m%d_%H%M%S) For current timestamp
LOG_DIR="${PROJECT_ROOT}/logs/tsdiff_with_control/tsdiff_${TIMESTAMP}${SUFFIX}" # Change timestamp to add to existing experiment directory

# Override config files
MAX_EPOCHS=1000
EVAL_EVERY=50
NUM_BATCHES_PER_EPOCH=128
ZERO_CONV_KERNEL_SIZE=1  # Set to 1 (default), 3, 5, etc. for different kernel sizes

# Control model directories (trained models)
DEEPAR_CONTROL_BASE="${PROJECT_ROOT}/experiments/control_models/deepar_20260107_151953_20epochs"
TFT_CONTROL_BASE="${PROJECT_ROOT}/experiments/control_models/tft_20260111_132412_[0.1,0.25,0.5,0.75,0.9]_20epochs"

# Create log directory
mkdir -p "$LOG_DIR"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}TSDiff with Control Nets (TFT/DeepAR)${NC}"
echo -e "${BLUE}(All Datasets in Parallel)${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Note: Inference will run automatically after training completes${NC}"
echo -e "${YELLOW}      Results will be saved to: <experiment_dir>/lightning_logs/version_0/results/${NC}"
echo ""
echo -e "${YELLOW}Hyperparameters:${NC}"
echo -e "${YELLOW}  Max Epochs: ${MAX_EPOCHS}${NC}"
echo -e "${YELLOW}  Eval Every: ${EVAL_EVERY}${NC}"
if [ -n "$NUM_BATCHES_PER_EPOCH" ]; then
    echo -e "${YELLOW}  Num Batches Per Epoch: ${NUM_BATCHES_PER_EPOCH}${NC}"
fi
echo -e "${YELLOW}  Zero Conv Kernel Size: ${ZERO_CONV_KERNEL_SIZE}x${ZERO_CONV_KERNEL_SIZE}${NC}"
echo ""

# Array to store background process PIDs
pids=()

# List of config files (control model type determined from each config)
configs=(
    "configs/train_tsdiff/train_electricity_control.yaml"
    "configs/train_tsdiff/train_exchange_control.yaml"
    "configs/train_tsdiff/train_kdd_cup_control.yaml"
    "configs/train_tsdiff/train_m4_control.yaml"
    "configs/train_tsdiff/train_solar_control.yaml"
    "configs/train_tsdiff/train_traffic_control.yaml"
    "configs/train_tsdiff/train_uber_tlc_control.yaml"
    "configs/train_tsdiff/train_wiki_control.yaml"
)

# GPU assignments (0-7) 0, 1, 3, 4, 5, 6, 7
gpus=(0 1 2 3 4 5 6 7)

# Function to extract dataset name from config file
get_dataset_name() {
    local config=$1
    # Read the dataset field from the YAML config
    local dataset=$(grep "^dataset:" "${PROJECT_ROOT}/$config" | awk '{print $2}')
    echo "$dataset"
}

# Function to extract control_net_model_type from config file
get_control_model_type() {
    local config=$1
    # Read the control_net_model_type field from the YAML config
    local model_type=$(grep "^control_net_model_type:" "${PROJECT_ROOT}/$config" | awk '{print $2}')
    echo "$model_type"
}

echo -e "${YELLOW}Found ${#configs[@]} datasets to train${NC}"
echo -e "${YELLOW}Using ${#gpus[@]} GPUs in parallel${NC}"
if [ -n "$SUFFIX" ]; then
    echo -e "${YELLOW}Experiment Suffix: ${SUFFIX#_}${NC}"
fi
echo -e "${YELLOW}DeepAR Control Base: ${DEEPAR_CONTROL_BASE}${NC}"
echo -e "${YELLOW}TFT Control Base: ${TFT_CONTROL_BASE}${NC}"
echo -e "${YELLOW}Output: experiments/tsdiff_with_control/tsdiff_${TIMESTAMP}${SUFFIX}/<dataset>/forecasting/${NC}"
echo ""

# Launch all training jobs in parallel
for i in "${!configs[@]}"; do
    config="${configs[$i]}"
    gpu="${gpus[$i]}"
    
    if [ ! -f "${PROJECT_ROOT}/$config" ]; then
        echo -e "${RED}⚠️  Config file not found: ${PROJECT_ROOT}/$config${NC}"
        continue
    fi
    
    dataset=$(get_dataset_name "$config")
    control_model_type=$(get_control_model_type "$config")
    
    # Determine control base path based on model type
    if [ "$control_model_type" = "tft" ]; then
        CONTROL_BASE="${TFT_CONTROL_BASE}"
    elif [ "$control_model_type" = "deepar" ]; then
        CONTROL_BASE="${DEEPAR_CONTROL_BASE}"
    else
        echo -e "${RED}⚠️  Unknown control_net_model_type: ${control_model_type}${NC}"
        continue
    fi
    
    log_file="${LOG_DIR}/${dataset}_gpu${gpu}.log"
    
    echo -e "${BLUE}🚀 GPU ${gpu}: ${dataset}${NC}"
    echo "   Config: $config"
    echo "   Control Model Type: ${control_model_type}"
    echo "   Control Base: ${CONTROL_BASE}"
    echo "   Log: $log_file"
    
    # Run training in background with specific GPU
    (
        cd "$PROJECT_ROOT"
        {
            echo "========================================="
            echo "GPU ${gpu}: Training TSDiff+${control_model_type^^} for ${dataset}"
            echo "========================================="
            echo "Config: ${PROJECT_ROOT}/$config"
            echo "Started: $(date)"
            echo "========================================="
            echo ""
            
            # Activate conda environment
            source "$(conda info --base)/etc/profile.d/conda.sh"
            conda activate tsdiff
            
            # Create temporary config with updated paths
            temp_config=$(mktemp)
            
            # Copy original config and update paths
            awk -v ctrl_base="${CONTROL_BASE}" \
                -v device="cuda:0" \
                -v kernel_size="${ZERO_CONV_KERNEL_SIZE}" \
                '{
                    if (/^control_net_checkpoint_base:/) {
                        print "control_net_checkpoint_base: " ctrl_base
                    } else if (/^device:/) {
                        print "device: " device
                    } else {
                        print
                    }
                }
                END {
                    if (kernel_size != "1") {
                        print "zero_conv_kernel_size: " kernel_size
                    }
                }' "${PROJECT_ROOT}/$config" > "$temp_config"
            
            # Train TSDiff with control net
            # Let train_model.py create the proper structure: experiments/tsdiff_with_control/tsdiff_{timestamp}{suffix}/...
            train_cmd="CUDA_VISIBLE_DEVICES=${gpu} python bin/train_model.py -c \"$temp_config\" --timestamp \"${TIMESTAMP}${SUFFIX}\" --max_epochs \"$MAX_EPOCHS\" --eval_every \"$EVAL_EVERY\""
            if [ -n "$NUM_BATCHES_PER_EPOCH" ]; then
                train_cmd="$train_cmd --num_batches_per_epoch \"$NUM_BATCHES_PER_EPOCH\""
            fi
            if eval "$train_cmd"; then
                echo ""
                echo "========================================="
                echo "✅ SUCCESS: ${dataset}"
                echo "Finished: $(date)"
                echo "========================================="
            else
                echo ""
                echo "========================================="
                echo "❌ FAILED: ${dataset}"
                echo "Finished: $(date)"
                echo "========================================="
                exit 1
            fi
            
            rm -f "$temp_config"
        } > "$log_file" 2>&1
    ) &
    
    # Store the PID
    pids+=($!)
    
    echo "   PID: ${pids[-1]}"
    echo ""
    
    # Small delay to avoid race conditions during initialization
    sleep 2
done

echo -e "${BLUE}==========================================${NC}"
echo -e "${GREEN}All ${#pids[@]} training jobs launched!${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Monitor progress with:${NC}"
echo "  tail -f $LOG_DIR/<dataset>_gpu<N>.log"
echo ""
echo -e "${YELLOW}Available log files:${NC}"
for i in "${!configs[@]}"; do
    dataset=$(get_dataset_name "${configs[$i]}")
    echo "  - $LOG_DIR/${dataset}_gpu${gpus[$i]}.log"
done
echo ""

# Wait for all background jobs and track their status
echo -e "${BLUE}Waiting for all training jobs to complete...${NC}"
echo ""

failed_jobs=()
successful_jobs=()

for i in "${!pids[@]}"; do
    pid=${pids[$i]}
    dataset=$(get_dataset_name "${configs[$i]}")
    
    if wait $pid; then
        echo -e "${GREEN}✅ ${dataset} completed successfully${NC}"
        successful_jobs+=("$dataset")
    else
        echo -e "${RED}❌ ${dataset} failed${NC}"
        failed_jobs+=("$dataset")
    fi
done

echo ""
echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}Training Summary${NC}"
echo -e "${BLUE}==========================================${NC}"
echo -e "${GREEN}Successful: ${#successful_jobs[@]}/${#configs[@]}${NC}"
if [ ${#successful_jobs[@]} -gt 0 ]; then
    for job in "${successful_jobs[@]}"; do
        echo -e "  ${GREEN}✅ $job${NC}"
    done
fi

if [ ${#failed_jobs[@]} -gt 0 ]; then
    echo ""
    echo -e "${RED}Failed: ${#failed_jobs[@]}/${#configs[@]}${NC}"
    for job in "${failed_jobs[@]}"; do
        echo -e "  ${RED}❌ $job${NC}"
    done
    echo ""
    echo -e "${RED}Check logs for details:${NC}"
    for job in "${failed_jobs[@]}"; do
        echo "  tail -f $LOG_DIR/${job}_gpu*.log"
    done
    exit 1
fi

echo ""
echo -e "${GREEN}==========================================${NC}"
echo -e "${GREEN}🎉 All training jobs completed successfully!${NC}"
echo -e "${GREEN}==========================================${NC}"
echo ""
echo -e "${YELLOW}Results saved to: experiments/tsdiff_with_control/tsdiff_${TIMESTAMP}${SUFFIX}/<dataset>/forecasting/${NC}"
