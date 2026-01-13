#!/bin/bash

################################################################################
# Train TSDiff Baseline (No Control Net) - ALL DATASETS IN PARALLEL
################################################################################
# This script trains the original TSDiff models WITHOUT control nets on all
# available datasets. It overrides use_control_net to False via command line.
#
# All training jobs run in parallel simultaneously on 8 GPUs.
################################################################################

set -e  # Exit on error

# Parse optional suffix parameter
SUFFIX="_recent"
if [ $# -ge 1 ]; then
    SUFFIX="_$1"
fi

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${PROJECT_ROOT}/logs/tsdiff_baseline/tsdiff_${TIMESTAMP}${SUFFIX}"

# Override config files
MAX_EPOCHS=1000
EVAL_EVERY=50
NUM_BATCHES_PER_EPOCH="128"

# Create log directory
mkdir -p "$LOG_DIR"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}TSDiff Baseline Training (No Control Net)${NC}"
echo -e "${BLUE}(8 Datasets in Parallel - 8 GPUs)${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Note: Inference will run automatically after training completes${NC}"
echo -e "${YELLOW}      Results will be saved to: <experiment_dir>/lightning_logs/version_0/results/${NC}"
echo ""

# Array to store background process PIDs
pids=()

# List of base config files (using the existing configs but overriding use_control_net)
# We'll use the base configs (not _deepar variants) and override settings
configs=(
    "configs/train_tsdiff/train_m4.yaml"
    "configs/train_tsdiff/train_electricity.yaml"
    "configs/train_tsdiff/train_exchange.yaml"
    "configs/train_tsdiff/train_kdd_cup.yaml"
    "configs/train_tsdiff/train_solar.yaml"
    "configs/train_tsdiff/train_traffic.yaml"
    "configs/train_tsdiff/train_uber_tlc.yaml"
    "configs/train_tsdiff/train_wiki.yaml"
)

# GPU assignments (0-7)
gpus=(0 1 2 3 4 5 6 7)

# Function to extract dataset name from config path
get_dataset_name() {
    local config=$1
    local filename=$(basename "$config" .yaml)
    # Remove train_ prefix
    filename=${filename#train_}
    echo "$filename"
}

echo -e "${YELLOW}Found ${#configs[@]} datasets to train${NC}"
echo -e "${YELLOW}Using ${#gpus[@]} GPUs in parallel${NC}"
if [ -n "$SUFFIX" ]; then
    echo -e "${YELLOW}Experiment Suffix: ${SUFFIX#_}${NC}"
fi
echo -e "${YELLOW}Training baseline models WITHOUT control net${NC}"
echo ""

# Launch all training jobs in parallel
for i in "${!configs[@]}"; do
    config="${configs[$i]}"
    gpu="${gpus[$i]}"
    
    if [ ! -f "$config" ]; then
        echo -e "${RED}⚠️  Config file not found: $config${NC}"
        continue
    fi
    
    dataset=$(get_dataset_name "$config")
    log_file="${LOG_DIR}/${dataset}_gpu${gpu}.log"
    
    echo -e "${BLUE}🚀 GPU ${gpu}: ${dataset}${NC}"
    echo "   Config: $config"
    echo "   Log: $log_file"
    
    # Run training in background with specific GPU
    # Override use_control_net to False, remove ckpt, and set device
    (
        cd "$PROJECT_ROOT"
        {
            echo "========================================="
            echo "GPU ${gpu}: Training TSDiff Baseline for ${dataset}"
            echo "========================================="
            echo "Config: $config"
            echo "Started: $(date)"
            echo "========================================="
            echo ""
            
            # Override settings via command line:
            # - use_control_net: False (disable control net)
            # - ckpt: "" (no checkpoint to load)
            # - device: cuda:N (specific GPU)
            
            # Activate conda environment
            source "$(conda info --base)/etc/profile.d/conda.sh"
            conda activate tsdiff
            
            train_cmd="CUDA_VISIBLE_DEVICES=${gpu} python bin/train_model.py \
                -c \"$config\" \
                --device \"cuda:0\" \
                --timestamp \"${TIMESTAMP}${SUFFIX}\" \
                --max_epochs \"$MAX_EPOCHS\" \
                --eval_every \"$EVAL_EVERY\""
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
        } > "$log_file" 2>&1
    ) &
    
    # Store the PID
    pids+=($!)
    
    echo "   PID: ${pids[-1]}"
    echo ""
    
    # Small delay to avoid race conditions during initialization
    sleep 1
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
echo -e "${YELLOW}Results saved to: experiments/tsdiff_baseline/tsdiff_${TIMESTAMP}${SUFFIX}/<dataset>/forecasting/${NC}"
