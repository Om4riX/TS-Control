#!/bin/bash

################################################################################
# Run Inference on TSDiff with DeepAR Control Nets - ALL DATASETS IN PARALLEL
################################################################################
# This script runs inference on trained TSDiff+DeepAR models for all 8 datasets.
# All inference jobs run in parallel simultaneously on 8 GPUs.
################################################################################

set -e  # Exit on error

# Parse command line arguments
EXPERIMENT_DIR="experiments/tsdiff_with_control/tsdiff_deepar_20251225_232643_strong_control"
OUTPUT_DIR=""
SUFFIX=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --experiment_dir)
            EXPERIMENT_DIR="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --suffix)
            SUFFIX="_$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 --experiment_dir <path> [options]"
            echo ""
            echo "Required:"
            echo "  --experiment_dir: Path to experiment directory (e.g., experiments/tsdiff_with_control/tsdiff_deepar_20251219_205018)"
            echo "                     Inference will automatically find and run on all checkpoints (1st, 2nd, 3rd, 4th)"
            echo ""
            echo "Optional:"
            echo "  --output_dir <path>          : Base output directory for inference results"
            echo "                                 If not provided, defaults to: experiments/tsdiff_with_control_inference/inference_tsdiff_deepar_<timestamp><suffix>/"
            echo "                                 Results will be saved to: <output_dir>/<dataset>/forecasting/lightning_logs/version_0/results/"
            echo "  --suffix <name>              : Suffix for inference experiment directory"
            exit 1
            ;;
    esac
done

# Check that experiment_dir is provided
if [ -z "$EXPERIMENT_DIR" ]; then
    echo "Error: --experiment_dir is required"
    echo "Usage: $0 --experiment_dir <path> [options]"
    echo ""
    echo "Required:"
    echo "  --experiment_dir: Path to experiment directory (e.g., experiments/tsdiff_with_control/tsdiff_deepar_20251219_205018)"
    echo "                     Inference will automatically find and run on all checkpoints (1st, 2nd, 3rd, 4th best)"
    echo "                     Strong model checkpoints are loaded from: <experiment_dir>/<dataset>/forecasting/lightning_logs/version_0/checkpoints/"
    echo ""
    echo "Optional:"
            echo "  --output_dir <path>          : Base output directory for inference results"
            echo "                                 If not provided, defaults to: experiments/tsdiff_with_control_inference/inference_tsdiff_deepar_<timestamp><suffix>/"
            echo "                                 Results will be saved to: <output_dir>/<dataset>/forecasting/lightning_logs/version_0/results/"
            echo "  --suffix <name>              : Suffix for inference experiment directory"
            echo ""
    echo "Example:"
    echo "  $0 --experiment_dir experiments/tsdiff_with_control/tsdiff_deepar_20251219_205018"
    echo "  $0 --experiment_dir experiments/tsdiff_with_control/tsdiff_deepar_20251219_205018 --output_dir /path/to/results"
    exit 1
fi

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${PROJECT_ROOT}/logs/inference/tsdiff_deepar_${TIMESTAMP}${SUFFIX}"

# Track if output_dir was user-provided (export for use in subshells)
USER_PROVIDED_OUTPUT_DIR=false

# Set default output directory if not provided
if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR="${PROJECT_ROOT}/experiments/tsdiff_with_control_inference/inference_tsdiff_deepar_${TIMESTAMP}${SUFFIX}"
    USER_PROVIDED_OUTPUT_DIR=false
else
    # Convert to absolute path if relative
    if [[ "$OUTPUT_DIR" != /* ]]; then
        OUTPUT_DIR="${PROJECT_ROOT}/${OUTPUT_DIR}"
    fi
    USER_PROVIDED_OUTPUT_DIR=true
fi

export USER_PROVIDED_OUTPUT_DIR

# DeepAR control model directory (trained models)
DEEPAR_CONTROL_BASE="${PROJECT_ROOT}/experiments/control_models/deepar_20251214_224635"

# Create log directory
mkdir -p "$LOG_DIR"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}TSDiff+DeepAR Inference${NC}"
echo -e "${BLUE}(8 Datasets in Parallel - 8 GPUs)${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Configuration:${NC}"
echo -e "${YELLOW}  Source Experiment Dir: ${EXPERIMENT_DIR}${NC}"
echo -e "${YELLOW}  Output Dir: ${OUTPUT_DIR}${NC}"
echo -e "${YELLOW}  Note: Inference will automatically run on all checkpoints (1st, 2nd, 3rd, 4th)${NC}"
echo -e "${YELLOW}  Timestamp: ${TIMESTAMP}${SUFFIX}${NC}"
if [ -n "$SUFFIX" ]; then
    echo -e "${YELLOW}  Suffix: ${SUFFIX#_}${NC}"
fi
echo -e "${YELLOW}  DeepAR Control Base: ${DEEPAR_CONTROL_BASE}${NC}"
echo ""
echo -e "${YELLOW}Output Structure:${NC}"
echo -e "${YELLOW}  Results will be saved to:${NC}"
echo -e "${YELLOW}    ${OUTPUT_DIR}/<dataset>/forecasting/lightning_logs/version_0/results/${NC}"
echo -e "${YELLOW}  Files created per dataset:${NC}"
echo -e "${YELLOW}    - inference_config.yaml${NC}"
echo -e "${YELLOW}    - 1st_best_crps<value>.yaml${NC}"
echo -e "${YELLOW}    - 2nd_best_crps<value>.yaml${NC}"
echo -e "${YELLOW}    - 3rd_best_crps<value>.yaml${NC}"
echo -e "${YELLOW}    - 4th_best_crps<value>.yaml${NC}"
echo ""

# Array to store background process PIDs
pids=()

# List of config files
configs=(
    "configs/train_tsdiff/train_m4.yaml"
    "configs/train_tsdiff/train_electricity.yaml"
    "configs/train_tsdiff/train_exchange.yaml"
    "configs/train_tsdiff/train_kdd_cup.yaml"
    "configs/train_tsdiff/train_solar.yaml"
    # "configs/train_tsdiff/train_traffic.yaml"
    "configs/train_tsdiff/train_uber_tlc.yaml"
    # "configs/train_tsdiff/train_wiki.yaml"
)

# GPU assignments (0-7)
gpus=(0 1 3 4 5 6)

# Function to extract dataset name from config file
get_dataset_name() {
    local config=$1
    local dataset=$(grep "^dataset:" "${PROJECT_ROOT}/$config" | awk '{print $2}')
    echo "$dataset"
}

echo -e "${YELLOW}Found ${#configs[@]} datasets for inference${NC}"
echo -e "${YELLOW}Using ${#gpus[@]} GPUs in parallel${NC}"
echo ""

# Verify experiment directory exists
if [ ! -d "$EXPERIMENT_DIR" ]; then
    echo -e "${RED}Error: Experiment directory not found: ${EXPERIMENT_DIR}${NC}"
    exit 1
fi

# Launch all inference jobs in parallel
for i in "${!configs[@]}"; do
    config="${configs[$i]}"
    gpu="${gpus[$i]}"
    
    if [ ! -f "${PROJECT_ROOT}/$config" ]; then
        echo -e "${RED}⚠️  Config file not found: ${PROJECT_ROOT}/$config${NC}"
        continue
    fi
    
    dataset=$(get_dataset_name "$config")
    
    # Construct experiment directory path for this dataset
    experiment_path="${EXPERIMENT_DIR}/${dataset}/forecasting/lightning_logs/version_0"
    
    if [ ! -d "$experiment_path" ]; then
        echo -e "${RED}⚠️  Experiment directory not found for ${dataset}: ${experiment_path}${NC}"
        echo ""
        continue
    fi
    
    log_file="${LOG_DIR}/${dataset}_gpu${gpu}.log"
    
    echo -e "${BLUE}🚀 GPU ${gpu}: ${dataset}${NC}"
    echo "   Config: $config"
    echo "   Experiment Dir: $experiment_path"
    echo "   Log: $log_file"
    
    # Run inference in background with specific GPU
    (
        cd "$PROJECT_ROOT"
        {
            echo "========================================="
            echo "GPU ${gpu}: Inference TSDiff+DeepAR for ${dataset}"
            echo "========================================="
            echo "Config: ${PROJECT_ROOT}/$config"
            echo "Experiment Dir: $experiment_path"
            echo "Started: $(date)"
            echo "========================================="
            echo ""
            echo "Note: Inference will run on all available checkpoints (1st, 2nd, 3rd, 4th)"
            echo ""
            
            # Activate conda environment
            source "$(conda info --base)/etc/profile.d/conda.sh"
            conda activate tsdiff-rambo3
            
            # Create temporary config with updated paths
            temp_config=$(mktemp)
            
            # Copy original config and update paths
            awk -v ctrl_base="${DEEPAR_CONTROL_BASE}" \
                -v device="cuda:0" \
                '{
                    if (/^control_net_checkpoint_base:/) {
                        print "control_net_checkpoint_base: " ctrl_base
                    } else if (/^device:/) {
                        print "device: " device
                    } else {
                        print
                    }
                }' "${PROJECT_ROOT}/$config" > "$temp_config"
            
            # Build inference command with all optional arguments
            # When output_dir is provided, use --direct_output to write directly to output_dir
            # Final location: <output_dir>/<dataset>/forecasting/lightning_logs/version_0/results/
            inference_cmd="CUDA_VISIBLE_DEVICES=${gpu} python bin/inference_model.py \
                -c \"$temp_config\" \
                --experiment_dir \"$experiment_path\" \
                --timestamp \"${TIMESTAMP}${SUFFIX}\" \
                --device \"cuda:0\" \
                -o \"${OUTPUT_DIR}\""
            
            if [ "$USER_PROVIDED_OUTPUT_DIR" = true ]; then
                inference_cmd="$inference_cmd --direct_output"
            fi
            
            # Run inference - will automatically find and run on all checkpoints
            if eval "$inference_cmd"; then
                # When --direct_output is used, files are already written to the correct location
                # When not used, move files from inference_tsdiff_deepar_<timestamp> to final location
                if [ "$USER_PROVIDED_OUTPUT_DIR" != true ]; then
                    # Inference created: <output_dir>/inference_tsdiff_deepar_<timestamp>/<dataset>/forecasting/
                    # Move to: <output_dir>/<dataset>/forecasting/lightning_logs/version_0/results/
                    inference_result_dir="${OUTPUT_DIR}/inference_tsdiff_deepar_${TIMESTAMP}${SUFFIX}/${dataset}/forecasting"
                    target_dir="${OUTPUT_DIR}/${dataset}/forecasting/lightning_logs/version_0/results"
                    
                    if [ -d "$inference_result_dir" ]; then
                        # Create target directory (safe: won't delete existing, parents=True, exist_ok=True)
                        mkdir -p "$target_dir"
                        
                        # Move files, but skip if target already exists (preserve existing files)
                        echo "Moving results from $inference_result_dir to $target_dir"
                        for file in "${inference_result_dir}"/*; do
                            if [ -f "$file" ]; then
                                filename=$(basename "$file")
                                target_file="${target_dir}/${filename}"
                                if [ -f "$target_file" ]; then
                                    echo "  Skipping existing file: $filename (preserving existing)"
                                else
                                    mv "$file" "$target_file" 2>/dev/null || true
                                fi
                            fi
                        done
                    fi
                fi
                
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
echo -e "${GREEN}All ${#pids[@]} inference jobs launched!${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Monitor progress with:${NC}"
echo "  tail -f $LOG_DIR/<dataset>_gpu<N>.log"
echo ""
echo -e "${YELLOW}Available log files:${NC}"
for i in "${!configs[@]}"; do
    dataset=$(get_dataset_name "${configs[$i]}")
    log_file="${LOG_DIR}/${dataset}_gpu${gpus[$i]}.log"
    if [ -f "$log_file" ]; then
        echo "  - $log_file"
    fi
done
echo ""

# Wait for all background jobs and track their status
echo -e "${BLUE}Waiting for all inference jobs to complete...${NC}"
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
echo -e "${BLUE}Inference Summary${NC}"
echo -e "${BLUE}==========================================${NC}"
echo -e "${GREEN}Successful: ${#successful_jobs[@]}/${#pids[@]}${NC}"
if [ ${#successful_jobs[@]} -gt 0 ]; then
    for job in "${successful_jobs[@]}"; do
        echo -e "  ${GREEN}✅ $job${NC}"
    done
fi

if [ ${#failed_jobs[@]} -gt 0 ]; then
    echo ""
    echo -e "${RED}Failed: ${#failed_jobs[@]}/${#pids[@]}${NC}"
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
echo -e "${GREEN}🎉 All inference jobs completed successfully!${NC}"
echo -e "${GREEN}==========================================${NC}"
echo ""
echo -e "${YELLOW}Results saved to: ${OUTPUT_DIR}/<dataset>/forecasting/lightning_logs/version_0/results/${NC}"
echo -e "${YELLOW}Note: Each dataset will have results for all available checkpoints (1st, 2nd, 3rd, 4th)${NC}"
echo -e "${YELLOW}      Results files: inference_config.yaml, 1st_best_crps<value>.yaml, 2nd_best_crps<value>.yaml, etc.${NC}"
echo -e "${YELLOW}Logs saved to: ${LOG_DIR}${NC}"
