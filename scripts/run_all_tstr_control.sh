#!/bin/bash

################################################################################
# Run TSTR Experiments on TSDiff with Control Net - ALL DATASETS IN PARALLEL
################################################################################
# This script runs TSTR (Train on Synthetic, Test on Real) experiments on
# trained TSDiff models with ControlNet for all 8 datasets.
# All TSTR jobs run in parallel simultaneously on 8 GPUs.
################################################################################

set -e  # Exit on error

# Parse command line arguments
OUTPUT_DIR=""
SUFFIX="_3"

while [[ $# -gt 0 ]]; do
    case $1 in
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
            echo "Usage: $0 [options]"
            echo ""
            echo "Optional:"
            echo "  --output_dir <path>          : Base output directory for TSTR results"
            echo "                                 If not provided, defaults to: results/tstr_control_<timestamp><suffix>/"
            echo "                                 Results will be saved to: <output_dir>/<dataset>/tstr_log-<index>/"
            echo "  --suffix <name>              : Suffix for TSTR experiment directory"
            exit 1
            ;;
    esac
done

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${PROJECT_ROOT}/logs/tstr/control_${TIMESTAMP}${SUFFIX}"

# Track if output_dir was user-provided (export for use in subshells)
USER_PROVIDED_OUTPUT_DIR=false

# Set default output directory if not provided
if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR="${PROJECT_ROOT}/results/tstr_control_${TIMESTAMP}${SUFFIX}"
    USER_PROVIDED_OUTPUT_DIR=false
else
    # Convert to absolute path if relative
    if [[ "$OUTPUT_DIR" != /* ]]; then
        OUTPUT_DIR="${PROJECT_ROOT}/${OUTPUT_DIR}"
    fi
    USER_PROVIDED_OUTPUT_DIR=true
fi

export USER_PROVIDED_OUTPUT_DIR

# Create log directory
mkdir -p "$LOG_DIR"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}TSTR Experiments - TSDiff with Control Net${NC}"
echo -e "${BLUE}(8 Datasets in Parallel - 8 GPUs)${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Configuration:${NC}"
echo -e "${YELLOW}  Output Dir: ${OUTPUT_DIR}${NC}"
echo -e "${YELLOW}  Timestamp: ${TIMESTAMP}${SUFFIX}${NC}"
if [ -n "$SUFFIX" ]; then
    echo -e "${YELLOW}  Suffix: ${SUFFIX#_}${NC}"
fi
echo ""
echo -e "${YELLOW}Output Structure:${NC}"
echo -e "${YELLOW}  Results will be saved to:${NC}"
echo -e "${YELLOW}    ${OUTPUT_DIR}/<dataset>/tstr_log-<index>/${NC}"
echo ""

# Array to store background process PIDs
pids=()

# List of TSTR config files (with _control suffix)
configs=(
    "configs/tstr/m4_hourly_control.yaml"
    "configs/tstr/electricity_nips_control.yaml"
    "configs/tstr/exchange_rate_nips_control.yaml"
    "configs/tstr/kdd_cup_2018_control.yaml"
    "configs/tstr/solar_nips_control.yaml"
    "configs/tstr/traffic_nips_control.yaml"
    "configs/tstr/uber_tlc_hourly_control.yaml"
    "configs/tstr/wiki2000_nips_control.yaml"
)

# GPU assignments (0-7)
gpus=(0 1 2 3 4 5 6 7)

# Function to extract dataset name from config file
get_dataset_name() {
    local config=$1
    local dataset=$(grep "^dataset:" "${PROJECT_ROOT}/$config" | awk '{print $2}')
    echo "$dataset"
}

echo -e "${YELLOW}Found ${#configs[@]} datasets for TSTR experiments${NC}"
echo -e "${YELLOW}Using ${#gpus[@]} GPUs in parallel${NC}"
echo ""

# Launch all TSTR jobs in parallel
for i in "${!configs[@]}"; do
    config="${configs[$i]}"
    gpu="${gpus[$i]}"
    
    if [ ! -f "${PROJECT_ROOT}/$config" ]; then
        echo -e "${RED}⚠️  Config file not found: ${PROJECT_ROOT}/$config${NC}"
        continue
    fi
    
    dataset=$(get_dataset_name "$config")
    
    log_file="${LOG_DIR}/${dataset}_gpu${gpu}.log"
    
    echo -e "${BLUE}🚀 GPU ${gpu}: ${dataset}${NC}"
    echo "   Config: $config"
    echo "   Log: $log_file"
    
    # Run TSTR experiment in background with specific GPU
    (
        cd "$PROJECT_ROOT"
        {
            echo "========================================="
            echo "GPU ${gpu}: TSTR Experiment for ${dataset} (Control Net)"
            echo "========================================="
            echo "Config: ${PROJECT_ROOT}/$config"
            echo "Started: $(date)"
            echo "========================================="
            echo ""
            
            # Activate conda environment
            source "$(conda info --base)/etc/profile.d/conda.sh"
            conda activate tsdiff
            
            # Create temporary config with updated device
            temp_config=$(mktemp)
            
            # Copy original config and update device
            awk -v device="cuda:0" \
                '{
                    if (/^device:/) {
                        print "device: " device
                    } else {
                        print
                    }
                }' "${PROJECT_ROOT}/$config" > "$temp_config"
            
            # Build TSTR command
            # Each dataset gets its own subdirectory: <output_dir>/<dataset>/tstr_log-<index>/
            dataset_output_dir="${OUTPUT_DIR}/${dataset}"
            tstr_cmd="CUDA_VISIBLE_DEVICES=${gpu} python bin/tstr_experiment.py \
                -c \"$temp_config\" \
                --out_dir \"${dataset_output_dir}\""
            
            # Run TSTR experiment
            if eval "$tstr_cmd"; then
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
echo -e "${GREEN}All ${#pids[@]} TSTR jobs launched!${NC}"
echo -e "${BLUE}==========================================${NC}"
echo ""
echo -e "${YELLOW}Monitoring progress...${NC}"
echo -e "${YELLOW}Log files: ${LOG_DIR}${NC}"
echo ""

# Wait for all background jobs to complete
failed=0
for pid in "${pids[@]}"; do
    if wait "$pid"; then
        echo -e "${GREEN}✅ Job ${pid} completed successfully${NC}"
    else
        echo -e "${RED}❌ Job ${pid} failed${NC}"
        failed=$((failed + 1))
    fi
done

echo ""
echo -e "${BLUE}==========================================${NC}"
if [ $failed -eq 0 ]; then
    echo -e "${GREEN}✅ All TSTR experiments completed successfully!${NC}"
    echo -e "${GREEN}Results saved to: ${OUTPUT_DIR}${NC}"
else
    echo -e "${RED}❌ ${failed} TSTR experiment(s) failed${NC}"
    echo -e "${YELLOW}Check log files in: ${LOG_DIR}${NC}"
fi
echo -e "${BLUE}==========================================${NC}"

exit $failed
