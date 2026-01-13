# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import argparse
from pathlib import Path
from datetime import datetime

import yaml
import torch

from uncond_ts_diff.model_factory import create_model, load_control_model
from uncond_ts_diff.inference import run_inference as run_inference_shared

# Initialize logger at module level
logger = logging.getLogger(__name__)

def main(config, output_dir):
    """Main inference function - runs inference on explicit checkpoint from config"""
    strong_checkpoint = config.get("strong_checkpoint", None)
    if strong_checkpoint is None:
        raise ValueError("strong_checkpoint must be specified in config file")
    
    strong_ckpt_path = Path(strong_checkpoint)
    if not strong_ckpt_path.exists():
        raise FileNotFoundError(f"Strong checkpoint not found: {strong_ckpt_path}")
    
    checkpoint_name = "1st_best" if "1st_best" in strong_ckpt_path.name else \
                     "2nd_best" if "2nd_best" in strong_ckpt_path.name else \
                     "3rd_best" if "3rd_best" in strong_ckpt_path.name else \
                     "4th_best" if "4th_best" in strong_ckpt_path.name else "1st_best"
    
    run_inference_shared(
        config=config,
        experiment_dir=str(strong_ckpt_path.parent),
        output_dir=output_dir,
        create_model_fn=create_model,
        load_control_model_fn=load_control_model,
        logger=logger,
        checkpoints=[(checkpoint_name, strong_ckpt_path)],
    )


if __name__ == "__main__":
    # Setup Logger
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logger.setLevel(logging.INFO)

    # Setup argparse
    parser = argparse.ArgumentParser(description="Run inference on trained TSDiff model")
    parser.add_argument(
        "-c", "--config", type=str, required=True, 
        help="Path to yaml config (same as training config)"
    )
    parser.add_argument(
        "--experiment_dir", type=str, default=None,
        help="[DEPRECATED] Not needed when using explicit strong_checkpoint in config. Kept for backward compatibility."
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="[DEPRECATED] Use --experiment_dir instead. If provided, will use this single checkpoint."
    )
    parser.add_argument(
        "-o", "--out_dir", type=str, default="./inference_results", 
        help="Path to inference results directory"
    )
    parser.add_argument(
        "--timestamp", type=str, default="", 
        help="Timestamp for experiment (if empty, will generate new one)"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device to use (e.g., cuda:0). Overrides config file."
    )
    parser.add_argument(
        "--control_net_checkpoint_base", type=str, default=None,
        help="Base directory for control models. Overrides config file."
    )
    parser.add_argument(
        "--direct_output", action="store_true",
        help="If set, write directly to output_dir without creating inference_tsdiff_<timestamp> subdirectory"
    )
    
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as fp:
        config = yaml.safe_load(fp)
    
    if args.checkpoint is not None:
        logger.warning("--checkpoint is deprecated. Use --experiment_dir instead.")
        config["checkpoint"] = args.checkpoint
    
    # Override with command line arguments
    if args.device is not None:
        config["device"] = args.device
        logger.info(f"Device overridden from command line: {args.device}")
    
    if args.control_net_checkpoint_base is not None:
        config["control_net_checkpoint_base"] = args.control_net_checkpoint_base
        logger.info(f"Control checkpoint base overridden from command line: {args.control_net_checkpoint_base}")
    
    dataset_name = config["dataset"]
    setup = config["setup"]
    timestamp = args.timestamp if args.timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if args.direct_output:
        output_dir = Path(args.out_dir) / dataset_name / setup / "lightning_logs" / "version_0" / "results"
    else:
        use_control_net = config.get("use_control_net", False)
        if use_control_net:
            control_model_type = config.get("control_net_model_type", None)
            if control_model_type is None:
                raise ValueError("control_net_model_type must be specified when use_control_net=True")
            run_name = f"inference_tsdiff_{control_model_type}_{timestamp}"
        else:
            run_name = f"inference_tsdiff_{timestamp}"
    
    output_dir = Path(args.out_dir) / run_name / dataset_name / setup
    
    logger.info(f"🕐 Inference timestamp: {timestamp}")
    
    main(config=config, output_dir=str(output_dir))
