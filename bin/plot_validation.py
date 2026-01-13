# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import argparse
from pathlib import Path

import yaml
import torch

from uncond_ts_diff.dataset import get_gts_dataset
from uncond_ts_diff.model_factory import create_model, load_control_model
from uncond_ts_diff.sampler import DDPMGuidance
from uncond_ts_diff.utils import (
    create_transforms,
    generate_validation_plots,
)

guidance_map = {"ddpm": DDPMGuidance}

logger = logging.getLogger(__name__)




def main(config, checkpoint_path, plots_dir, num_plots=5, seed=42):
    """Generate validation plots for a checkpoint"""
    import numpy as np
    
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    logger.info(f"🌱 Random seed set to {seed} for reproducibility")
    
    dataset_name = config["dataset"]
    freq = config["freq"]
    prediction_length = config["prediction_length"]

    model = create_model(config, logger=logger)
    model.to(config["device"])
    
    logger.info(f"📦 Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=config["device"])
    
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=True)
    logger.info(f"✓ Checkpoint loaded successfully")
    
    use_control_net = config.get("use_control_net", False)
    if use_control_net:
        load_control_model(model, config, logger)
    
    dataset = get_gts_dataset(dataset_name)
    assert dataset.metadata.freq == freq
    assert dataset.metadata.prediction_length == prediction_length

    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=model.time_features,
        prediction_length=prediction_length,
    )

    logger.info(f"Generating validation plots...")
    generate_validation_plots(
        model=model,
        dataset=dataset,
        transformation=transformation,
        config=config,
        plots_dir=plots_dir,
        logger=logger,
        guidance_map=guidance_map,
        num_plots=num_plots,
    )
    logger.info(f"Validation plots saved to {plots_dir}")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logger.setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description="Generate validation plots for a trained TSDiff model")
    parser.add_argument(
        "-c", "--config", type=str, default=None, 
        help="Path to yaml config (same as training config). If not provided, will try to load from checkpoint's experiment directory."
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to trained model checkpoint (.ckpt file)"
    )
    parser.add_argument(
        "-o", "--plots_dir", type=str, required=True,
        help="Directory to save validation plots"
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
        "--num_plots", type=int, default=5,
        help="Number of validation plots to generate (default: 5)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
    
    # Try to load config from checkpoint's experiment directory first
    # This ensures the config matches the checkpoint's training configuration
    experiment_config_path = checkpoint_path.parent.parent / "config.yaml"
    if experiment_config_path.exists():
        logger.info(f"📋 Found config in experiment directory: {experiment_config_path}")
        if args.config is not None:
            logger.info(f"   Using experiment config instead of provided: {args.config}")
        with open(experiment_config_path, "r") as fp:
            config = yaml.safe_load(fp)
    elif args.config is not None:
        logger.info(f"📋 Loading config from: {args.config}")
        with open(args.config, "r") as fp:
            config = yaml.safe_load(fp)
    else:
        raise FileNotFoundError(
            f"No config file found. Please provide --config or ensure config.yaml exists at:\n"
            f"  {experiment_config_path}"
        )
    
    if args.device is not None:
        config["device"] = args.device
        logger.info(f"Device overridden from command line: {args.device}")
    
    if args.control_net_checkpoint_base is not None:
        config["control_net_checkpoint_base"] = args.control_net_checkpoint_base
        logger.info(f"Control checkpoint base overridden from command line: {args.control_net_checkpoint_base}")
    
    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    main(config=config, checkpoint_path=str(checkpoint_path), plots_dir=str(plots_dir), num_plots=args.num_plots, seed=args.seed)
    logger.info("Plotting completed successfully!")
