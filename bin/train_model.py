# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import argparse
import os
from pathlib import Path
from datetime import datetime

import yaml
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import pytorch_lightning as pl

from gluonts.dataset.loader import TrainDataLoader
from gluonts.dataset.split import OffsetSplitter
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from uncond_ts_diff.dataset import get_gts_dataset
from uncond_ts_diff.model.callback import EvaluateCallback, ControlNetTracker, MidpointInferenceCallback
from uncond_ts_diff.model_factory import create_model, load_control_model
import uncond_ts_diff.configs as diffusion_configs
from uncond_ts_diff.utils import (
    create_transforms,
    create_splitter,
    add_config_to_argparser,
    ConcatDataset,
)

# Initialize logger at module level
logger = logging.getLogger(__name__)

def main(config, log_dir):
    # Load parameters
    dataset_name = config["dataset"]
    freq = config["freq"]
    context_length = config["context_length"]
    prediction_length = config["prediction_length"]
    total_length = context_length + prediction_length

    # Create model
    model = create_model(config, logger=logger)
    
    # Load control net model if enabled (for training)
    use_control_net = config.get("use_control_net", False)
    if use_control_net:
        load_control_model(model, config, logger=logger)
        # Load pretrained checkpoint if provided (for initial control net training)
        ckpt = config.get("ckpt", None)
        if ckpt is None:
            raise ValueError("ckpt must be specified when use_control_net=True")
        ckpt_path = Path(ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at: {ckpt_path}\n"
            )
        
        logger.info(f"📦 Loading backbone checkpoint from: {ckpt_path}")
        checkpoint = torch.load(ckpt, map_location="cpu")
        strict = not use_control_net
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=strict)
        logger.info(f"✓ Backbone checkpoint loaded from: {ckpt_path} (strict={strict})")

    # Setup dataset and data loading
    dataset = get_gts_dataset(dataset_name)
    assert dataset.metadata.freq == freq
    assert dataset.metadata.prediction_length == prediction_length

    if config["setup"] == "forecasting":
        training_data = dataset.train
    elif config["setup"] == "missing_values":
        missing_values_splitter = OffsetSplitter(offset=-total_length)
        training_data, _ = missing_values_splitter.split(dataset.train)

    num_rolling_evals = int(len(dataset.test) / len(dataset.train))

    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=model.time_features,
        prediction_length=config["prediction_length"],
    )

    training_splitter = create_splitter(
        past_length=config["context_length"] + max(model.lags_seq),
        future_length=config["prediction_length"],
        mode="train",
    )

    callbacks = []    
    if config["use_validation_set"]:
        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-config["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)
        val_data = ConcatDataset(
            val_gen.generate_instances(
                config["prediction_length"], num_rolling_evals
            )
        )

        # Prepare sampler kwargs
        callback_sampler_kwargs = config["sampler_params"].copy()
        
        callbacks = [
            EvaluateCallback(
                context_length=config["context_length"],
                prediction_length=config["prediction_length"],
                sampler=config["sampler"],
                sampler_kwargs=callback_sampler_kwargs,
                num_samples=config["num_samples"],
                model=model,
                transformation=transformation,
                test_dataset=dataset.test,
                val_dataset=val_data,
                eval_every=config["eval_every"],
                max_epochs=config["max_epochs"],
                run_midpoint_inference=config.get("run_midpoint_inference", False),
                num_checkpoints=config.get("num_checkpoints", 4),
            ),
            ControlNetTracker(),  # Track zero conv parameters
        ]
    else:
        transformed_data = transformation.apply(training_data, is_train=True)
    
    # Add midpoint inference callback if enabled
    if config.get("run_midpoint_inference", False):
        midpoint_callback = MidpointInferenceCallback(
            config=config,
            max_epochs=config["max_epochs"],
            create_model_fn=create_model,
            load_control_model_fn=load_control_model,
        )
        callbacks.append(midpoint_callback)

    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=config["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=config["num_batches_per_epoch"],
    )

    # Logging Setup
    from pytorch_lightning.loggers import CSVLogger
    csv_logger = CSVLogger(save_dir=log_dir, name="lightning_logs", version=0)
    experiment_log_dir = Path(csv_logger.log_dir)
    experiment_log_dir.mkdir(parents=True, exist_ok=True)
    
    
    # Trainer Setup
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(config["device"].split(":")[-1])],
        max_epochs=config["max_epochs"],
        enable_progress_bar=True,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=csv_logger,
        gradient_clip_val=config["gradient_clip_val"] if "gradient_clip_val" in config else None,
    )
    logger.info(f"Logging to {experiment_log_dir}")
    
    # Save config to experiment directory
    config_save_path = experiment_log_dir / "config.yaml"
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    logger.info(f"Config saved to {config_save_path}")
    
    # Training
    trainer.fit(model, train_dataloaders=data_loader)
    logger.info("Training completed.")
    
    # Run inference on all checkpoints
    logger.info("Starting inference on all checkpoints...")
    from uncond_ts_diff.inference import run_inference, find_checkpoints
    
    # Find checkpoints in checkpoints_final directory (they were saved there directly after midpoint)
    if config.get("run_midpoint_inference", False):
        checkpoints_final_dir = experiment_log_dir / "checkpoints_final"
        checkpoints = find_checkpoints(checkpoints_final_dir, dataset_name=config["dataset"])
    else:
        # If midpoint inference is disabled, use the default checkpoints directory
        checkpoints = find_checkpoints(experiment_log_dir, dataset_name=config["dataset"])
    
    if checkpoints:
        output_dir = experiment_log_dir / "results_final" if config.get("run_midpoint_inference", False) else experiment_log_dir / "results"
        
        run_inference(
            config=config,
            experiment_dir=str(experiment_log_dir),
            output_dir=str(output_dir),
            create_model_fn=create_model,
            load_control_model_fn=load_control_model,
            logger=logger,
            checkpoints=checkpoints,
        )
        logger.info(f"✓ Inference completed. Results saved to: {output_dir}")
    else:
        logger.info("No checkpoints found - skipping inference")


if __name__ == "__main__":
    # Setup Logger
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logger.setLevel(logging.INFO)

    # Setup argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="Path to yaml config"
    )
    parser.add_argument(
        "-o", "--out_dir", type=str, default="./experiments", help="Path to results dir (will create dataset subdirectory)"
    )
    parser.add_argument(
        "--timestamp", type=str, default="", help="Timestamp for experiment (if empty, will generate new one)"
    )
    args, _ = parser.parse_known_args()

    with open(args.config, "r") as fp:
        config = yaml.safe_load(fp)

    # Update config from command line
    parser = add_config_to_argparser(config=config, parser=parser)
    args = parser.parse_args()
    config_updates = vars(args)
    
    for k in config.keys() & config_updates.keys():
        orig_val = config[k]
        updated_val = config_updates[k]
        if updated_val != orig_val:
            logger.info(f"Updated key '{k}': {orig_val} -> {updated_val}")
    config.update(config_updates)

    # Create dataset-specific directory structure with timestamp
    dataset_name = config["dataset"]
    setup = config["setup"]
    
    # Use provided timestamp or generate new one
    timestamp = args.timestamp if args.timestamp else datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Add subdirectory based on control net usage
    use_control_net = config.get("use_control_net", False)
    
    if use_control_net:
        control_model_type = config.get("control_net_model_type", None)
        if control_model_type is None:
            raise ValueError("control_net_model_type must be specified when use_control_net=True")
        base_dir = "tsdiff_with_control"
        run_subdir = f"tsdiff_{control_model_type}_{timestamp}"
    else:
        base_dir = "tsdiff_baseline"
        run_subdir = f"tsdiff_{timestamp}"
    
    out_dir_path = Path(args.out_dir)
    dataset_log_dir = out_dir_path / base_dir / run_subdir / dataset_name / setup
    dataset_log_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"📁 Outputs will be saved to: {dataset_log_dir}")
    logger.info(f"🕐 Experiment timestamp: {timestamp}")
    
    main(config=config, log_dir=str(dataset_log_dir))
