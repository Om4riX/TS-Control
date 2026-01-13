# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from datetime import datetime

import yaml
import torch
import numpy as np

import uncond_ts_diff.configs as diffusion_configs
from uncond_ts_diff.dataset import get_gts_dataset
from uncond_ts_diff.utils import (
    create_transforms,
    filter_metrics,
    MaskInput,
)
from gluonts.evaluation import make_evaluation_predictions, Evaluator
from gluonts.dataset.field_names import FieldName
from tqdm.auto import tqdm


def find_checkpoints(experiment_dir, dataset_name=None):
    experiment_path = Path(experiment_dir)
    checkpoints = []
    
    # First try the standard checkpoints subdirectory
    checkpoints_dir = experiment_path / "checkpoints"
    if not checkpoints_dir.exists():
        # If no checkpoints subdirectory, check if experiment_dir itself contains checkpoints
        checkpoints_dir = experiment_path
    
    if checkpoints_dir.exists():
        if dataset_name:
            pattern = f"{dataset_name}-*_best_*.ckpt"
        else:
            pattern = "*_best_*.ckpt"
        
        checkpoint_files = sorted(checkpoints_dir.glob(pattern))
        rank_map = {"1st_best": "1st_best", "2nd_best": "2nd_best", "3rd_best": "3rd_best", "4th_best": "4th_best"}
        
        for ckpt_file in checkpoint_files:
            for rank_name, checkpoint_name in rank_map.items():
                if rank_name in ckpt_file.name:
                    checkpoints.append((checkpoint_name, ckpt_file))
                    break
    
    return checkpoints


def evaluate_guidance(config, model, test_dataset, transformation, num_samples=100, logger=None):
    """Run evaluation on test dataset"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    logger.info(f"Evaluating with {num_samples} samples.")
    results = []
    
    if config["setup"] == "forecasting":
        missing_data_kwargs_list = [
            {
                "missing_scenario": "none",
                "missing_values": 0,
            }
        ]
        config["missing_data_configs"] = missing_data_kwargs_list
    elif config["setup"] == "missing_values":
        missing_data_kwargs_list = config["missing_data_configs"]
    else:
        raise ValueError(f"Unknown setup {config['setup']}")

    from uncond_ts_diff.sampler import DDPMGuidance
    Guidance = DDPMGuidance
    sampler_kwargs = config["sampler_params"]
    
    for missing_data_kwargs in missing_data_kwargs_list:
        logger.info(
            f"Evaluating scenario '{missing_data_kwargs['missing_scenario']}' "
            f"with {missing_data_kwargs['missing_values']:.1f} missing_values."
        )
        sampler = Guidance(
            model=model,
            prediction_length=config["prediction_length"],
            num_samples=num_samples,
            **missing_data_kwargs,
            **sampler_kwargs,
        )

        transformed_testdata = transformation.apply(
            test_dataset, is_train=False
        )
        from uncond_ts_diff.utils import create_splitter
        test_splitter = create_splitter(
            past_length=config["context_length"] + max(model.lags_seq),
            future_length=config["prediction_length"],
            mode="test",
        )

        masking_transform = MaskInput(
            FieldName.TARGET,
            FieldName.OBSERVED_VALUES,
            config["context_length"],
            missing_data_kwargs["missing_scenario"],
            missing_data_kwargs["missing_values"],
        )
        test_transform = test_splitter + masking_transform

        predictor = sampler.get_predictor(
            test_transform,
            batch_size=1280 // num_samples,
            device=config["device"],
        )
        forecast_it, ts_it = make_evaluation_predictions(
            dataset=transformed_testdata,
            predictor=predictor,
            num_samples=num_samples,
        )
        forecasts = list(tqdm(forecast_it, total=len(transformed_testdata)))
        tss = list(ts_it)
        evaluator = Evaluator()
        metrics, _ = evaluator(tss, forecasts)
        metrics = filter_metrics(metrics)
        results.append(dict(**missing_data_kwargs, **metrics))

    return results


def _aggregate_metrics(all_run_metrics, logger=None):
    """Aggregate metrics across multiple runs"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    num_runs = len(all_run_metrics)
    if num_runs == 0:
        return []
    
    num_scenarios = len(all_run_metrics[0])
    aggregated = []
    
    for scenario_idx in range(num_scenarios):
        scenario_metrics = {}
        scenario_metadata = {}
        
        for run_metrics in all_run_metrics:
            scenario_dict = run_metrics[scenario_idx]
            for key, value in scenario_dict.items():
                if key in ["missing_scenario", "missing_values"]:
                    scenario_metadata[key] = value
                elif isinstance(value, (int, float)):
                    if key not in scenario_metrics:
                        scenario_metrics[key] = []
                    scenario_metrics[key].append(value)
        
        aggregated_scenario = dict(scenario_metadata)
        for key, values in scenario_metrics.items():
            if len(values) > 0:
                aggregated_scenario[f"{key}_mean"] = float(np.mean(values))
                aggregated_scenario[f"{key}_std"] = float(np.std(values))
                aggregated_scenario[f"{key}_min"] = float(np.min(values))
                aggregated_scenario[f"{key}_max"] = float(np.max(values))
        
        aggregated.append(aggregated_scenario)
    
    logger.info(f"📊 Aggregated metrics across {num_runs} runs:")
    for scenario in aggregated:
        logger.info(f"  Scenario: {scenario.get('missing_scenario', 'none')}")
        for key in ["mean_wQuantileLoss", "ND", "NRMSE", "MSE"]:
            mean_key = f"{key}_mean"
            std_key = f"{key}_std"
            if mean_key in scenario:
                logger.info(f"    {key}: {scenario[mean_key]:.4f} ± {scenario[std_key]:.4f}")
    
    return aggregated


def run_inference_on_checkpoint(
    config, 
    checkpoint_name, 
    checkpoint_path, 
    output_dir,
    create_model_fn,
    load_control_model_fn=None,
    logger=None,
    run_idx=None,
):
    """Run inference on a single checkpoint"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    dataset_name = config["dataset"]
    freq = config["freq"]
    context_length = config["context_length"]
    prediction_length = config["prediction_length"]

    model = create_model_fn(config, logger=logger)
    model.to(config["device"])
    
    logger.info(f"📦 Loading {checkpoint_name} checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=config["device"])
    
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    
    # Filter out bad_* keys (defensive check)
    strong_state_dict = {k: v for k, v in state_dict.items() if not k.startswith("bad_")}
    if len(strong_state_dict) < len(state_dict):
        logger.warning(f"⚠️  Found {len(state_dict) - len(strong_state_dict)} bad_* keys in strong checkpoint - filtering them out")
    
    model.load_state_dict(strong_state_dict, strict=True)
    logger.info(f"✓ {checkpoint_name} checkpoint loaded successfully (strong model: backbone + control net)")
    
    use_control_net = config.get("use_control_net", False)
    if use_control_net and load_control_model_fn is not None:
        load_control_model_fn(model, config, logger=logger)
    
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

    logger.info(f"Starting evaluation on test dataset for {checkpoint_name}...")
    metrics = evaluate_guidance(
        config, 
        model, 
        dataset.test, 
        transformation,
        num_samples=100,
        logger=logger,
    )
    
    metric_value = metrics[0]["mean_wQuantileLoss"]
    
    if run_idx is not None:
        results_filename = f"{checkpoint_name}_run{run_idx + 1}_crps{metric_value:.4f}.yaml"
    else:
        results_filename = f"{checkpoint_name}_crps{metric_value:.4f}.yaml"
    results_path = output_dir / results_filename
    with open(results_path, "w") as fp:
        yaml.dump({
            "checkpoint_name": checkpoint_name,
            "checkpoint_path": str(checkpoint_path),
            "config": config,
            "run_idx": run_idx + 1 if run_idx is not None else None,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }, fp)
    logger.info(f"Results saved to {results_path}")
    
    logger.info("=" * 80)
    logger.info(f"EVALUATION RESULTS - {checkpoint_name.upper()}")
    logger.info("=" * 80)
    for metric_dict in metrics:
        logger.info(f"Scenario: {metric_dict.get('missing_scenario', 'none')}")
        
        crps = metric_dict.get('mean_wQuantileLoss')
        nd = metric_dict.get('ND')
        nrmse = metric_dict.get('NRMSE')
        mse = metric_dict.get('MSE')
        
        if crps is not None:
            logger.info(f"  CRPS (mean_wQuantileLoss): {crps:.4f}")
        if nd is not None:
            logger.info(f"  ND: {nd:.4f}")
        if nrmse is not None:
            logger.info(f"  NRMSE: {nrmse:.4f}")
        if mse is not None:
            logger.info(f"  MSE: {mse:.4f}")
    logger.info("=" * 80)
    
    model
    if hasattr(model, 'control_model') and model.control_model is not None:
        if hasattr(model.control_model, 'prediction_net'):
            model.control_model.prediction_net
    # del model
    # if torch.cuda.is_available():
    #     torch.cuda.empty_cache()
    #     torch.cuda.synchronize()
    
    return metrics


def run_inference(
    config,
    experiment_dir,
    output_dir,
    create_model_fn,
    load_control_model_fn=None,
    logger=None,
    checkpoints=None,
):
    """Main inference function - runs inference on all checkpoints"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    experiment_path = Path(experiment_dir)
    if not experiment_path.exists():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_path}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"📁 Outputs will be saved to: {output_path}")
    
    config_save_path = output_path / "inference_config.yaml"
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    logger.info(f"Config saved to {config_save_path}")
    
    if checkpoints is None:
        checkpoints = find_checkpoints(experiment_path, dataset_name=config["dataset"])
        if not checkpoints:
            raise FileNotFoundError(
                f"No checkpoints found in experiment directory: {experiment_path}\n"
                f"Expected: checkpoints/*_best_*.ckpt (1st, 2nd, 3rd, 4th)"
            )
    
    logger.info(f"Found {len(checkpoints)} checkpoint(s) to evaluate")
    for checkpoint_name, checkpoint_path in checkpoints:
        logger.info(f"  - {checkpoint_name}: {checkpoint_path}")
    
    num_inference_runs = config.get("num_inference_runs", 1)
    if num_inference_runs > 1:
        logger.info(f"🔄 Running inference {num_inference_runs} times sequentially for each checkpoint")
    
    all_results = {}
    for checkpoint_name, checkpoint_path in checkpoints:
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing {checkpoint_name}")
        logger.info(f"{'='*80}")
        
        all_run_metrics = []
        for run_idx in range(num_inference_runs):
            if num_inference_runs > 1:
                logger.info(f"\n{'─'*80}")
                logger.info(f"Run {run_idx + 1}/{num_inference_runs} for {checkpoint_name}")
                logger.info(f"{'─'*80}")
            
            metrics = run_inference_on_checkpoint(
                config,
                checkpoint_name,
                checkpoint_path,
                output_path,
                create_model_fn,
                load_control_model_fn,
                logger=logger,
                run_idx=run_idx if num_inference_runs > 1 else None,
            )
            all_run_metrics.append(metrics)
        
        if num_inference_runs > 1:
            aggregated_metrics = _aggregate_metrics(all_run_metrics, logger=logger)
            all_results[checkpoint_name] = aggregated_metrics
            
            metric_mean = aggregated_metrics[0]["mean_wQuantileLoss_mean"]
            
            aggregated_filename = f"{checkpoint_name}_crps{metric_mean:.4f}.yaml"
            aggregated_path = output_path / aggregated_filename
            with open(aggregated_path, "w") as fp:
                yaml.dump({
                    "checkpoint_name": checkpoint_name,
                    "checkpoint_path": str(checkpoint_path),
                    "config": config,
                    "num_runs": num_inference_runs,
                    "metrics": aggregated_metrics,
                    "timestamp": datetime.now().isoformat(),
                }, fp)
            logger.info(f"📊 Aggregated results saved to {aggregated_path}")
        else:
            all_results[checkpoint_name] = metrics
    
    logger.info(f"\n{'='*80}")
    logger.info("ALL INFERENCE COMPLETED SUCCESSFULLY!")
    logger.info(f"{'='*80}")
    
    return all_results
