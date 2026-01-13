# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from functools import partial
import math
import logging
import argparse
from pathlib import Path

import yaml
import torch
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from gluonts.mx import DeepAREstimator, TransformerEstimator
from gluonts.evaluation import Evaluator
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from gluonts.time_feature import (
    get_lags_for_frequency,
    time_features_from_frequency_str,
)
from gluonts.dataset.split import slice_data_entry
from gluonts.transform import AdhocTransform, Chain
from gluonts.dataset.common import ListDataset
from gluonts.transform import AddObservedValuesIndicator
from gluonts.dataset.field_names import FieldName
from gluonts.torch.util import lagged_sequence_values

from uncond_ts_diff.utils import (
    ScaleAndAddMeanFeature,
    ScaleAndAddMinMaxFeature,
    GluonTSNumpyDataset,
    create_transforms,
    create_splitter,
    get_next_file_num,
    add_config_to_argparser,
    make_evaluation_predictions_with_scaling,
    filter_metrics,
)
from uncond_ts_diff.model import LinearEstimator
from uncond_ts_diff.model_factory import create_model, load_control_model
from uncond_ts_diff.dataset import get_gts_dataset

DOWNSTREAM_MODELS = ["linear"] # ["linear", "deepar", "transformer"]


def load_model(config, logger=None):
    """Load TSDiff model (with or without ControlNet)"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    use_control_net = config.get("use_control_net", False)
    model = create_model(config, logger=logger)
    
    logger.info(f"📦 Loading checkpoint from: {config['ckpt']}")
    checkpoint = torch.load(config["ckpt"], map_location="cpu")
    
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    
    strict = not use_control_net
    model.load_state_dict(state_dict, strict=strict)
    logger.info(f"✓ Checkpoint loaded (strict={strict})")
    
    if use_control_net:
        load_control_model(model, config, logger=logger)
    
    model = model.to(config["device"])
    model.eval()
    
    return model


def _generate_control_signals(model, batch, device, logger=None):
    """Generate control signals from batch data using the control model (DeepAR/TFT)"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    model.control_model.device = device
    if hasattr(model.control_model, 'prediction_net'):
        model.control_model.prediction_net = model.control_model.prediction_net.to(device)
    
    past_target = batch["past_target"][:, -model.context_length:].cpu().numpy()
    batch_size = past_target.shape[0]
    
    prior = batch["past_target"][:, : -model.context_length].cpu().numpy() if batch["past_target"].shape[1] > model.context_length else None
    
    starts = batch.get("start", None)
    if starts is None:
        starts_list = [pd.Period("2020-01-01", freq=model.freq)] * batch_size
    elif isinstance(starts, (list, tuple)):
        starts_list = list(starts)
    elif hasattr(starts, "tolist"):
        starts_list = list(starts.tolist())
    else:
        starts_list = [starts]
    
    if len(starts_list) < batch_size:
        last = starts_list[-1] if len(starts_list) > 0 else pd.Period("2020-01-01", freq=model.freq)
        starts_list = starts_list + [last] * (batch_size - len(starts_list))
    elif len(starts_list) > batch_size:
        starts_list = starts_list[:batch_size]
    
    past_target_scaled = []
    scales = []
    for i in range(batch_size):
        context = past_target[i]
        scale = np.mean(np.abs(context))
        scale = max(scale, 1e-7)
        scales.append(scale)
        past_target_scaled.append(context / scale)
    
    items = []
    for i in range(batch_size):
        items.append({
            'target': past_target_scaled[i],
            'start': starts_list[i],
            'mean_scale': np.array([scales[i]], dtype=np.float32),
        })
    dataset = ListDataset(items, freq=model.freq)
    
    transform = Chain([
        AddObservedValuesIndicator(
            target_field=FieldName.TARGET,
            output_field=FieldName.OBSERVED_VALUES,
        ),
    ])
    transformed_dataset = transform.apply(dataset, is_train=False)
    
    forecast_list = list(model.control_model.predict(transformed_dataset, num_samples=100))
    
    quantile_forecasts = []
    for q in model.control_quantiles:
        q_forecasts = np.array([f.quantile(q) for f in forecast_list])
        quantile_forecasts.append(q_forecasts)
    
    forecasts = np.stack(quantile_forecasts, axis=-1)
    control_future = torch.from_numpy(forecasts).float().to(device)
    
    scaled_contexts = torch.from_numpy(np.array(past_target_scaled)).float().to(device)
    control_context = scaled_contexts.unsqueeze(-1).expand(-1, -1, model.num_control_quantiles)
    control_full_target = torch.cat([control_context, control_future], dim=1)
    
    if model.use_lags:
        if prior is not None and prior.shape[1] > 0:
            prior_scaled = []
            for i in range(batch_size):
                prior_scaled.append(prior[i] / scales[i])
            scaled_prior = torch.from_numpy(np.array(prior_scaled)).float().to(device)
        else:
            max_lag = max(model.lags_seq) if len(model.lags_seq) > 0 else 0
            scaled_prior = torch.zeros(batch_size, max(max_lag, 0), device=device)
        
        control_signal_parts = []
        for q_idx in range(model.num_control_quantiles):
            quantile_series = control_full_target[:, :, q_idx]
            quantile_lags = lagged_sequence_values(
                model.lags_seq,
                scaled_prior,
                quantile_series,
                dim=1
            )
            quantile_with_lags = torch.cat([quantile_series[:, :, None], quantile_lags], dim=-1)
            control_signal_parts.append(quantile_with_lags)
        control_signal = torch.cat(control_signal_parts, dim=-1)
    else:
        control_signal = control_full_target
    
    return control_signal


def sample_synthetic(
    model,
    train_dataloader,
    num_samples: int = 10_000,
    batch_size: int = 1000,
    sampler_params: dict = None,
    log_dir: Path = None,
    contexts_path: str = None,
    logger=None,
):
    """Generate synthetic samples using GSPS (Guided Synthetic Predictive Score)
    
    Args:
        train_dataloader: Required to sample contexts from training data (if contexts_path not provided).
        contexts_path: Path to saved contexts. If provided and exists, loads contexts from there.
                       If empty/None, samples from dataloader and optionally saves to log_dir.
    """
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    import pickle
    
    synth_samples = []
    device = next(model.backbone.parameters()).device
    
    use_control_net = model.use_control_net if hasattr(model, 'use_control_net') else False
    if use_control_net:
        model.control_model.device = device
        if hasattr(model.control_model, 'prediction_net'):
            model.control_model.prediction_net = model.control_model.prediction_net.to(device)
    
    n_iters = math.ceil(num_samples / batch_size)
    
    saved_contexts = []
    load_contexts = contexts_path is not None and Path(contexts_path).exists()
    
    if load_contexts:
        logger.info(f"Loading contexts from {contexts_path}")
        with open(contexts_path, 'rb') as f:
            saved_contexts = pickle.load(f)
        logger.info(f"Loaded {len(saved_contexts)} context batches")
    
    data_iter = iter(train_dataloader) if not load_contexts else None
    
    import random
    random.seed(42)
    plot_idx = 0
    
    for iter_idx in tqdm(range(n_iters), desc="Generating GSPS samples"):
        current_batch_size = min(batch_size, num_samples - len(synth_samples))
        
        if load_contexts:
            if iter_idx >= len(saved_contexts):
                raise ValueError(f"Not enough saved contexts: need {n_iters} batches but only have {len(saved_contexts)}")
            batch = saved_contexts[iter_idx]
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
        else:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_dataloader)
                batch = next(data_iter)
            
            batch_size_actual = batch["past_target"].shape[0]
            
            if batch_size_actual < current_batch_size:
                repeat_factor = math.ceil(current_batch_size / batch_size_actual)
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].repeat(repeat_factor, *([1] * (batch[key].dim() - 1)))[:current_batch_size]
                    elif isinstance(batch[key], (list, tuple)):
                        batch[key] = (list(batch[key]) * repeat_factor)[:current_batch_size]
            else:
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key][:current_batch_size]
                    elif isinstance(batch[key], (list, tuple)):
                        batch[key] = list(batch[key])[:current_batch_size]
            
            if log_dir is not None:
                batch_to_save = {}
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch_to_save[key] = batch[key].cpu().clone()
                    else:
                        batch_to_save[key] = batch[key]
                saved_contexts.append(batch_to_save)
        
        control_signal = None
        if use_control_net:
            control_signal = _generate_control_signals(
                model, batch, device, logger
            )
        
        from uncond_ts_diff.sampler import DDPMGuidance
        if sampler_params is None:
            sampler_params = {}
        guidance_sampler = DDPMGuidance(
            model,
            model.prediction_length,
            num_samples=1,
            **sampler_params,
        )
        
        samples = guidance_sampler(
            past_target=batch["past_target"],
            past_observed_values=batch.get("past_observed_values", torch.ones_like(batch["past_target"], dtype=torch.bool)),
            start=batch.get("start", None),
            feat_static_cat=batch.get("feat_static_cat", None),
            feat_static_real=batch.get("feat_static_real", None),
            past_time_feat=batch.get("past_time_feat", None),
            future_time_feat=batch.get("future_time_feat", None),
            stats=batch.get("stats", None),
            precomputed_control_net=control_signal,
            return_full_sequence=True,
        )
        
        samples = samples.squeeze(1)
        
        if log_dir is not None and plot_idx <= 10:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import numpy as np
            plots_dir = log_dir / "plots"
            plots_dir.mkdir(exist_ok=True, parents=True)
            random_idx = random.randint(0, samples.shape[0] - 1)
            sample_to_plot = samples[random_idx, :].cpu().numpy() if isinstance(samples, torch.Tensor) else samples[random_idx, :]
            
            real_context_unscaled = batch["past_target"][random_idx, -model.context_length:].cpu()
            real_future_unscaled = batch.get("future_target", None)
            if real_future_unscaled is not None:
                real_future_unscaled = real_future_unscaled[random_idx, :].cpu()
                real_full_unscaled = torch.cat([real_context_unscaled, real_future_unscaled])
            else:
                real_full_unscaled = real_context_unscaled
            
            real_full_scaled, _ = model.scaler(
                real_full_unscaled.unsqueeze(0).to(device),
                torch.ones_like(real_full_unscaled.unsqueeze(0)).to(device),
            )
            real_full_scaled = real_full_scaled.squeeze(0).cpu().numpy()
            
            real_context_scaled = real_full_scaled[:model.context_length]
            real_future_scaled = real_full_scaled[model.context_length:] if real_future_unscaled is not None else None
            
            print(f"DEBUG: samples shape: {samples.shape}, plotting sample {random_idx} (plot index {plot_idx})")
            print(f"DEBUG: real context shape: {real_context_scaled.shape}, real future shape: {real_future_scaled.shape if real_future_scaled is not None else 'N/A'}, sample shape: {sample_to_plot.shape}")
            print(f"DEBUG: Note: All values are in SCALED space for comparison")
            
            plt.figure(figsize=(14, 6))
            plt.plot(sample_to_plot, label='Generated (context + forecast, SCALED)', color='blue', linewidth=2, alpha=0.7)
            plt.plot(range(len(real_context_scaled)), real_context_scaled, label='Real Context (SCALED)', color='red', linewidth=2, linestyle='-')
            if real_future_scaled is not None:
                plt.plot(range(model.context_length, model.context_length + len(real_future_scaled)), real_future_scaled, label='Real Forecast (Ground Truth, SCALED)', color='green', linewidth=2, linestyle='-')
            plt.axvline(x=model.context_length-0.5, color='orange', linestyle=':', linewidth=2, label='Context/Forecast Boundary')
            plt.title(f"Sample {plot_idx} - Comparison (shape: {sample_to_plot.shape})\nNote: All values are in SCALED space")
            plt.xlabel("Time Step")
            plt.ylabel("Value (Scaled)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plot_path = plots_dir / f"sample_{plot_idx}_{random_idx}.png"
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"DEBUG: Saved plot to {plot_path}")
            
            plt.figure(figsize=(14, 6))
            plt.plot(sample_to_plot, label='Generated (context + forecast, SCALED)', color='blue', linewidth=2, alpha=0.7)
            plt.axvline(x=model.context_length-0.5, color='orange', linestyle=':', linewidth=2, label='Context/Forecast Boundary')
            plt.title(f"Sample {plot_idx} - Synthetic Only (shape: {sample_to_plot.shape})\nNote: All values are in SCALED space")
            plt.xlabel("Time Step")
            plt.ylabel("Value (Scaled)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plot_path_syn = plots_dir / f"sample_{plot_idx}_{random_idx}_syn.png"
            plt.savefig(plot_path_syn, dpi=150)
            plt.close()
            print(f"DEBUG: Saved synthetic plot to {plot_path_syn}")
            
            plt.figure(figsize=(14, 6))
            plt.plot(range(len(real_context_scaled)), real_context_scaled, label='Real Context (SCALED)', color='red', linewidth=2, linestyle='-')
            if real_future_scaled is not None:
                plt.plot(range(model.context_length, model.context_length + len(real_future_scaled)), real_future_scaled, label='Real Forecast (Ground Truth, SCALED)', color='green', linewidth=2, linestyle='-')
            plt.axvline(x=model.context_length-0.5, color='orange', linestyle=':', linewidth=2, label='Context/Forecast Boundary')
            plt.title(f"Sample {plot_idx} - Real Only (shape: {real_full_scaled.shape})\nNote: All values are in SCALED space")
            plt.xlabel("Time Step")
            plt.ylabel("Value (Scaled)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plot_path_real = plots_dir / f"sample_{plot_idx}_{random_idx}_real.png"
            plt.savefig(plot_path_real, dpi=150)
            plt.close()
            print(f"DEBUG: Saved real plot to {plot_path_real}")
            
            plot_idx += 1
        
        synth_samples.append(samples)
    
    if not load_contexts and log_dir is not None and len(saved_contexts) > 0:
        contexts_save_path = log_dir / "contexts.pkl"
        logger.info(f"Saving {len(saved_contexts)} context batches to {contexts_save_path}")
        with open(contexts_save_path, 'wb') as f:
            pickle.dump(saved_contexts, f)
    
    synth_samples = torch.cat(synth_samples, dim=0)[:num_samples]
    synth_samples = synth_samples.cpu().numpy()
    
    return synth_samples


def sample_real(
    data_loader,
    n_timesteps: int,
    num_samples: int = 10_000,
    batch_size: int = 1000,
):
    """Extract real samples from training data"""
    real_samples = []
    data_iter = iter(data_loader)
    n_iters = math.ceil(num_samples / batch_size)
    for _ in tqdm(range(n_iters), desc="Extracting real samples"):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            batch = next(data_iter)
        ts = np.concatenate(
            [batch["past_target"], batch["future_target"]], axis=-1
        )[:, -n_timesteps:]
        real_samples.append(ts)
    
    real_samples = np.concatenate(real_samples, axis=0)[:num_samples]
    
    return real_samples


def evaluate_tstr(
    tstr_predictor,
    test_dataset,
    context_length,
    prediction_length,
    num_samples=100,
    scaling_type="mean",
):
    """Evaluate TSTR predictor on test dataset"""
    total_length = context_length + prediction_length
    slice_func = partial(slice_data_entry, slice_=slice(-total_length, None))
    if scaling_type == "mean":
        ScaleAndAddScaleFeature = ScaleAndAddMeanFeature
    elif scaling_type == "min-max":
        ScaleAndAddScaleFeature = ScaleAndAddMinMaxFeature
    transformation = Chain(
        [
            AdhocTransform(slice_func),
            ScaleAndAddScaleFeature("target", "scale", prediction_length),
        ]
    )
    sliced_test_set = transformation.apply(test_dataset)
    
    fcst_iter, ts_iter = make_evaluation_predictions_with_scaling(
        dataset=sliced_test_set,
        predictor=tstr_predictor,
        num_samples=num_samples,
        scaling_type=scaling_type,
    )
    evaluator = Evaluator()
    metrics, _ = evaluator(list(ts_iter), list(fcst_iter))
    return filter_metrics(metrics)


def train_and_evaluate(
    dataset,
    model_name,
    synth_samples,
    real_samples,
    config,
    scaling_type="mean",
    logger=None,
):
    """Train downstream model on synthetic data and evaluate on real test set"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    model_name = model_name.lower()
    freq = dataset.metadata.freq
    context_length = config["context_length"]
    prediction_length = config["prediction_length"]
    total_length = context_length + prediction_length
    
    assert len(synth_samples) == len(real_samples)
    assert (
        synth_samples.shape[-1] == total_length
        and real_samples.shape[-1] == total_length
    )
    num_samples = len(real_samples)
    
    synthetic_dataset = GluonTSNumpyDataset(synth_samples)
    
    if model_name == "linear":
        logger.info(f"Running TSTR for {model_name}")
        tstr_predictor = LinearEstimator(
            freq=freq,
            prediction_length=prediction_length,
            context_length=context_length,
            num_train_samples=num_samples,
            scaling=False,
        ).train(synthetic_dataset)
    elif model_name == "deepar":
        logger.info(f"Running TSTR for {model_name}")
        tstr_predictor = DeepAREstimator(
            freq=freq,
            prediction_length=prediction_length,
            scaling=False,
            time_features=[],
            lags_seq=get_lags_for_frequency(freq, lag_ub=context_length),
        ).train(synthetic_dataset)
    elif model_name == "transformer":
        logger.info(f"Running TSTR for {model_name}")
        tstr_predictor = TransformerEstimator(
            freq=freq,
            prediction_length=prediction_length,
            scaling=False,
            time_features=[],
            lags_seq=get_lags_for_frequency(freq, lag_ub=context_length),
        ).train(synthetic_dataset)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    tstr_metrics = evaluate_tstr(
        tstr_predictor=tstr_predictor,
        test_dataset=dataset.test,
        context_length=context_length,
        prediction_length=prediction_length,
        scaling_type=scaling_type,
    )
    
    return dict(tstr_metrics=tstr_metrics)


def main(config: dict, log_dir: str, samples_path: str = None, real_samples_path: str = None, logger=None):
    """Main TSTR (Time Series Transformation and Refinement) experiment function"""
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    dataset_name = config["dataset"]
    context_length = config["context_length"]
    prediction_length = config["prediction_length"]
    
    log_dir: Path = Path(log_dir)
    base_dirname = "tstr_log"
    run_num = get_next_file_num(
        base_dirname, log_dir, file_type="", separator="-"
    )
    log_dir = log_dir / f"{base_dirname}-{run_num}"
    log_dir.mkdir(exist_ok=True, parents=True)
    logger.info(f"Logging to {log_dir}")
    
    logger.info("Loading dataset and model")
    dataset = get_gts_dataset(dataset_name)
    config["freq"] = dataset.metadata.freq
    assert prediction_length == dataset.metadata.prediction_length
    
    model = load_model(config, logger=logger)
    
    transformation = create_transforms(
        num_feat_dynamic_real=0,
        num_feat_static_cat=0,
        num_feat_static_real=0,
        time_features=time_features_from_frequency_str(config["freq"]),
        prediction_length=prediction_length,
    )
    transformed_data = transformation.apply(list(dataset.train), is_train=True)
    training_splitter = create_splitter(
        past_length=context_length + max(model.lags_seq),
        future_length=prediction_length,
        mode="train",
    )
    train_dataloader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=1000,
        stack_fn=batchify,
        transform=training_splitter,
    )
    
    if real_samples_path is not None and Path(real_samples_path).exists():
        logger.info(f"Loading real samples from {real_samples_path}")
        real_samples = np.load(real_samples_path)[:10000]
    else:
        logger.info("Generating real samples")
        real_samples = sample_real(
            train_dataloader,
            n_timesteps=context_length + prediction_length,
            num_samples=10000,
        )
        np.save(log_dir / "real_samples.npy", real_samples)
    
    logger.info("Running GSPS experiment")
    
    contexts_path = config["contexts_path"]
    if contexts_path == "" or contexts_path is None:
        contexts_path = None
    
    if samples_path is None:
        logger.info("Generating synthetic samples (GSPS)")
        synth_samples = sample_synthetic(
            model,
            train_dataloader,
            num_samples=10000,
            sampler_params=config.get("sampler_params", {}),
            log_dir=log_dir,
            contexts_path=contexts_path,
            logger=logger,
        )
        np.save(log_dir / "synth_samples.npy", synth_samples)
    else:
        logger.info(f"Using synthetic samples from {samples_path}")
        synth_samples = np.load(samples_path)[:10000]
        synth_samples = synth_samples.reshape(
            (10000, context_length + prediction_length)
        )
    
    results = []
    
    for model_name in DOWNSTREAM_MODELS:
        logger.info(f"Training and evaluating {model_name}")
        metrics = train_and_evaluate(
            dataset=dataset,
            model_name=model_name,
            synth_samples=synth_samples,
            real_samples=real_samples,
            config=config,
            scaling_type=config.get("scaling_type", "mean"),
            logger=logger,
        )
        results.append({"model": model_name, **metrics})
    
    logger.info("Saving results")
    with open(log_dir / "results.yaml", "w") as fp:
        yaml.safe_dump(
            {"config": config, "experiment_type": "GSPS", "metrics": results},
            fp,
            default_flow_style=False,
            sort_keys=False,
        )
    
    logger.info(f"✓ GSPS experiment completed. Results saved to {log_dir}")


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="Path to yaml config"
    )
    parser.add_argument(
        "--out_dir", type=str, default="./results", help="Path to results dir"
    )
    parser.add_argument(
        "--samples_path", type=str, help="Path to generated synthetic samples"
    )
    args, _ = parser.parse_known_args()
    
    with open(args.config, "r") as fp:
        config = yaml.safe_load(fp)
    
    parser = add_config_to_argparser(config=config, parser=parser)
    args = parser.parse_args()
    config_updates = vars(args)
    for k in config.keys() & config_updates.keys():
        orig_val = config[k]
        updated_val = config_updates[k]
        if updated_val != orig_val:
            logger.info(f"Updated key '{k}': {orig_val} -> {updated_val}")
    config.update(config_updates)
    
    # real_samples_path must be in config file (empty string means generate new, non-empty means use existing)
    real_samples_path = config["real_samples_path"]
    if real_samples_path == "" or real_samples_path is None:
        real_samples_path = None
    
    samples_path = config.get("samples_path")
    
    main(config=config, log_dir=args.out_dir, samples_path=samples_path, real_samples_path=real_samples_path, logger=logger)
