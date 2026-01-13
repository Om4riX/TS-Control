# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import math
from pathlib import Path
import json
import logging

import numpy as np
import torch

from gluonts.dataset.field_names import FieldName
from gluonts.evaluation import make_evaluation_predictions, Evaluator

from gluonts.transform import TestSplitSampler, InstanceSplitter
from pytorch_lightning import Callback

from uncond_ts_diff.sampler import DDPMGuidance
from uncond_ts_diff.metrics import linear_pred_score
from uncond_ts_diff.utils import ConcatDataset


class GradNormCallback(Callback):
    def __init__(self) -> None:
        super().__init__()

    def on_before_optimizer_step(
        self,
        trainer,
        pl_module,
        optimizer,
        opt_idx: int,
    ) -> None:
        return pl_module.log(
            "grad_norm", self.grad_norm(pl_module.parameters()), prog_bar=True
        )

    def grad_norm(self, parameters):
        parameters = [p for p in parameters if p.grad is not None]
        device = parameters[0].grad.device
        total_norm = torch.norm(
            torch.stack(
                [torch.norm(p.grad.detach(), 2).to(device) for p in parameters]
            ),
            2,
        )
        return total_norm


class PredictiveScoreCallback(Callback):
    def __init__(
        self,
        context_length,
        prediction_length,
        model,
        transformation,
        train_dataloader,
        train_batch_size,
        test_dataset,
        eval_every=10,
    ):
        super().__init__()
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.model = model
        self.transformation = transformation
        self.train_dataloader = train_dataloader
        self.train_batch_size = train_batch_size
        self.test_dataset = test_dataset
        self.eval_every = eval_every
        # Number of samples used to train the downstream predictor
        self.n_pred_samples = 10000

    def _generate_real_samples(
        self,
        data_loader,
        num_samples: int,
        n_timesteps: int,
        batch_size: int,
        cache_path: Path,
    ):
        if cache_path.exists():
            real_samples = np.load(cache_path)
            if len(real_samples) == num_samples:
                return real_samples

        real_samples = []
        data_iter = iter(data_loader)
        n_iters = math.ceil(num_samples / batch_size)
        for i in range(n_iters):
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
        np.save(cache_path, real_samples)

        return real_samples

    def _generate_synth_samples(
        self, model, num_samples: int, batch_size: int = 1000
    ):
        synth_samples = []

        n_iters = math.ceil(num_samples / batch_size)
        for _ in range(n_iters):
            samples = model.sample_n(num_samples=batch_size)
            synth_samples.append(samples)

        synth_samples = np.concatenate(synth_samples, axis=0)[:num_samples]
        return synth_samples

    def on_train_epoch_end(self, trainer, pl_module):
        if (pl_module.current_epoch + 1) % self.eval_every == 0:
            device = next(pl_module.backbone.parameters()).device
            pl_module.eval()
            assert pl_module.training is False

            real_samples = self._generate_real_samples(
                self.train_dataloader,
                self.n_pred_samples,
                self.context_length + self.prediction_length,
                self.train_batch_size,
                cache_path=Path(trainer.logger.log_dir) / "real_samples.npy",
            )
            synth_samples = self._generate_synth_samples(
                self.model,
                self.n_pred_samples,
            )

            # Train using synthetic samples, test on test set
            synth_metrics, _, _ = linear_pred_score(
                synth_samples,
                self.context_length,
                self.prediction_length,
                self.test_dataset,
                scaling_type="mean",
            )

            # Train using real samples, test on test set
            scaled_real_samples, _ = self.model.scaler(
                torch.from_numpy(real_samples).to(device),
                torch.from_numpy(np.ones_like(real_samples)).to(device),
            )
            real_metrics, _, _ = linear_pred_score(
                scaled_real_samples.cpu().numpy(),
                self.context_length,
                self.prediction_length,
                self.test_dataset,
                scaling_type="mean",
            )

            pl_module.log_dict(
                {
                    "synth_linear_ND": synth_metrics["ND"],
                    "synth_linear_NRMSE": synth_metrics["NRMSE"],
                    "real_linear_ND": real_metrics["ND"],
                    "real_linear_NRMSE": real_metrics["NRMSE"],
                }
            )

            pl_module.train()


class MidpointInferenceCallback(Callback):
    """
    Callback to run inference at the halfway point of training.
    Saves results to results_midpoint directory and tracks which checkpoints were inferred.
    """
    def __init__(self, config, max_epochs, create_model_fn, load_control_model_fn=None):
        super().__init__()
        self.config = config
        self.max_epochs = max_epochs
        self.midpoint_epoch = max_epochs // 2
        self.create_model_fn = create_model_fn
        self.load_control_model_fn = load_control_model_fn
        self.midpoint_inference_done = False
        self.logger = logging.getLogger(__name__)
    
    def on_train_epoch_end(self, trainer, pl_module):
        if not self.config.get("run_midpoint_inference", False):
            return
        
        current_epoch = pl_module.current_epoch + 1
        
        if current_epoch == self.midpoint_epoch and not self.midpoint_inference_done:
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"🔄 MIDPOINT INFERENCE: Epoch {current_epoch}/{self.max_epochs}")
            self.logger.info(f"{'='*80}")
            
            experiment_log_dir = Path(trainer.logger.log_dir)
            checkpoints_midpoint_dir = experiment_log_dir / "checkpoints_midpoint"
            output_dir = experiment_log_dir / "results_midpoint"
            
            from uncond_ts_diff.inference import run_inference, find_checkpoints
            
            # Find checkpoints in checkpoints_midpoint directory (they were saved there directly)
            checkpoints = find_checkpoints(checkpoints_midpoint_dir, dataset_name=self.config["dataset"])
            if checkpoints:
                self.logger.info(f"Found {len(checkpoints)} checkpoint(s) at midpoint")
                for checkpoint_name, checkpoint_path in checkpoints:
                    self.logger.info(f"  - {checkpoint_name}: {checkpoint_path.name}")
                
                # Run inference using checkpoints from checkpoints_midpoint directory
                run_inference(
                    config=self.config,
                    experiment_dir=str(experiment_log_dir),  # Main experiment dir for config lookup
                    output_dir=str(output_dir),
                    create_model_fn=self.create_model_fn,
                    load_control_model_fn=self.load_control_model_fn,
                    logger=self.logger,
                    checkpoints=checkpoints,
                )
                self.logger.info(f"✓ Midpoint inference completed. Results saved to: {output_dir}")
            else:
                self.logger.warning("No checkpoints found at midpoint - skipping inference")
            
            self.midpoint_inference_done = True


class ControlNetTracker(Callback):
    """
    Callback to track zero conv parameters in ControlNet.
    Logs weight and bias statistics for each zero conv layer at the end of each epoch.
    """
    def __init__(self):
        super().__init__()
        self.epoch_stats = []
    
    def on_train_epoch_end(self, trainer, pl_module):
        # Only track if control net is enabled
        if not (hasattr(pl_module, 'use_control_net') and pl_module.use_control_net):
            return
        
        epoch = pl_module.current_epoch
        epoch_data = {
            'epoch': epoch,
            'zero_convs': []
        }
        
        # Collect statistics for each zero conv layer
        for i, zero_conv in enumerate(pl_module.zero_convs):
            with torch.no_grad():
                weight = zero_conv.weight
                bias = zero_conv.bias
                
                # Check if gradients exist
                weight_grad_norm = 0.0
                bias_grad_norm = 0.0
                if weight.grad is not None:
                    weight_grad_norm = weight.grad.norm().item()
                if bias.grad is not None:
                    bias_grad_norm = bias.grad.norm().item()
                
                layer_stats = {
                    'layer': i,
                    'weight_mean': weight.mean().item(),
                    'weight_std': weight.std().item(),
                    'weight_abs_mean': weight.abs().mean().item(),
                    'weight_abs_max': weight.abs().max().item(),
                    'weight_norm': weight.norm().item(),
                    'bias_mean': bias.mean().item(),
                    'bias_std': bias.std().item(),
                    'bias_abs_mean': bias.abs().mean().item(),
                    'bias_abs_max': bias.abs().max().item(),
                    'weight_grad_norm': weight_grad_norm,
                    'bias_grad_norm': bias_grad_norm,
                }
                epoch_data['zero_convs'].append(layer_stats)
        
        # Store for later plotting
        self.epoch_stats.append(epoch_data)
        
        # Save to JSON file in log directory
        if trainer.logger is not None:
            log_dir = Path(trainer.logger.log_dir)
            stats_file = log_dir / 'control_net_zero_conv_stats.json'
            with open(stats_file, 'w') as f:
                json.dump(self.epoch_stats, f, indent=2)


def _ordinal_suffix(n):
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


class EvaluateCallback(Callback):
    def __init__(
        self,
        context_length,
        prediction_length,
        sampler,
        sampler_kwargs,
        num_samples,
        model,
        transformation,
        test_dataset,
        val_dataset,
        eval_every=50,
        max_epochs=None,
        run_midpoint_inference=False,
        num_checkpoints=4,
    ):
        super().__init__()
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.sampler = sampler
        self.num_samples = num_samples
        self.sampler_kwargs = sampler_kwargs
        self.model = model
        self.transformation = transformation
        self.test_dataset = test_dataset
        self.val_data = val_dataset
        self.original_state_dict = {}
        self.eval_every = eval_every
        self.max_epochs = max_epochs
        self.run_midpoint_inference = run_midpoint_inference
        self.midpoint_epoch = max_epochs // 2 if max_epochs else None
        self.num_checkpoints = num_checkpoints
        self.log_metrics = {
            "CRPS",
            "ND",
            "NRMSE",
        }

        if sampler == "ddpm":
            self.Guidance = DDPMGuidance
        else:
            raise ValueError(f"Unknown sampler type: {sampler}. Only 'ddpm' is supported.")

    def on_train_epoch_end(self, trainer, pl_module):
        if (pl_module.current_epoch + 1) % self.eval_every == 0:
            device = next(pl_module.backbone.parameters()).device
            self.original_state_dict = deepcopy(
                pl_module.backbone.state_dict()
            )
            pl_module.eval()
            assert pl_module.training is False
            for label, state_dict in zip(
                [""] + [str(rate) for rate in pl_module.ema_rate],
                [pl_module.backbone.state_dict()] + pl_module.ema_state_dicts,
            ):
                pl_module.backbone.load_state_dict(state_dict, strict=True)
                pl_module.to(device)
                prediction_splitter = InstanceSplitter(
                    target_field=FieldName.TARGET,
                    is_pad_field=FieldName.IS_PAD,
                    start_field=FieldName.START,
                    forecast_start_field=FieldName.FORECAST_START,
                    instance_sampler=TestSplitSampler(),
                    past_length=self.context_length + max(self.model.lags_seq),
                    future_length=self.prediction_length,
                    time_series_fields=[
                        FieldName.FEAT_TIME,
                        FieldName.OBSERVED_VALUES,
                    ],
                )
                og = self.Guidance(
                    self.model,
                    self.prediction_length,
                    num_samples=self.num_samples,
                    **self.sampler_kwargs,
                )
                predictor_pytorch = og.get_predictor(
                    prediction_splitter,
                    batch_size=1024 // self.num_samples,
                    device=device,
                )
                evaluator = Evaluator()

                transformed_valdata = self.transformation.apply(
                    self.val_data, is_train=False
                )

                forecast_it, ts_it = make_evaluation_predictions(
                    dataset=transformed_valdata,
                    predictor=predictor_pytorch,
                    num_samples=self.num_samples,
                )

                forecasts_pytorch = list(forecast_it)
                tss_pytorch = list(ts_it)

                metrics_pytorch, per_ts = evaluator(
                    tss_pytorch, forecasts_pytorch
                )
                metrics_pytorch["CRPS"] = metrics_pytorch["mean_wQuantileLoss"]
                current_crps = metrics_pytorch["CRPS"]
                current_epoch = pl_module.current_epoch
                current_state_dict = pl_module.state_dict()
                
                # Determine checkpoint directory based on epoch and midpoint inference setting
                experiment_log_dir = Path(trainer.logger.log_dir)
                if self.run_midpoint_inference and self.midpoint_epoch is not None:
                    # Before midpoint: save to checkpoints_midpoint
                    # After midpoint: save to checkpoints_final
                    if current_epoch < self.midpoint_epoch:
                        checkpoints_dir = experiment_log_dir / "checkpoints_midpoint"
                    else:
                        checkpoints_dir = experiment_log_dir / "checkpoints_final"
                else:
                    # Default: save to checkpoints directory
                    checkpoints_dir = experiment_log_dir / "checkpoints"
                
                checkpoints_dir.mkdir(parents=True, exist_ok=True)
                
                # Get dataset name for checkpoint filename
                dataset_name = pl_module.hparams.get("dataset", "model")
                
                all_candidates = []
                
                # Add current result
                all_candidates.append((current_crps, current_epoch, current_state_dict))
                
                rank_names = [f"{i+1}{_ordinal_suffix(i+1)}_best" for i in range(self.num_checkpoints)]
                for rank in rank_names:
                    pattern = f"{dataset_name}-{rank}_epoch*_crps*.ckpt"
                    existing_files = list(checkpoints_dir.glob(pattern))
                    if existing_files:
                        ckpt_file = existing_files[0]
                        parts = ckpt_file.stem.split("_")
                        epoch_str = [p for p in parts if p.startswith("epoch")][0]
                        crps_str = [p for p in parts if p.startswith("crps")][0]
                        epoch = int(epoch_str.replace("epoch", ""))
                        crps = float(crps_str.replace("crps", ""))
                        state_dict = torch.load(ckpt_file, map_location="cpu")
                        all_candidates.append((crps, epoch, state_dict))
                
                all_candidates.sort(key=lambda x: x[0])
                top_checkpoints = all_candidates[:self.num_checkpoints]
                
                best_crps, best_epoch, _ = top_checkpoints[0]
                pl_module.best_crps = best_crps
                if best_crps == current_crps:
                    print(f"New best CRPS: {best_crps:.4f}, epoch: {best_epoch}")
                
                for old_file in checkpoints_dir.glob(f"{dataset_name}-*_best_*.ckpt"):
                    old_file.unlink()
                
                for idx, (crps, epoch, state_dict) in enumerate(top_checkpoints):
                    rank = rank_names[idx]
                    ckpt_filename = f"{dataset_name}-{rank}_epoch{epoch:03d}_crps{crps:.4f}.ckpt"
                    ckpt_path = checkpoints_dir / ckpt_filename
                    torch.save(state_dict, ckpt_path)
                    print(f"Saved {rank} checkpoint: {ckpt_filename} (CRPS: {crps:.4f}, Epoch: {epoch}) to {checkpoints_dir.name}")
                pl_module.log_dict(
                    {
                        f"val_{metric}{label}": metrics_pytorch[metric]
                        for metric in self.log_metrics
                    }
                )
            pl_module.backbone.load_state_dict(
                self.original_state_dict, strict=True
            )
            pl_module.train()
