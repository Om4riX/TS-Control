# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import Optional
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim.lr_scheduler import ReduceLROnPlateau
from gluonts.time_feature import time_features_from_frequency_str
from gluonts.torch.modules.feature import FeatureEmbedder
from gluonts.torch.modules.scaler import MeanScaler, NOPScaler

from uncond_ts_diff.utils import extract

PREDICTION_INPUT_NAMES = [
    "past_target",
    "past_observed_values",
    "feat_static_cat",
    "feat_static_real",
    "past_time_feat",
    "future_time_feat",
]


class TSDiffBase(pl.LightningModule):
    def __init__(
        self,
        backbone_parameters,
        timesteps,
        diffusion_scheduler,
        context_length,
        prediction_length,
        num_feat_dynamic_real: int = 0,
        num_feat_static_cat: int = 0,
        num_feat_static_real: int = 0,
        cardinalities=None,
        freq=None,
        normalization="none",
        use_features=False,
        use_lags=True,
        lr: float = 1e-3,
        dataset_name: str = "unknown",
        sampler_params: dict = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.timesteps = timesteps
        self.betas = diffusion_scheduler(timesteps)
        self.sqrt_one_minus_beta = torch.sqrt(1.0 - self.betas)
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(
            self.alphas_cumprod[:-1], (1, 0), value=1.0
        )
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(
            1.0 - self.alphas_cumprod
        )
        self.posterior_variance = (
            self.betas
            * (1.0 - self.alphas_cumprod_prev)
            / (1.0 - self.alphas_cumprod)
        )
        self.logs = {}
        self.normalization = normalization
        if normalization == "mean":
            self.scaler = MeanScaler(dim=1, keepdim=True)
        else:
            self.scaler = NOPScaler(dim=1, keepdim=True)
        if cardinalities is None:
            cardinalities = [1]
        self.embedder = FeatureEmbedder(
            cardinalities=cardinalities,
            embedding_dims=[min(50, (cat + 1) // 2) for cat in cardinalities],
        )
        self.time_features = (
            time_features_from_frequency_str(freq) if freq is not None else []
        )

        self.num_feat_dynamic_real = (
            1 + num_feat_dynamic_real + len(self.time_features)
        )
        self.num_feat_static_cat = max(num_feat_static_cat, 1)
        self.num_feat_static_real = max(num_feat_static_real, 1)

        self.use_features = use_features
        self.use_lags = use_lags

        self.context_length = context_length
        self.prediction_length = prediction_length
        self.losses_running_mean = torch.ones(timesteps, requires_grad=False)
        
        # Store sampler parameters for visualization (with defaults)
        if sampler_params is None:
            sampler_params = {}
        self.sampler_params = {
            'guidance': sampler_params.get('guidance', 'quantile'),
            'scale': sampler_params.get('scale', 1.0),
            'missing_scenario': sampler_params.get('missing_scenario', 'none'),
            'missing_values': sampler_params.get('missing_values', 0),
        }
        self.lr = lr
        self.best_crps = np.inf
        self.dataset_name = dataset_name
        
        self.validation_data_cache = []
        self.val_plot_seed = 42

    def _extract_features(self, data):
        raise NotImplementedError()
    
    def _compute_control_residuals(self, control_signal, t, features, x_noisy):
        control_x = self.control_input_proj(control_signal)
        control_x = control_x.transpose(-1, -2)
        t_emb = self.backbone.time_init(self.backbone.step_embedding(t))

        control_residuals = []
        for control_block, zero_conv in zip(
            self.control_encoder, self.zero_convs
        ):
            control_out, _ = control_block(control_x, t_emb, features)
            control_residual = zero_conv(control_out)
            control_residuals.append(control_residual)
            control_x = control_out

        return control_residuals
    

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=int(1e12)
        )
        return [optimizer], {"scheduler": scheduler, "monitor": "train_loss"}

    def log(self, name, value, **kwargs):
        super().log(name, value, **kwargs)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().item()
        if name not in self.logs:
            self.logs[name] = [value]
        else:
            self.logs[name].append(value)

    def get_logs(self):
        logs = self.logs
        logs["epochs"] = list(range(self.current_epoch))
        return pd.DataFrame.from_dict(logs)

    def q_sample(self, x_start, t, noise=None):
        device = next(self.backbone.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start, device=device)
        sqrt_alphas_cumprod_t = extract(
            self.sqrt_alphas_cumprod, t, x_start.shape
        )
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return (
            sqrt_alphas_cumprod_t * x_start
            + sqrt_one_minus_alphas_cumprod_t * noise
        )

    def p_losses(
        self,
        x_start,
        t,
        features=None,
        noise=None,
        loss_type="l2",
        reduction="mean",
        control_signal=None,
    ):
        device = next(self.backbone.parameters()).device
        if noise is None:
            noise = torch.randn_like(x_start, device=device)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        
        # Process control signal through ControlNet encoder
        control_residuals = None
        if control_signal is not None:
            control_residuals = self._compute_control_residuals(
                control_signal, t, features, x_noisy
            )
        
        predicted_noise = self.backbone(x_noisy, t, features, control_residuals)

        if loss_type == "l1":
            loss = F.l1_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "l2":
            loss = F.mse_loss(noise, predicted_noise, reduction=reduction)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(
                noise, predicted_noise, reduction=reduction
            )
        else:
            raise NotImplementedError()

        return loss, x_noisy, predicted_noise

    @torch.no_grad()
    def p_sample(self, x, t, t_index, features=None, control_signal=None):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        
        # Process control signal through ControlNet encoder
        control_residuals = None
        if control_signal is not None and hasattr(self, 'control_encoder'):
            control_residuals = self._compute_control_residuals(
                control_signal, t, features, x
            )
        
        predicted_noise = self.backbone(x, t, features, control_residuals)

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, noise, features=None, control_signal=None):
        device = next(self.backbone.parameters()).device
        batch_size, length, ch = noise.shape
        seq = noise
        seqs = [seq.cpu()]

        for i in reversed(range(0, self.timesteps)):
            seq = self.p_sample(
                seq,
                torch.full((batch_size,), i, device=device, dtype=torch.long),
                i,
                features,
                control_signal=control_signal,
            )
            seqs.append(seq.cpu().numpy())

        return np.stack(seqs, axis=0)

    def fast_denoise(self, xt, t, features=None, noise=None):
        if noise is None:
            noise = self.backbone(xt, t, features)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, xt.shape
        )
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, xt.shape)
        return (
            xt - sqrt_one_minus_alphas_cumprod_t * noise
        ) / sqrt_alphas_cumprod_t

    def forward(self, x, mask):
        raise NotImplementedError()

    def training_step(self, data, idx):
        assert self.training is True
        device = next(self.backbone.parameters()).device
        
        if isinstance(data, dict):
            # Extract features from data (always returns 4-tuple now)
            x, _, features, control_signal = self._extract_features(data)
        else:
            # Legacy tensor data
            x, _ = self.scaler(data, torch.ones_like(data))
            features = None
            control_signal = None

        t = torch.randint(
            0, self.timesteps, (x.shape[0],), device=device
        ).long()
        
        elbo_loss, xt, noise = self.p_losses(x, t, features, loss_type="l2", control_signal=control_signal)
        
        result = {
            "loss": elbo_loss,
            "elbo_loss": elbo_loss,
        }
        
        return result

    def training_epoch_end(self, outputs):
        epoch_loss = sum(x["loss"] for x in outputs) / len(outputs)
        elbo_loss = sum(x["elbo_loss"] for x in outputs) / len(outputs)
        self.log("train_loss", epoch_loss)
        self.log("train_elbo_loss", elbo_loss)
    
    @torch.no_grad()
    def _generate_forecasts_and_plot(self):
        """Generate forecast visualizations (for monitoring only, not for metrics)."""
        from uncond_ts_diff.sampler import DDPMGuidance
        
        device = next(self.backbone.parameters()).device
        
        # Create output directory (use timestamped directory created at init)
        output_dir = self.validation_plots_dir / f"epoch_{self.current_epoch:03d}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create Guidance sampler (uses soft gradient-based conditioning)
        # Use sampler parameters from config
        sampler = DDPMGuidance(
            model=self,
            prediction_length=self.prediction_length,
            num_samples=1,  # Generate 1 sample per instance for visualization
            guidance=self.sampler_params['guidance'],
            scale=self.sampler_params['scale'],
            missing_scenario=self.sampler_params['missing_scenario'],
            missing_values=self.sampler_params['missing_values'],
        )
        
        # Plot all cached samples (we already limited to 5 in validation_step)
        for plot_idx, cached_data in enumerate(self.validation_data_cache):
            # Prepare data for guidance sampler (add batch dimension with unsqueeze)
            batch_data = {
                'past_target': cached_data['past_target'].to(device),
                'past_observed_values': cached_data['past_observed_values'].to(device),
                'future_target': cached_data['future_target'].to(device),
                'feat_static_cat': cached_data['feat_static_cat'].to(device) if cached_data['feat_static_cat'] is not None else None,
                'feat_static_real': cached_data['feat_static_real'].to(device) if cached_data['feat_static_real'] is not None else None,
                'past_time_feat': cached_data['past_time_feat'].to(device) if cached_data['past_time_feat'] is not None else None,
                'future_time_feat': cached_data['future_time_feat'].to(device) if cached_data['future_time_feat'] is not None else None,
                'stats': cached_data['stats'].to(device) if cached_data['stats'] is not None else None,
            }
            
            # Generate forecast using proper guidance (soft conditioning)
            forecast_tensor = sampler(
                past_target=batch_data['past_target'],
                past_observed_values=batch_data['past_observed_values'],
                feat_static_cat=batch_data['feat_static_cat'],
                feat_static_real=batch_data['feat_static_real'],
                past_time_feat=batch_data['past_time_feat'],
                future_time_feat=batch_data['future_time_feat'],
                stats=batch_data['stats'],
            )  # Shape: (1, 1, prediction_length) - (batch, num_samples, pred_len)
            
            # Extract the forecast (already in original scale)
            forecast = forecast_tensor[0, 0, :].cpu().numpy()  # (prediction_length,)
            
            # Get ground truth from cached data (TRUE SIGNAL ONLY)
            ground_truth_scaled = batch_data['future_target'][0, :self.prediction_length].cpu().numpy()
            
            # Get context for plotting (last context_length from past_target - TRUE SIGNAL ONLY)
            context_scaled = batch_data['past_target'][0, -self.context_length:].cpu().numpy()
            
            # Create plot
            fig, ax = plt.subplots(figsize=(12, 5))
            
            # X-axis: forecast shifted to connect continuously with context at x=-1
            context_x = np.arange(-self.context_length, 0)
            forecast_x = np.arange(-1, self.prediction_length - 1)
            
            # Plot context (TRUE SIGNAL ONLY - already in original scale)
            ax.plot(context_x, context_scaled, label='Context', color='blue', linewidth=2)
            
            # Plot ground truth (TRUE SIGNAL ONLY)
            ax.plot(forecast_x, ground_truth_scaled, label='Ground Truth', 
                   color='green', linewidth=2, linestyle='--')
            
            # Plot forecast (TRUE SIGNAL ONLY)
            ax.plot(forecast_x, forecast, label='Forecast', 
                   color='red', linewidth=2, alpha=0.7)
            
            # Add vertical line at prediction start
            ax.axvline(x=-1, color='black', linestyle=':', alpha=0.5)
            
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Value')
            ax.set_title(f'Epoch {self.current_epoch} - Sample {plot_idx + 1}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Save plot
            plot_path = output_dir / f"validation_sample_{plot_idx + 1:03d}.png"
            plt.savefig(plot_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
        
        print(f"Validation plots saved to: {output_dir}")
