# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import copy

import torch
from gluonts.torch.util import lagged_sequence_values

from uncond_ts_diff.arch import BackboneModel
from uncond_ts_diff.model.diffusion._base import TSDiffBase
from uncond_ts_diff.utils import get_lags_for_freq


class TSDiff(TSDiffBase):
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
        init_skip=True,
        lr=1e-3,
        use_control_net=False,
        control_net_model_type="deepar",
        dataset_name="unknown",
        sampler_params=None,
        control_quantiles=None,
        zero_conv_kernel_size=1,
    ):
        super().__init__(
            backbone_parameters,
            timesteps=timesteps,
            diffusion_scheduler=diffusion_scheduler,
            context_length=context_length,
            prediction_length=prediction_length,
            num_feat_dynamic_real=num_feat_dynamic_real,
            num_feat_static_cat=num_feat_static_cat,
            num_feat_static_real=num_feat_static_real,
            cardinalities=cardinalities,
            freq=freq,
            normalization=normalization,
            use_features=use_features,
            use_lags=use_lags,
            lr=lr,
            dataset_name=dataset_name,
            sampler_params=sampler_params,
        )
        self.init_skip = init_skip

        self.freq = freq
        if use_lags:
            self.lags_seq = get_lags_for_freq(freq)
            backbone_parameters = backbone_parameters.copy()
            backbone_parameters["input_dim"] += len(self.lags_seq)
            backbone_parameters["output_dim"] += len(self.lags_seq)
        else:
            self.lags_seq = [0]
        self.input_dim = backbone_parameters["input_dim"]
        self.backbone = BackboneModel(
            **backbone_parameters,
            num_features=(
                self.num_feat_static_real
                + self.num_feat_static_cat
                + self.num_feat_dynamic_real
                + 1  # log_scale
            ),
            init_skip=init_skip,
        )
        self.ema_rate = []  # [0.9999]
        self.ema_state_dicts = [
            copy.deepcopy(self.backbone.state_dict())
            for _ in range(len(self.ema_rate))
        ]
        
        # ControlNet setup
        self.use_control_net = use_control_net
        self.control_net_model_type = control_net_model_type.lower() if control_net_model_type is not None else None
        
        if control_quantiles is None:
            control_quantiles = [0.5]
        self.control_quantiles = control_quantiles
        self.num_control_quantiles = len(control_quantiles)
        
        if self.use_control_net:
            hidden_dim = backbone_parameters["hidden_dim"]
            num_blocks = len(self.backbone.residual_blocks)
            
            control_input_dim = self.input_dim * self.num_control_quantiles
            
            self.control_input_proj = torch.nn.Sequential(
                torch.nn.Linear(control_input_dim, hidden_dim),
                torch.nn.ReLU(),
            )

            # Clone backbone residual blocks for control encoder
            self.control_encoder = copy.deepcopy(self.backbone.residual_blocks)
            
            # Zero convolutions for progressive control injection
            padding = (zero_conv_kernel_size - 1) // 2  # For 1x1: padding=0, for 3x3: padding=1
            self.zero_convs = torch.nn.ModuleList([
                torch.nn.Conv1d(
                    hidden_dim, 
                    hidden_dim, 
                    kernel_size=zero_conv_kernel_size, 
                    padding=padding,
                    bias=True
                )
                for _ in range(num_blocks)
            ])
            
            for zero_conv in self.zero_convs:
                torch.nn.init.zeros_(zero_conv.weight)
                torch.nn.init.zeros_(zero_conv.bias)
            
            print(f"ℹ️  Zero convolutions: kernel_size={zero_conv_kernel_size}, padding={padding}")
            
            # Always freeze backbone when using control net
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"ℹ️  Backbone frozen (always frozen with control net)")
            
            # Ensure control components are trainable
            for param in self.control_input_proj.parameters():
                param.requires_grad = True
            for param in self.control_encoder.parameters():
                param.requires_grad = True
            for param in self.zero_convs.parameters():
                param.requires_grad = True


    def _extract_features(self, data):
        prior = data["past_target"][:, : -self.context_length]
        context = data["past_target"][:, -self.context_length :]
        context_observed = data["past_observed_values"][
            :, -self.context_length :
        ]
        if self.normalization == "zscore":
            scaled_context, scale = self.scaler(
                context, context_observed, data["stats"]
            )
        else:
            scaled_context, scale = self.scaler(context, context_observed)
        features = []

        scaled_prior = prior / scale
        scaled_future = data["future_target"] / scale
        features.append(scale.log())

        x = torch.cat([scaled_context, scaled_future], dim=1)
        if data["feat_static_cat"] is not None:
            features.append(self.embedder(data["feat_static_cat"]))
        if data["feat_static_real"] is not None:
            features.append(data["feat_static_real"])
        static_feat = torch.cat(
            features,
            dim=1,
        )
        expanded_static_feat = static_feat.unsqueeze(1).expand(
            -1, x.shape[1], -1
        )

        features = [expanded_static_feat]

        time_features = []
        if data["past_time_feat"] is not None:
            time_features.append(
                data["past_time_feat"][:, -self.context_length :]
            )
        if data["future_time_feat"] is not None:
            time_features.append(data["future_time_feat"])
        features.append(torch.cat(time_features, dim=1))
        features = torch.cat(features, dim=-1)

        if self.use_lags:
            lags = lagged_sequence_values(
                self.lags_seq,
                scaled_prior,
                torch.cat([scaled_context, scaled_future], dim=1),
                dim=1,
            )
            x = torch.cat([x[:, :, None], lags], dim=-1)
        else:
            x = x[:, :, None]
        if not self.use_features:
            features = None

        if not self.use_control_net:
            return x, scale[:, :, None], features, None
        
        control_forecast = self._generate_control_forecast(data)
        control_future = control_forecast
        control_full_target = torch.cat([scaled_context.unsqueeze(-1).expand(-1, -1, self.num_control_quantiles), control_future], dim=1)
        
        if self.use_lags:
            control_signal_parts = []
            for q_idx in range(self.num_control_quantiles):
                quantile_series = control_full_target[:, :, q_idx]
                quantile_lags = lagged_sequence_values(
                    self.lags_seq,
                    scaled_prior,
                    quantile_series,
                    dim=1
                )
                quantile_with_lags = torch.cat([quantile_series[:, :, None], quantile_lags], dim=-1)
                control_signal_parts.append(quantile_with_lags)
            control_signal = torch.cat(control_signal_parts, dim=-1)
        else:
            control_signal = control_full_target

        return x, scale[:, :, None], features, control_signal

    def _generate_control_forecast(self, data):
        """Generate multi-quantile forecast from control model (DeepAR or TFT)"""
        import numpy as np
        import pandas as pd
        
        from gluonts.dataset.common import ListDataset
        from gluonts.transform import Chain, AddObservedValuesIndicator
        from gluonts.dataset.field_names import FieldName
        
        target_device = data['past_target'].device
        self.control_model.device = target_device
        if hasattr(self.control_model, 'prediction_net'):
            self.control_model.prediction_net = self.control_model.prediction_net.to(target_device)
        
        past_target = data['past_target'][:, -self.context_length:].cpu().numpy()
        batch_size = past_target.shape[0]
        starts = data.get("start", None)
        if starts is None:
            starts_list = [pd.Period("2020-01-01", freq=self.freq)] * batch_size
        elif isinstance(starts, (list, tuple)):
            starts_list = list(starts)
        elif hasattr(starts, "tolist"):
            starts_list = list(starts.tolist())
        else:
            starts_list = [starts]

        if len(starts_list) < batch_size:
            last = (
                starts_list[-1]
                if len(starts_list) > 0
                else pd.Period("2020-01-01", freq=self.freq)
            )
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
        dataset = ListDataset(items, freq=self.freq)
        
        transform = Chain([
            AddObservedValuesIndicator(
                target_field=FieldName.TARGET,
                output_field=FieldName.OBSERVED_VALUES,
            ),
        ])
        transformed_dataset = transform.apply(dataset, is_train=False)

        forecast_list = list(self.control_model.predict(transformed_dataset, num_samples=100))
        
        quantile_forecasts = []
        for q in self.control_quantiles:
            q_forecasts = np.array([f.quantile(q) for f in forecast_list])
            quantile_forecasts.append(q_forecasts)
        
        forecasts = np.stack(quantile_forecasts, axis=-1)
        forecasts = torch.from_numpy(forecasts).float().to(target_device)
        
        return forecasts

    @torch.no_grad()
    def sample_n(
        self,
        num_samples: int = 1,
        return_lags: bool = False,
        control_signal: torch.Tensor = None,
    ):
        device = next(self.backbone.parameters()).device
        seq_len = self.context_length + self.prediction_length

        samples = torch.randn(
            (num_samples, seq_len, self.input_dim), device=device
        )

        for i in reversed(range(0, self.timesteps)):
            t = torch.full((num_samples,), i, device=device, dtype=torch.long)
            samples = self.p_sample(samples, t, i, features=None, control_signal=control_signal)

        samples = samples.cpu().numpy()

        if return_lags:
            return samples

        return samples[..., 0]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        for rate, state_dict in zip(self.ema_rate, self.ema_state_dicts):
            update_ema(state_dict, self.backbone.state_dict(), rate=rate)


def update_ema(target_state_dict, source_state_dict, rate=0.99):
    with torch.no_grad():
        for key, value in source_state_dict.items():
            ema_value = target_state_dict[key]
            ema_value.copy_(
                rate * ema_value + (1.0 - rate) * value.cpu(),
                non_blocking=True,
            )
